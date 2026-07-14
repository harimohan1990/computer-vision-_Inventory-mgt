"""
AI-ITAMS Vision Service
=======================
Enterprise Computer Vision Pipeline for IT Asset Detection

Architecture:
  - YOLOv11 (primary detection, TensorRT-optimized)
  - RT-DETR (high-accuracy audit mode)
  - Grounding DINO (zero-shot detection)
  - SAM2 (instance segmentation)
  - ByteTrack (multi-object tracking)
  - DeepSORT (re-identification)
"""

from __future__ import annotations

import asyncio
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any

import cv2
import numpy as np
import torch
from fastapi import FastAPI, HTTPException, UploadFile, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from ultralytics import YOLO

from .config import VisionConfig
from .kafka_producer import KafkaEventProducer
from .models.bytetrack import ByteTracker
from .models.ocr_pipeline import OCRPipeline
from .models.rt_detr import RTDETRDetector
from .redis_client import RedisClient

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

config = VisionConfig()

# IT Asset class definitions (matches training dataset)
ASSET_CLASSES: dict[int, str] = {
    0:  "laptop",
    1:  "monitor",
    2:  "docking_station",
    3:  "keyboard",
    4:  "mouse",
    5:  "printer",
    6:  "router",
    7:  "switch",
    8:  "server",
    9:  "desktop",
    10: "mobile_phone",
    11: "tablet",
    12: "cctv_camera",
    13: "ups",
    14: "projector",
    15: "meeting_room_device",
}

# Per-class confidence thresholds (tuned on validation set)
CLASS_CONFIDENCE_THRESHOLDS: dict[int, float] = {
    0:  0.75,   # laptop — high precision needed
    1:  0.70,   # monitor
    2:  0.65,   # docking station — harder to detect
    3:  0.60,   # keyboard
    4:  0.60,   # mouse — small object
    5:  0.70,   # printer
    6:  0.75,   # router — security critical
    7:  0.75,   # switch — security critical
    8:  0.80,   # server — high value
    9:  0.70,   # desktop
    10: 0.65,   # mobile phone
    11: 0.70,   # tablet
    12: 0.75,   # CCTV — security critical
    13: 0.70,   # UPS
    14: 0.65,   # projector
    15: 0.65,   # meeting room device
}

# ─────────────────────────────────────────────────────────────────────────────
# Pydantic Models
# ─────────────────────────────────────────────────────────────────────────────

class BoundingBox(BaseModel):
    x: float = Field(..., ge=0.0, le=1.0, description="Normalized x (top-left)")
    y: float = Field(..., ge=0.0, le=1.0, description="Normalized y (top-left)")
    w: float = Field(..., ge=0.0, le=1.0, description="Normalized width")
    h: float = Field(..., ge=0.0, le=1.0, description="Normalized height")


class AssetDetection(BaseModel):
    detection_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    class_id: int
    class_name: str
    confidence: float
    bbox: BoundingBox
    track_id: int | None = None
    # OCR results
    extracted_text: list[str] = []
    extracted_serial: str | None = None
    extracted_tag: str | None = None
    extracted_mac: str | None = None
    barcode_data: str | None = None
    qr_data: str | None = None
    # Matching
    matched_asset_id: str | None = None
    match_method: str | None = None
    match_confidence: float | None = None


class FrameDetectionResult(BaseModel):
    frame_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    camera_id: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    frame_number: int | None = None
    detections: list[AssetDetection]
    total_assets: int
    inference_time_ms: float
    model_name: str
    model_version: str


class DetectRequest(BaseModel):
    camera_id: str
    mode: str = Field(default="fast", pattern="^(fast|accurate|audit|zero_shot)$")
    # For zero_shot mode
    text_prompts: list[str] | None = None
    # Image data (if not streaming)
    image_base64: str | None = None


class StreamConfig(BaseModel):
    camera_id: str
    rtsp_url: str
    detection_mode: str = "fast"
    target_fps: int = Field(default=5, ge=1, le=30)
    detection_classes: list[int] | None = None  # None = all classes
    confidence_override: float | None = None


# ─────────────────────────────────────────────────────────────────────────────
# Core Detection Engine
# ─────────────────────────────────────────────────────────────────────────────

class ITAssetDetector:
    """
    Multi-model detection engine for IT assets.

    Model Selection Logic:
      - mode='fast'      → YOLOv11n/s TensorRT (< 10ms/frame on T4)
      - mode='accurate'  → YOLOv11x TensorRT (< 20ms/frame on T4)
      - mode='audit'     → RT-DETR-X (< 30ms/frame, highest mAP)
      - mode='zero_shot' → Grounding DINO (open-vocabulary, ~100ms/frame)
    """

    def __init__(self, cfg: VisionConfig) -> None:
        self.cfg = cfg
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._models: dict[str, Any] = {}
        self._trackers: dict[str, ByteTracker] = {}  # per-camera trackers
        self.ocr = OCRPipeline(cfg)
        self.kafka = KafkaEventProducer(cfg.kafka_bootstrap_servers)
        self.redis = RedisClient(cfg.redis_url)
        self._initialized = False

    async def initialize(self) -> None:
        """Load all models into GPU memory."""
        print(f"[VisionService] Loading models on device: {self.device}")

        # YOLOv11 — Fast mode (TensorRT .engine file for production)
        self._models["yolo_fast"] = YOLO(self.cfg.yolo_fast_model_path)
        if self.cfg.use_tensorrt:
            # Export and use TensorRT engine
            self._models["yolo_fast"].export(
                format="engine",
                device=0,
                half=True,          # FP16 for 2x throughput
                batch=self.cfg.trt_batch_size,
                workspace=4,        # 4 GB TRT workspace
            )

        # YOLOv11x — Accurate mode
        self._models["yolo_accurate"] = YOLO(self.cfg.yolo_accurate_model_path)

        # RT-DETR — Audit mode (loaded lazily to save VRAM)
        self._models["rt_detr"] = None  # lazy load

        # Grounding DINO — Zero-shot (CPU fallback acceptable)
        self._models["grounding_dino"] = None  # lazy load

        self._initialized = True
        print(
            f"[VisionService] Models loaded. "
            f"GPU: {torch.cuda.get_device_name(0) if self.device == 'cuda' else 'N/A'}"
        )

    def _get_yolo_model(self, mode: str) -> YOLO:
        if mode == "accurate":
            return self._models["yolo_accurate"]
        return self._models["yolo_fast"]

    def _get_rt_detr(self) -> RTDETRDetector:
        if self._models["rt_detr"] is None:
            self._models["rt_detr"] = RTDETRDetector(
                self.cfg.rt_detr_model_path, self.device
            )
        return self._models["rt_detr"]

    def _get_tracker(self, camera_id: str) -> ByteTracker:
        """Get or create a ByteTracker instance per camera."""
        if camera_id not in self._trackers:
            self._trackers[camera_id] = ByteTracker(
                track_thresh=0.5,
                track_buffer=30,       # 30 frames without detection before track dies
                match_thresh=0.8,
                frame_rate=25,
            )
        return self._trackers[camera_id]

    async def detect_frame(
        self,
        frame: np.ndarray,
        camera_id: str,
        mode: str = "fast",
        frame_number: int | None = None,
        text_prompts: list[str] | None = None,
    ) -> FrameDetectionResult:
        """
        Run full detection pipeline on a single frame.

        Pipeline:
          1. Preprocess (resize, normalize)
          2. Object detection (YOLO / RT-DETR / Grounding DINO)
          3. Apply per-class confidence thresholds
          4. ByteTrack multi-object tracking
          5. ROI extraction for OCR
          6. Barcode/QR detection on asset ROIs
          7. OCR text extraction
          8. Asset matching against database
          9. Publish detection event to Kafka
        """
        t_start = time.perf_counter()

        if not self._initialized:
            raise RuntimeError("Detector not initialized. Call initialize() first.")

        h, w = frame.shape[:2]
        detections: list[AssetDetection] = []

        # ── Step 1: Object Detection ────────────────────────────────────────
        if mode in ("fast", "accurate"):
            model = self._get_yolo_model(mode)
            results = model(
                frame,
                imgsz=1280 if mode == "accurate" else 640,
                verbose=False,
                device=self.device,
            )[0]
            raw_boxes = self._parse_yolo_results(results, w, h)

        elif mode == "audit":
            rt_detr = self._get_rt_detr()
            raw_boxes = await rt_detr.detect_async(frame)

        elif mode == "zero_shot":
            if not text_prompts:
                raise ValueError("text_prompts required for zero_shot mode")
            from .models.grounding_dino import GroundingDINODetector
            if self._models.get("grounding_dino") is None:
                self._models["grounding_dino"] = GroundingDINODetector(
                    self.cfg.gdino_model_path
                )
            raw_boxes = self._models["grounding_dino"].detect(
                frame, text_prompts
            )
        else:
            raise ValueError(f"Unknown detection mode: {mode}")

        # ── Step 2: Per-class confidence filtering ──────────────────────────
        filtered_boxes = [
            b for b in raw_boxes
            if b["confidence"] >= CLASS_CONFIDENCE_THRESHOLDS.get(
                b["class_id"], 0.70
            )
        ]

        # ── Step 3: ByteTrack tracking ──────────────────────────────────────
        tracker = self._get_tracker(camera_id)
        tracked_objects = tracker.update(
            np.array([[b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"],
                       b["confidence"]] for b in filtered_boxes])
            if filtered_boxes else np.empty((0, 5)),
            [b["class_id"] for b in filtered_boxes],
            frame,
        )

        # ── Step 4: OCR + Barcode/QR on each detection ──────────────────────
        for i, box in enumerate(filtered_boxes):
            track_id = tracked_objects[i].track_id if i < len(tracked_objects) else None

            # Extract ROI with 20% padding
            x1 = max(0, int((box["x"] - box["w"] * 0.1) * w))
            y1 = max(0, int((box["y"] - box["h"] * 0.1) * h))
            x2 = min(w, int((box["x"] + box["w"] * 1.1) * w))
            y2 = min(h, int((box["y"] + box["h"] * 1.1) * h))
            roi = frame[y1:y2, x1:x2]

            # Run OCR pipeline asynchronously
            ocr_result = await self.ocr.extract_all(roi)

            detection = AssetDetection(
                class_id=box["class_id"],
                class_name=ASSET_CLASSES.get(box["class_id"], "unknown"),
                confidence=round(box["confidence"], 4),
                bbox=BoundingBox(
                    x=round(box["x"], 6),
                    y=round(box["y"], 6),
                    w=round(box["w"], 6),
                    h=round(box["h"], 6),
                ),
                track_id=track_id,
                extracted_text=ocr_result.get("text", []),
                extracted_serial=ocr_result.get("serial_number"),
                extracted_tag=ocr_result.get("asset_tag"),
                extracted_mac=ocr_result.get("mac_address"),
                barcode_data=ocr_result.get("barcode"),
                qr_data=ocr_result.get("qr"),
            )

            # ── Step 5: Asset matching ────────────────────────────────────
            if any([detection.barcode_data, detection.qr_data,
                    detection.extracted_serial, detection.extracted_tag]):
                match = await self._match_asset(detection)
                if match:
                    detection.matched_asset_id = match["asset_id"]
                    detection.match_method = match["method"]
                    detection.match_confidence = match["confidence"]

            detections.append(detection)

        t_end = time.perf_counter()
        inference_ms = round((t_end - t_start) * 1000, 2)

        result = FrameDetectionResult(
            camera_id=camera_id,
            frame_number=frame_number,
            detections=detections,
            total_assets=len(detections),
            inference_time_ms=inference_ms,
            model_name="YOLOv11" if mode in ("fast", "accurate") else mode.upper(),
            model_version=self.cfg.model_version,
        )

        # ── Step 6: Publish Kafka events ─────────────────────────────────────
        await self._publish_detection_events(result)

        # ── Step 7: Update Redis cache ────────────────────────────────────────
        await self._update_location_cache(result)

        return result

    def _parse_yolo_results(
        self, results: Any, frame_w: int, frame_h: int
    ) -> list[dict]:
        """Parse ultralytics YOLO results into normalized box format."""
        boxes = []
        if results.boxes is None:
            return boxes
        for box in results.boxes:
            xyxy = box.xyxy[0].cpu().numpy()
            x1, y1, x2, y2 = xyxy
            boxes.append({
                "class_id": int(box.cls[0].item()),
                "confidence": float(box.conf[0].item()),
                "x": x1 / frame_w,
                "y": y1 / frame_h,
                "w": (x2 - x1) / frame_w,
                "h": (y2 - y1) / frame_h,
            })
        return boxes

    async def _match_asset(self, detection: AssetDetection) -> dict | None:
        """
        Match detected asset to database record.
        Priority: QR > Barcode > Asset Tag > Serial Number > Visual ReID
        """
        # Check cache first
        for key, method in [
            (detection.qr_data, "QR"),
            (detection.barcode_data, "BARCODE"),
            (detection.extracted_tag, "OCR_TAG"),
            (detection.extracted_serial, "OCR_SERIAL"),
        ]:
            if not key:
                continue
            cached = await self.redis.get(f"asset:lookup:{key}")
            if cached:
                return {"asset_id": cached, "method": method, "confidence": 0.99}

        # Database lookup (via Asset Service HTTP)
        if detection.qr_data:
            return await self._lookup_asset_by_field("qr_code", detection.qr_data, "QR")
        if detection.barcode_data:
            return await self._lookup_asset_by_field("barcode", detection.barcode_data, "BARCODE")
        if detection.extracted_tag:
            return await self._lookup_asset_by_field("asset_tag", detection.extracted_tag, "OCR_TAG")
        if detection.extracted_serial:
            return await self._lookup_asset_by_field("serial_number", detection.extracted_serial, "OCR_SERIAL")
        return None

    async def _lookup_asset_by_field(
        self, field: str, value: str, method: str
    ) -> dict | None:
        """Query Asset Service for asset by identifier field."""
        import httpx
        try:
            async with httpx.AsyncClient(timeout=1.0) as client:
                resp = await client.get(
                    f"{self.cfg.asset_service_url}/api/v1/assets/lookup",
                    params={"field": field, "value": value},
                )
                if resp.status_code == 200:
                    data = resp.json()
                    # Cache result
                    await self.redis.setex(
                        f"asset:lookup:{value}", 300, data["id"]
                    )
                    return {"asset_id": data["id"], "method": method, "confidence": 0.98}
        except Exception:
            pass  # Graceful degradation — detection still works without match
        return None

    async def _publish_detection_events(self, result: FrameDetectionResult) -> None:
        """Publish asset detection events to Kafka."""
        for detection in result.detections:
            event = {
                "event_type": "ASSET_DETECTED",
                "source": "CV_DETECTION",
                "camera_id": result.camera_id,
                "timestamp": result.timestamp.isoformat(),
                "frame_id": result.frame_id,
                "asset_class": detection.class_name,
                "confidence": detection.confidence,
                "track_id": detection.track_id,
                "matched_asset_id": detection.matched_asset_id,
                "extracted_serial": detection.extracted_serial,
                "extracted_tag": detection.extracted_tag,
                "barcode_data": detection.barcode_data,
                "qr_data": detection.qr_data,
                "bbox": detection.bbox.model_dump(),
            }
            await self.kafka.publish("asset.detections", event)

    async def _update_location_cache(self, result: FrameDetectionResult) -> None:
        """Update Redis with current asset locations."""
        for detection in result.detections:
            if not detection.matched_asset_id:
                continue
            camera_meta = await self.redis.hgetall(
                f"camera:meta:{result.camera_id}"
            )
            await self.redis.hset(
                f"asset:location:{detection.matched_asset_id}",
                mapping={
                    "camera_id": result.camera_id,
                    "building_id": camera_meta.get("building_id", ""),
                    "floor_id": camera_meta.get("floor_id", ""),
                    "room_id": camera_meta.get("room_id", ""),
                    "confidence": str(detection.confidence),
                    "detected_at": result.timestamp.isoformat(),
                    "track_id": str(detection.track_id or ""),
                },
            )
            await self.redis.expire(
                f"asset:location:{detection.matched_asset_id}", 86400
            )  # 24h TTL


# ─────────────────────────────────────────────────────────────────────────────
# RTSP Stream Processor
# ─────────────────────────────────────────────────────────────────────────────

class RTSPStreamProcessor:
    """
    Processes RTSP camera streams in real-time.

    Design:
      - Producer-consumer pattern with asyncio queues
      - Frame skipping to match target FPS
      - Graceful reconnect on stream failure
      - Circuit breaker on repeated failures
    """

    def __init__(self, detector: ITAssetDetector, cfg: VisionConfig) -> None:
        self.detector = detector
        self.cfg = cfg
        self._active_streams: dict[str, asyncio.Task] = {}

    async def start_stream(self, stream_cfg: StreamConfig) -> None:
        """Start processing an RTSP stream."""
        if stream_cfg.camera_id in self._active_streams:
            raise ValueError(f"Stream {stream_cfg.camera_id} already active")

        task = asyncio.create_task(
            self._stream_worker(stream_cfg),
            name=f"stream_{stream_cfg.camera_id}",
        )
        self._active_streams[stream_cfg.camera_id] = task

    async def stop_stream(self, camera_id: str) -> None:
        """Stop processing a camera stream."""
        if camera_id not in self._active_streams:
            raise ValueError(f"Stream {camera_id} not found")
        self._active_streams[camera_id].cancel()
        del self._active_streams[camera_id]

    async def _stream_worker(self, stream_cfg: StreamConfig) -> None:
        """Main stream processing loop with reconnect logic."""
        failure_count = 0
        max_failures = 10
        frame_interval = 1.0 / stream_cfg.target_fps

        while True:
            try:
                cap = cv2.VideoCapture(stream_cfg.rtsp_url)
                if not cap.isOpened():
                    raise ConnectionError(
                        f"Cannot open RTSP stream: {stream_cfg.rtsp_url}"
                    )

                # Set buffer size to 1 to always get latest frame
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                failure_count = 0  # Reset on successful connection
                frame_number = 0
                last_process_time = 0.0

                print(f"[Stream {stream_cfg.camera_id}] Connected")

                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break

                    now = time.monotonic()
                    if now - last_process_time < frame_interval:
                        continue  # Skip frame — above target FPS

                    last_process_time = now
                    frame_number += 1

                    # Run detection in thread pool (non-blocking)
                    await asyncio.get_event_loop().run_in_executor(
                        None,
                        lambda f=frame, fn=frame_number: asyncio.create_task(
                            self.detector.detect_frame(
                                f,
                                stream_cfg.camera_id,
                                mode=stream_cfg.detection_mode,
                                frame_number=fn,
                            )
                        ),
                    )

                cap.release()

            except asyncio.CancelledError:
                print(f"[Stream {stream_cfg.camera_id}] Stopped")
                if "cap" in locals():
                    cap.release()
                return

            except Exception as e:
                failure_count += 1
                print(
                    f"[Stream {stream_cfg.camera_id}] Error #{failure_count}: {e}"
                )
                if failure_count >= max_failures:
                    print(
                        f"[Stream {stream_cfg.camera_id}] Circuit breaker open "
                        f"after {max_failures} failures"
                    )
                    await asyncio.sleep(300)  # Back off 5 minutes
                    failure_count = 0
                else:
                    backoff = min(2 ** failure_count, 60)
                    await asyncio.sleep(backoff)  # Exponential backoff


# ─────────────────────────────────────────────────────────────────────────────
# FastAPI Application
# ─────────────────────────────────────────────────────────────────────────────

detector: ITAssetDetector
stream_processor: RTSPStreamProcessor


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup and shutdown."""
    global detector, stream_processor
    detector = ITAssetDetector(config)
    await detector.initialize()
    stream_processor = RTSPStreamProcessor(detector, config)
    yield
    # Cleanup
    for camera_id in list(stream_processor._active_streams.keys()):
        await stream_processor.stop_stream(camera_id)
    await detector.kafka.close()


app = FastAPI(
    title="AI-ITAMS Vision Service",
    description="Computer Vision pipeline for IT asset detection, tracking, and identification",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.allowed_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Health Check ─────────────────────────────────────────────────────────────

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "active_streams": len(stream_processor._active_streams),
        "models_loaded": detector._initialized,
        "timestamp": datetime.utcnow().isoformat(),
    }


# ── Single Frame Detection ────────────────────────────────────────────────────

@app.post("/api/v1/vision/detect", response_model=FrameDetectionResult)
async def detect_assets(file: UploadFile, camera_id: str, mode: str = "fast"):
    """
    Detect IT assets in an uploaded image.

    - **mode=fast**: YOLOv11 TensorRT, ~10ms, ideal for real-time
    - **mode=accurate**: YOLOv11x, ~20ms, higher mAP
    - **mode=audit**: RT-DETR, ~30ms, highest accuracy for audits
    - **mode=zero_shot**: Grounding DINO, open-vocabulary detection
    """
    if mode not in ("fast", "accurate", "audit", "zero_shot"):
        raise HTTPException(400, f"Invalid mode: {mode}")

    contents = await file.read()
    np_array = np.frombuffer(contents, dtype=np.uint8)
    frame = cv2.imdecode(np_array, cv2.IMREAD_COLOR)

    if frame is None:
        raise HTTPException(400, "Cannot decode image")

    return await detector.detect_frame(frame, camera_id, mode=mode)


# ── Stream Management ─────────────────────────────────────────────────────────

@app.post("/api/v1/vision/stream/start", status_code=202)
async def start_stream(cfg: StreamConfig):
    """Start processing an RTSP camera stream."""
    try:
        await stream_processor.start_stream(cfg)
        return {"status": "started", "camera_id": cfg.camera_id}
    except ValueError as e:
        raise HTTPException(409, str(e))


@app.post("/api/v1/vision/stream/stop/{camera_id}", status_code=200)
async def stop_stream(camera_id: str):
    """Stop processing a camera stream."""
    try:
        await stream_processor.stop_stream(camera_id)
        return {"status": "stopped", "camera_id": camera_id}
    except ValueError as e:
        raise HTTPException(404, str(e))


@app.get("/api/v1/vision/cameras")
async def list_active_cameras():
    """List all actively processing camera streams."""
    return {
        "active_cameras": list(stream_processor._active_streams.keys()),
        "count": len(stream_processor._active_streams),
    }


# ── WebSocket Live Feed ───────────────────────────────────────────────────────

@app.websocket("/ws/vision/live/{camera_id}")
async def live_detection_feed(websocket: WebSocket, camera_id: str):
    """
    WebSocket endpoint for live detection results.
    Dashboard connects here to receive real-time asset detection events.
    """
    await websocket.accept()
    # Subscribe to Redis channel for this camera
    redis_client = RedisClient(config.redis_url)
    pubsub = redis_client.pubsub()
    await pubsub.subscribe(f"camera:detections:{camera_id}")

    try:
        async for message in pubsub.listen():
            if message["type"] == "message":
                await websocket.send_text(message["data"])
    except Exception:
        pass
    finally:
        await pubsub.unsubscribe(f"camera:detections:{camera_id}")
        await websocket.close()


# ── Batch Detection ───────────────────────────────────────────────────────────

@app.post("/api/v1/vision/batch")
async def batch_detect(files: list[UploadFile], camera_id: str, mode: str = "accurate"):
    """
    Batch detect assets across multiple images.
    Used for audit mode — upload a set of audit photos.
    """
    results = []
    for file in files:
        contents = await file.read()
        np_array = np.frombuffer(contents, dtype=np.uint8)
        frame = cv2.imdecode(np_array, cv2.IMREAD_COLOR)
        if frame is not None:
            result = await detector.detect_frame(frame, camera_id, mode=mode)
            results.append(result.model_dump())
    return {"results": results, "total_frames": len(results)}
