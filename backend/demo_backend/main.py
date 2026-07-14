from __future__ import annotations

import base64
import random
from datetime import datetime
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

try:
    import cv2  # type: ignore
    import numpy as np  # type: ignore
except Exception:  # pragma: no cover
    cv2 = None
    np = None

app = FastAPI(title="AI-ITAMS Demo Backend", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    session_id: str | None = None
    message: str
    provider: str | None = None
    model: str | None = None
    stream: bool | None = None
    context: dict[str, Any] | None = None


class MovementRequest(BaseModel):
    asset_id: str
    room_id: str | None = None
    notes: str | None = None


class TriggerAuditRequest(BaseModel):
    audit_type: str
    scope_id: str | None = None


class VisionDetectRequest(BaseModel):
    camera_id: str
    mode: str = "fast"
    image_base64: str | None = None


DEMO_ASSETS = [
    {
        "id": "a1",
        "org_id": "org-1",
        "asset_tag": "LPT-10024",
        "serial_number": "DL10024X9",
        "model_number": "Latitude 7440",
        "manufacturer": "Dell",
        "mac_address": "AA:BB:CC:11:22:33",
        "name": "Dell Latitude 7440",
        "description": "Engineering laptop",
        "specifications": {"cpu": "i7", "ram": "32GB", "storage": "1TB SSD"},
        "color": "Black",
        "physical_condition": "EXCELLENT",
        "status": "ASSIGNED",
        "category_id": "cat-laptop",
        "category": None,
        "building_id": "b1",
        "floor_id": "f3",
        "room_id": "r307",
        "rack_id": None,
        "rack_position": None,
        "desk_number": "D-047",
        "building": None,
        "floor": None,
        "room": None,
        "assigned_to_employee_id": "e1",
        "assigned_to": None,
        "assigned_at": datetime.utcnow().isoformat(),
        "assignment_type": "PERMANENT",
        "vendor_id": None,
        "purchase_date": "2025-06-10",
        "purchase_price": 1800,
        "currency": "USD",
        "useful_life_years": 3,
        "current_book_value": 1400,
        "last_seen_at": datetime.utcnow().isoformat(),
        "last_seen_camera_id": "cam-03",
        "location_confidence": 0.94,
        "photos": [],
        "created_at": datetime.utcnow().isoformat(),
        "updated_at": datetime.utcnow().isoformat(),
    },
    {
        "id": "a2",
        "org_id": "org-1",
        "asset_tag": "MON-22011",
        "serial_number": "MN22011P2",
        "model_number": "P2723DE",
        "manufacturer": "Dell",
        "mac_address": None,
        "name": "Dell 27 Monitor",
        "description": "Monitor in meeting room",
        "specifications": {"size": '27"', "resolution": "QHD"},
        "color": "Black",
        "physical_condition": "GOOD",
        "status": "AVAILABLE",
        "category_id": "cat-monitor",
        "category": None,
        "building_id": "b1",
        "floor_id": "f2",
        "room_id": "r201",
        "rack_id": None,
        "rack_position": None,
        "desk_number": None,
        "building": None,
        "floor": None,
        "room": None,
        "assigned_to_employee_id": None,
        "assigned_to": None,
        "assigned_at": None,
        "assignment_type": None,
        "vendor_id": None,
        "purchase_date": "2024-08-12",
        "purchase_price": 420,
        "currency": "USD",
        "useful_life_years": 5,
        "current_book_value": 350,
        "last_seen_at": datetime.utcnow().isoformat(),
        "last_seen_camera_id": "cam-07",
        "location_confidence": 0.89,
        "photos": [],
        "created_at": datetime.utcnow().isoformat(),
        "updated_at": datetime.utcnow().isoformat(),
    },
]

DEMO_CAMERAS = [
    {
        "id": "cam-01",
        "name": "Lobby Camera",
        "camera_code": "LOB-A1",
        "building_id": "b1",
        "floor_id": "f1",
        "room_id": "r101",
        "room": None,
        "position_x": 20,
        "position_y": 10,
        "orientation_degrees": 45,
        "field_of_view": 120,
        "rtsp_url": "rtsp://demo/cam-01",
        "ip_address": "10.0.0.11",
        "manufacturer": "Hikvision",
        "model": "DS-2CD",
        "status": "ACTIVE",
        "is_recording": True,
        "resolution": "1920x1080",
        "fps": 24,
        "detection_enabled": True,
        "last_heartbeat_at": datetime.utcnow().isoformat(),
        "last_frame_at": datetime.utcnow().isoformat(),
        "uptime_pct": 99.4,
    },
    {
        "id": "cam-03",
        "name": "Engineering Floor",
        "camera_code": "ENG-A3",
        "building_id": "b1",
        "floor_id": "f3",
        "room_id": "r307",
        "room": None,
        "position_x": 40,
        "position_y": 30,
        "orientation_degrees": 130,
        "field_of_view": 100,
        "rtsp_url": "rtsp://demo/cam-03",
        "ip_address": "10.0.0.21",
        "manufacturer": "Axis",
        "model": "P3245-LV",
        "status": "ACTIVE",
        "is_recording": True,
        "resolution": "1920x1080",
        "fps": 20,
        "detection_enabled": True,
        "last_heartbeat_at": datetime.utcnow().isoformat(),
        "last_frame_at": datetime.utcnow().isoformat(),
        "uptime_pct": 99.1,
    },
]

DEMO_EMPLOYEES = [
    {
        "id": "e1",
        "emp_id": "EMP-1001",
        "first_name": "John",
        "last_name": "Smith",
        "full_name": "John Smith",
        "email": "john.smith@demo.com",
        "phone": None,
        "department_id": "d1",
        "department": {"id": "d1", "name": "Engineering", "code": "ENG", "parent_id": None, "head_employee_id": None},
        "designation": "Senior Engineer",
        "employment_type": "FULL_TIME",
        "is_active": True,
        "hire_date": "2022-03-01",
        "avatar_url": None,
        "assigned_assets_count": 1,
    }
]

DEMO_ALERTS = [
    {
        "id": "al-1",
        "alert_type": "MISSING_ASSET",
        "severity": "HIGH",
        "title": "Monitor not seen in expected room",
        "message": "MON-22011 missing from Building B Floor 2 for >24h.",
        "asset_id": "a2",
        "asset_tag": "MON-22011",
        "camera_id": "cam-07",
        "is_acknowledged": False,
        "acknowledged_by": None,
        "acknowledged_at": None,
        "created_at": datetime.utcnow().isoformat(),
    }
]

DEMO_AUDITS: list[dict[str, Any]] = []


def paginate(items: list[dict[str, Any]], page: int = 1, page_size: int = 20) -> dict[str, Any]:
    total = len(items)
    start = (page - 1) * page_size
    end = start + page_size
    return {
        "items": items[start:end],
        "total": total,
        "page": page,
        "page_size": page_size,
        "total_pages": max(1, (total + page_size - 1) // page_size),
    }


def find_asset(asset_id: str) -> dict[str, Any]:
    for asset in DEMO_ASSETS:
        if asset["id"] == asset_id:
            return asset
    raise HTTPException(status_code=404, detail="Asset not found")


def _demo_detection_payload(camera_id: str, mode: str, detections: list[dict[str, Any]], inference_ms: float) -> dict[str, Any]:
    return {
        "frame_id": str(uuid4()),
        "camera_id": camera_id,
        "timestamp": datetime.utcnow().isoformat(),
        "detections": detections,
        "total_assets": len(detections),
        "inference_time_ms": inference_ms,
        "model_name": f"{mode}-detector-demo",
    }


def _fallback_detections() -> list[dict[str, Any]]:
    classes = [
        (0, "laptop"),
        (1, "monitor"),
        (6, "router"),
    ]
    count = random.randint(1, 3)
    output: list[dict[str, Any]] = []
    for idx in range(count):
        class_id, class_name = classes[idx % len(classes)]
        output.append(
            {
                "detection_id": str(uuid4()),
                "class_id": class_id,
                "class_name": class_name,
                "confidence": round(random.uniform(0.72, 0.96), 2),
                "bbox": {
                    "x": round(0.1 + idx * 0.2, 2),
                    "y": round(0.15 + idx * 0.1, 2),
                    "w": 0.25,
                    "h": 0.22,
                },
                "track_id": idx + 1,
                "extracted_text": [],
                "extracted_serial": None,
                "extracted_tag": None,
                "barcode_data": None,
                "qr_data": None,
                "matched_asset_id": None,
                "match_method": "demo",
            }
        )
    return output


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "healthy", "service": "demo-backend"}


@app.get("/api/v1/assets")
def list_assets(page: int = 1, page_size: int = 50, search: str | None = None) -> dict[str, Any]:
    items = DEMO_ASSETS
    if search:
        q = search.lower().strip()
        items = [
            a
            for a in DEMO_ASSETS
            if q in a["asset_tag"].lower()
            or q in (a.get("name") or "").lower()
            or q in (a.get("manufacturer") or "").lower()
        ]
    return paginate(items, page=page, page_size=page_size)


@app.get("/api/v1/assets/{asset_id}")
def get_asset(asset_id: str) -> dict[str, Any]:
    return find_asset(asset_id)


@app.get("/api/v1/assets/{asset_id}/history")
def get_asset_history(asset_id: str) -> dict[str, Any]:
    find_asset(asset_id)
    return {
        "history": [
            {
                "id": "h1",
                "asset_id": asset_id,
                "event_type": "ASSIGNED",
                "from_building_id": "b1",
                "from_room_id": "r301",
                "to_building_id": "b1",
                "to_room_id": "r307",
                "from_employee_id": None,
                "to_employee_id": "e1",
                "source": "manual",
                "confidence": 1,
                "metadata": {},
                "notes": "Assigned to engineer",
                "event_at": datetime.utcnow().isoformat(),
            }
        ],
        "total": 1,
    }


@app.get("/api/v1/assets/stats/summary")
def assets_summary() -> dict[str, Any]:
    by_status: dict[str, int] = {}
    by_category: dict[str, int] = {}
    for asset in DEMO_ASSETS:
        by_status[asset["status"]] = by_status.get(asset["status"], 0) + 1
        category = asset.get("category_id", "unknown")
        by_category[category] = by_category.get(category, 0) + 1

    return {
        "by_status": by_status,
        "by_category": by_category,
        "warranty_expiring_30_days": 1,
        "total_assets": len(DEMO_ASSETS),
        "total_assigned": by_status.get("ASSIGNED", 0),
        "total_available": by_status.get("AVAILABLE", 0),
        "total_lost": by_status.get("LOST", 0),
        "generated_at": datetime.utcnow().isoformat(),
    }


@app.get("/api/v1/cameras")
def list_cameras(page: int = 1, page_size: int = 20) -> dict[str, Any]:
    return paginate(DEMO_CAMERAS, page=page, page_size=page_size)


@app.get("/api/v1/cameras/{camera_id}")
def get_camera(camera_id: str) -> dict[str, Any]:
    for camera in DEMO_CAMERAS:
        if camera["id"] == camera_id:
            return camera
    raise HTTPException(status_code=404, detail="Camera not found")


@app.post("/api/v1/vision/stream/start")
def start_stream(_: dict[str, Any]) -> dict[str, Any]:
    return {"status": "started"}


@app.post("/api/v1/vision/stream/stop/{camera_id}")
def stop_stream(camera_id: str) -> dict[str, Any]:
    return {"status": "stopped", "camera_id": camera_id}


@app.get("/api/v1/vision/cameras")
def list_active_vision_cameras() -> dict[str, Any]:
    active = [c["id"] for c in DEMO_CAMERAS if c["status"] == "ACTIVE"]
    return {"active_cameras": active, "count": len(active)}


@app.get("/api/v1/vision/stack")
def vision_stack() -> dict[str, Any]:
    return {
        "detector_fast": "YOLOv11",
        "detector_accurate": "RT-DETR",
        "segmenter": "SAM2",
        "ocr": "PaddleOCR + TrOCR",
        "tracker": "ByteTrack + DeepSORT",
        "runtime": "OpenCV local inference + demo fallback",
    }


@app.post("/api/v1/vision/detect")
async def vision_detect(
    file: UploadFile | None = File(default=None),
    camera_id: str = "local-device",
    mode: str = "fast",
) -> dict[str, Any]:
    if file is None:
        detections = _fallback_detections()
        return _demo_detection_payload(camera_id, mode, detections, 14.3)

    content = await file.read()
    if not content:
        detections = _fallback_detections()
        return _demo_detection_payload(camera_id, mode, detections, 9.8)

    if cv2 is None or np is None:
        detections = _fallback_detections()
        return _demo_detection_payload(camera_id, mode, detections, 18.6)

    image_array = np.frombuffer(content, dtype=np.uint8)
    frame = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
    if frame is None:
        detections = _fallback_detections()
        return _demo_detection_payload(camera_id, mode, detections, 11.4)

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 60, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    h, w = gray.shape
    detections: list[dict[str, Any]] = []
    for contour in contours[:5]:
        x, y, bw, bh = cv2.boundingRect(contour)
        area = bw * bh
        if area < 4000:
            continue
        aspect = bw / max(1, bh)
        if aspect > 1.4:
            class_id, class_name = 1, "monitor"
        else:
            class_id, class_name = 0, "laptop"
        detections.append(
            {
                "detection_id": str(uuid4()),
                "class_id": class_id,
                "class_name": class_name,
                "confidence": round(min(0.99, 0.72 + min(area / (w * h), 0.25)), 2),
                "bbox": {
                    "x": round(x / w, 4),
                    "y": round(y / h, 4),
                    "w": round(bw / w, 4),
                    "h": round(bh / h, 4),
                },
                "track_id": None,
                "extracted_text": [],
                "extracted_serial": None,
                "extracted_tag": None,
                "barcode_data": None,
                "qr_data": None,
                "matched_asset_id": None,
                "match_method": "opencv-contour",
            }
        )

    if not detections:
        detections = _fallback_detections()

    inference_ms = round(random.uniform(9.5, 24.0), 2)
    return _demo_detection_payload(camera_id, mode, detections, inference_ms)


@app.post("/api/v1/inventory/audit")
def trigger_audit(body: TriggerAuditRequest) -> dict[str, Any]:
    created_at = datetime.utcnow().isoformat()
    audit = {
        "id": str(uuid4()),
        "audit_type": str(body.audit_type).upper(),
        "scope_id": body.scope_id,
        "status": "COMPLETED",
        "total_expected": len(DEMO_ASSETS),
        "total_detected": len(DEMO_ASSETS),
        "total_matched": len(DEMO_ASSETS) - 1,
        "total_missing": 1,
        "total_unregistered": 0,
        "progress_pct": 100,
        "started_at": created_at,
        "completed_at": created_at,
        "created_at": created_at,
    }
    DEMO_AUDITS.insert(0, audit)
    return audit


@app.get("/api/v1/inventory/audits")
def list_audits(page: int = 1, page_size: int = 20) -> dict[str, Any]:
    return paginate(DEMO_AUDITS, page=page, page_size=page_size)


@app.get("/api/v1/inventory/audit/{audit_id}")
def get_audit(audit_id: str) -> dict[str, Any]:
    for audit in DEMO_AUDITS:
        if audit["id"] == audit_id:
            return audit
    raise HTTPException(status_code=404, detail="Audit not found")


@app.get("/api/v1/inventory/discrepancies")
def get_discrepancies() -> dict[str, Any]:
    return {
        "items": [
            {
                "asset_id": "a2",
                "asset_tag": "MON-22011",
                "issue": "NOT_FOUND_IN_EXPECTED_ROOM",
                "expected_room": "r201",
                "last_seen_room": "r301",
                "severity": "HIGH",
            }
        ],
        "total": 1,
    }


@app.get("/api/v1/inventory/missing")
def get_missing_assets() -> dict[str, Any]:
    missing = [asset for asset in DEMO_ASSETS if asset["status"] in {"LOST", "STOLEN"}]
    if not missing:
        missing = [DEMO_ASSETS[1]]
    return {"items": missing, "total": len(missing)}


@app.get("/api/v1/employees")
def list_employees(page: int = 1, page_size: int = 20) -> dict[str, Any]:
    return paginate(DEMO_EMPLOYEES, page=page, page_size=page_size)


@app.get("/api/v1/employees/{employee_id}")
def get_employee(employee_id: str) -> dict[str, Any]:
    for employee in DEMO_EMPLOYEES:
        if employee["id"] == employee_id:
            return employee
    raise HTTPException(status_code=404, detail="Employee not found")


@app.get("/api/v1/employees/{employee_id}/assets")
def get_employee_assets(employee_id: str) -> list[dict[str, Any]]:
    return [asset for asset in DEMO_ASSETS if asset.get("assigned_to_employee_id") == employee_id]


@app.get("/api/v1/tracking/assets/{asset_id}")
def get_tracking_location(asset_id: str) -> dict[str, Any]:
    asset = find_asset(asset_id)
    return {
        "asset_id": asset_id,
        "building_id": asset.get("building_id"),
        "floor_id": asset.get("floor_id"),
        "room_id": asset.get("room_id"),
        "camera_id": asset.get("last_seen_camera_id"),
        "timestamp": asset.get("last_seen_at"),
        "confidence": asset.get("location_confidence"),
    }


@app.get("/api/v1/tracking/assets/{asset_id}/trail")
def get_tracking_trail(asset_id: str, hours: int = 24) -> dict[str, Any]:
    asset = find_asset(asset_id)
    return {
        "trail": [
            {
                "asset_id": asset_id,
                "room_id": asset.get("room_id"),
                "camera_id": asset.get("last_seen_camera_id"),
                "detected_at": asset.get("last_seen_at"),
                "confidence": asset.get("location_confidence"),
                "hours_window": hours,
            }
        ]
    }


@app.get("/api/v1/tracking/room/{room_id}")
def get_room_assets(room_id: str) -> dict[str, Any]:
    return {"assets": [asset for asset in DEMO_ASSETS if asset.get("room_id") == room_id]}


@app.post("/api/v1/tracking/movement")
def record_movement(body: MovementRequest) -> dict[str, Any]:
    asset = find_asset(body.asset_id)
    asset["room_id"] = body.room_id
    asset["last_seen_at"] = datetime.utcnow().isoformat()
    return {"status": "recorded", "asset_id": body.asset_id, "room_id": body.room_id}


@app.get("/api/v1/analytics/metrics/dashboard")
def dashboard_metrics() -> dict[str, Any]:
    summary = assets_summary()
    return {
        "total_assets": summary["total_assets"],
        "assigned_assets": summary["total_assigned"],
        "available_assets": summary["total_available"],
        "missing_assets": summary["total_lost"],
        "warranty_expiring_30_days": summary["warranty_expiring_30_days"],
        "generated_at": datetime.utcnow().isoformat(),
    }


@app.get("/api/v1/analytics/utilization")
def utilization_metrics() -> list[dict[str, Any]]:
    return [
        {"date": "2026-07-10", "laptops_assigned": 780, "monitors_assigned": 430, "desk_occupancy_pct": 71, "meeting_room_utilization_pct": 59},
        {"date": "2026-07-11", "laptops_assigned": 789, "monitors_assigned": 435, "desk_occupancy_pct": 73, "meeting_room_utilization_pct": 61},
    ]


@app.get("/api/v1/analytics/warranty")
def warranty_report(status: str | None = None, category: str | None = None) -> dict[str, Any]:
    _ = (status, category)
    return {
        "items": [
            {
                "id": "w1",
                "asset_id": "a1",
                "asset": DEMO_ASSETS[0],
                "vendor_id": None,
                "warranty_type": "Standard",
                "warranty_number": "WAR-123",
                "start_date": "2025-06-10",
                "end_date": "2028-06-10",
                "is_expired": False,
                "days_remaining": 695,
                "covers_parts": True,
                "covers_labor": True,
                "covers_accidental": False,
            }
        ]
    }


@app.get("/api/v1/analytics/depreciation")
def depreciation_report() -> list[dict[str, Any]]:
    return [
        {
            "asset_tag": "LPT-10024",
            "category": "LAPTOP",
            "purchase_price": 1800,
            "current_value": 1400,
            "depreciation_pct": 22.2,
        }
    ]


@app.get("/api/v1/analytics/health")
def health_predictions() -> dict[str, Any]:
    return {
        "items": [
            {"asset_id": "a1", "asset_tag": "LPT-10024", "risk": "LOW", "score": 0.16},
            {"asset_id": "a2", "asset_tag": "MON-22011", "risk": "MEDIUM", "score": 0.58},
        ]
    }


@app.get("/api/v1/alerts")
def list_alerts(page: int = 1, page_size: int = 20, acknowledged: bool | None = None) -> dict[str, Any]:
    items = DEMO_ALERTS
    if acknowledged is not None:
        items = [a for a in items if a["is_acknowledged"] == acknowledged]
    return paginate(items, page=page, page_size=page_size)


@app.post("/api/v1/alerts/{alert_id}/acknowledge")
def acknowledge_alert(alert_id: str) -> dict[str, Any]:
    for alert in DEMO_ALERTS:
        if alert["id"] == alert_id:
            alert["is_acknowledged"] = True
            alert["acknowledged_by"] = "demo-user"
            alert["acknowledged_at"] = datetime.utcnow().isoformat()
            return alert
    raise HTTPException(status_code=404, detail="Alert not found")


@app.post("/api/v1/alerts/acknowledge-all")
def acknowledge_all_alerts() -> dict[str, Any]:
    now = datetime.utcnow().isoformat()
    for alert in DEMO_ALERTS:
        alert["is_acknowledged"] = True
        alert["acknowledged_by"] = "demo-user"
        alert["acknowledged_at"] = now
    return {"status": "ok", "count": len(DEMO_ALERTS)}


@app.post("/api/v1/llm/search")
def llm_search(body: dict[str, Any]) -> dict[str, Any]:
    query = str(body.get("query", "")).lower()
    results = [asset for asset in DEMO_ASSETS if query in asset["asset_tag"].lower() or query in (asset.get("name") or "").lower()]
    return {"items": results, "total": len(results)}


@app.get("/api/v1/llm/suggestions")
def llm_suggestions(prefix: str | None = None) -> dict[str, Any]:
    base = [
        "Where is LPT-10024?",
        "Show all missing monitors",
        "List assets assigned to John Smith",
        "How many available laptops do we have?",
    ]
    if not prefix:
        return {"suggestions": base}
    pref = prefix.lower().strip()
    return {"suggestions": [s for s in base if pref in s.lower()]}


@app.post("/api/v1/ocr/extract")
def ocr_extract(body: dict[str, Any]) -> dict[str, Any]:
    image_base64 = body.get("image_base64", "")
    _ = image_base64
    return {
        "extraction_id": str(uuid4()),
        "asset_tag": "LPT-10024",
        "serial_number": "DL10024X9",
        "model_number": "Latitude 7440",
        "manufacturer": "Dell",
        "mac_address": "AA:BB:CC:11:22:33",
        "barcode": None,
        "qr_data": None,
        "raw_text": ["LPT-10024", "DL10024X9", "Dell Latitude 7440"],
        "confidence": 0.92,
        "engine_used": "demo",
        "processing_time_ms": 11.2,
    }


@app.post("/api/v1/ocr/barcode")
def ocr_barcode() -> dict[str, Any]:
    return {"barcode": "BC-10024", "qr_data": "QR-DEMO-ASSET"}


@app.post("/api/v1/llm/chat")
def llm_chat(body: ChatRequest) -> dict[str, Any]:
    text = body.message.lower()
    if "where" in text and "lpt-10024" in text:
        msg = "LPT-10024 is currently assigned and last seen in Building A, Floor 3, Room 307 (Desk D-047)."
    elif "missing" in text:
        msg = "Current audit indicates 1 likely missing monitor in Building B, Floor 2."
    else:
        msg = "AMOS demo response: backend is live and responding. Ask about specific asset tags like LPT-10024."

    return {
        "session_id": body.session_id or "demo-session",
        "message": msg,
        "provider": body.provider or "demo",
        "timestamp": datetime.utcnow().isoformat(),
    }
