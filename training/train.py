"""
AI-ITAMS YOLOv11 Training Pipeline
====================================
Fine-tuning YOLOv11 on IT asset dataset for 16 classes.

Classes:
  0: laptop
  1: monitor
  2: docking_station
  3: keyboard
  4: mouse
  5: printer
  6: router
  7: switch
  8: server
  9: desktop
  10: mobile_phone
  11: tablet
  12: cctv_camera
  13: ups
  14: projector
  15: meeting_room_device

Training Strategy:
  - Base model: YOLOv11x (largest, best mAP)
  - Fine-tuning on custom IT asset dataset
  - Multi-GPU DDP training (8x A100 80GB)
  - Progressive resizing (640 → 1280)
  - Mosaic + MixUp augmentation
  - TensorRT export for production
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO
import mlflow
import mlflow.pytorch

# ─────────────────────────────────────────────────────────────────────────────
# Dataset Configuration
# ─────────────────────────────────────────────────────────────────────────────

DATASET_CONFIG = {
    "path": "./data/it_assets",
    "train": "images/train",
    "val": "images/val",
    "test": "images/test",
    "nc": 16,
    "names": [
        "laptop", "monitor", "docking_station", "keyboard", "mouse",
        "printer", "router", "switch", "server", "desktop",
        "mobile_phone", "tablet", "cctv_camera", "ups",
        "projector", "meeting_room_device",
    ],
}

# Class weights for imbalanced dataset (servers/switches harder to label)
CLASS_WEIGHTS = [
    1.0,   # laptop — abundant in dataset
    1.0,   # monitor
    2.0,   # docking_station — few samples
    0.8,   # keyboard — very abundant
    0.8,   # mouse — very abundant
    1.2,   # printer
    1.5,   # router — fewer samples
    1.5,   # switch — fewer samples
    2.0,   # server — critical, few samples
    1.0,   # desktop
    1.0,   # mobile_phone
    1.0,   # tablet
    1.8,   # cctv_camera — often partially visible
    2.0,   # ups — few samples, unusual shape
    1.5,   # projector
    2.0,   # meeting_room_device — diverse shapes
]


# ─────────────────────────────────────────────────────────────────────────────
# Hyperparameter Configuration
# ─────────────────────────────────────────────────────────────────────────────

HYPERPARAMS = {
    # Core training
    "epochs": 300,
    "patience": 50,                 # Early stopping patience
    "batch": 16,                    # Per GPU batch size
    "imgsz": 1280,                  # Input image size (high-res for small text/labels)
    "workers": 8,

    # Learning rate
    "lr0": 0.01,                    # Initial learning rate
    "lrf": 0.01,                    # Final LR = lr0 * lrf
    "momentum": 0.937,
    "weight_decay": 0.0005,
    "warmup_epochs": 3.0,
    "warmup_momentum": 0.8,
    "warmup_bias_lr": 0.1,

    # Loss weights
    "box": 7.5,                     # Box loss weight
    "cls": 0.5,                     # Classification loss weight
    "dfl": 1.5,                     # DFL loss weight

    # Augmentation
    "hsv_h": 0.015,                 # Hue augmentation
    "hsv_s": 0.7,                   # Saturation augmentation
    "hsv_v": 0.4,                   # Value augmentation
    "degrees": 10.0,                # Rotation (assets can be slightly rotated)
    "translate": 0.1,
    "scale": 0.9,                   # Scale augmentation
    "shear": 5.0,
    "perspective": 0.0003,          # Camera angle variation
    "flipud": 0.0,                  # No vertical flip (assets have fixed orientation)
    "fliplr": 0.5,                  # Horizontal flip
    "mosaic": 1.0,                  # Mosaic augmentation
    "mixup": 0.15,                  # MixUp augmentation
    "copy_paste": 0.3,              # Copy-paste augmentation (great for small objects)

    # Multi-scale training
    "multi_scale": True,

    # NMS
    "nms": True,
    "conf": 0.001,                  # Low threshold during training
    "iou": 0.7,
}


# ─────────────────────────────────────────────────────────────────────────────
# Training Functions
# ─────────────────────────────────────────────────────────────────────────────

def create_dataset_yaml(data_dir: Path, output_path: Path) -> None:
    """Generate YOLO dataset YAML file."""
    config = {
        **DATASET_CONFIG,
        "path": str(data_dir.absolute()),
    }
    with open(output_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False)
    print(f"[Dataset] YAML written to {output_path}")


def validate_dataset(data_dir: Path) -> dict:
    """Validate dataset structure and report statistics."""
    stats = {}
    for split in ["train", "val", "test"]:
        img_dir = data_dir / "images" / split
        lbl_dir = data_dir / "labels" / split

        if not img_dir.exists():
            print(f"[Warning] {img_dir} does not exist")
            continue

        images = list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png"))
        labels = list(lbl_dir.glob("*.txt")) if lbl_dir.exists() else []

        # Count per-class instances
        class_counts = [0] * 16
        for lbl_file in labels:
            with open(lbl_file) as f:
                for line in f:
                    cls_id = int(line.split()[0])
                    if cls_id < 16:
                        class_counts[cls_id] += 1

        stats[split] = {
            "images": len(images),
            "labels": len(labels),
            "class_distribution": dict(
                zip(DATASET_CONFIG["names"], class_counts)
            ),
        }
        print(f"[Dataset] {split}: {len(images)} images, {sum(class_counts)} annotations")

    return stats


def train(
    model_variant: str = "yolo11x",
    data_yaml: str = "./data/it_assets.yaml",
    resume: bool = False,
    pretrained: bool = True,
    experiment_name: str = "it-asset-detection-v1",
    run_name: str | None = None,
    gpus: str = "0,1,2,3,4,5,6,7",    # Multi-GPU
) -> str:
    """
    Main training function.

    Args:
        model_variant: YOLOv11 variant (yolo11n, yolo11s, yolo11m, yolo11l, yolo11x)
        data_yaml: Path to dataset YAML
        resume: Resume from last checkpoint
        pretrained: Use ImageNet pre-trained weights
        experiment_name: MLflow experiment name
        run_name: MLflow run name
        gpus: GPU device string

    Returns:
        Path to best model weights
    """
    print(f"[Training] Starting YOLOv11 training: {model_variant}")
    print(f"[Training] GPUs: {gpus}")
    print(f"[Training] Dataset: {data_yaml}")

    # ── MLflow tracking ──────────────────────────────────────────────────────
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name=run_name or f"{model_variant}-{experiment_name}") as run:

        # Log hyperparameters
        mlflow.log_params({
            "model_variant": model_variant,
            "epochs": HYPERPARAMS["epochs"],
            "imgsz": HYPERPARAMS["imgsz"],
            "batch": HYPERPARAMS["batch"],
            "lr0": HYPERPARAMS["lr0"],
            "augmentation": "mosaic+mixup+copy_paste",
        })

        # ── Load model ────────────────────────────────────────────────────────
        if resume:
            model = YOLO("./runs/detect/train/weights/last.pt")
            print("[Training] Resuming from last checkpoint")
        else:
            # Load pretrained YOLOv11 base
            model_path = f"{model_variant}.pt" if pretrained else f"{model_variant}.yaml"
            model = YOLO(model_path)
            print(f"[Training] Loaded base model: {model_path}")

        # ── Phase 1: Train at 640 (faster convergence) ───────────────────────
        print("[Training] Phase 1: 640px training (100 epochs)")
        results_p1 = model.train(
            data=data_yaml,
            epochs=100,
            imgsz=640,
            batch=HYPERPARAMS["batch"] * 2,  # Larger batch at lower res
            device=gpus,
            project="./runs/detect",
            name="phase1_640",
            **{k: v for k, v in HYPERPARAMS.items()
               if k not in ("epochs", "imgsz", "batch")},
        )

        # ── Phase 2: Fine-tune at 1280 (higher accuracy) ─────────────────────
        print("[Training] Phase 2: 1280px fine-tuning (200 epochs)")
        model = YOLO("./runs/detect/phase1_640/weights/best.pt")
        results = model.train(
            data=data_yaml,
            epochs=200,
            imgsz=1280,
            batch=HYPERPARAMS["batch"],
            device=gpus,
            project="./runs/detect",
            name="phase2_1280",
            lr0=HYPERPARAMS["lr0"] * 0.1,   # Lower LR for fine-tuning
            patience=HYPERPARAMS["patience"],
            **{k: v for k, v in HYPERPARAMS.items()
               if k not in ("epochs", "imgsz", "batch", "lr0")},
        )

        best_model_path = "./runs/detect/phase2_1280/weights/best.pt"

        # ── Evaluation ──────────────────────────────────────────────────────
        metrics = model.val(data=data_yaml, imgsz=1280, device=gpus)

        # Log metrics to MLflow
        mlflow.log_metrics({
            "mAP50": float(metrics.box.map50),
            "mAP50-95": float(metrics.box.map),
            "precision": float(metrics.box.mp),
            "recall": float(metrics.box.mr),
        })

        # Per-class mAP
        for cls_id, cls_name in enumerate(DATASET_CONFIG["names"]):
            if cls_id < len(metrics.box.maps):
                mlflow.log_metric(f"mAP50_{cls_name}", float(metrics.box.maps[cls_id]))

        print(f"\n[Results]")
        print(f"  mAP50:    {metrics.box.map50:.4f}")
        print(f"  mAP50-95: {metrics.box.map:.4f}")
        print(f"  Precision: {metrics.box.mp:.4f}")
        print(f"  Recall:    {metrics.box.mr:.4f}")

        # Log model artifact
        mlflow.log_artifact(best_model_path, artifact_path="weights")

        print(f"\n[MLflow] Run ID: {run.info.run_id}")

    return best_model_path


# ─────────────────────────────────────────────────────────────────────────────
# Export Pipeline
# ─────────────────────────────────────────────────────────────────────────────

def export_for_production(
    model_path: str,
    output_dir: str = "./models/production",
) -> dict[str, str]:
    """
    Export trained model to multiple production formats.

    Formats:
    - TensorRT (.engine): NVIDIA GPU, fastest inference
    - ONNX (.onnx): CPU/GPU cross-platform
    - CoreML (.mlpackage): Apple devices (mobile app)
    - TFLite (.tflite): Android mobile app
    """
    os.makedirs(output_dir, exist_ok=True)
    model = YOLO(model_path)
    exported: dict[str, str] = {}

    # ── TensorRT — Primary production format ─────────────────────────────────
    print("[Export] Exporting to TensorRT (FP16)...")
    trt_path = model.export(
        format="engine",
        device=0,
        half=True,                  # FP16 precision
        batch=1,                    # Single frame inference
        workspace=6,                # 6 GB TRT workspace
        simplify=True,
        dynamic=False,              # Static shapes for best TRT performance
        imgsz=1280,
    )
    dest = f"{output_dir}/yolo11x_it_assets_fp16.engine"
    shutil.copy(str(trt_path), dest)
    exported["tensorrt"] = dest
    print(f"[Export] TensorRT → {dest}")

    # ── ONNX — Cross-platform ─────────────────────────────────────────────────
    print("[Export] Exporting to ONNX...")
    onnx_path = model.export(
        format="onnx",
        imgsz=1280,
        half=False,                 # FP32 ONNX for compatibility
        simplify=True,
        opset=17,
    )
    dest = f"{output_dir}/yolo11x_it_assets.onnx"
    shutil.copy(str(onnx_path), dest)
    exported["onnx"] = dest
    print(f"[Export] ONNX → {dest}")

    # ── CoreML — Apple mobile/desktop ────────────────────────────────────────
    print("[Export] Exporting to CoreML...")
    try:
        cml_path = model.export(
            format="coreml",
            imgsz=640,              # Mobile: lower res
            half=True,
            nms=True,               # Include NMS in model
        )
        dest = f"{output_dir}/yolo11x_it_assets.mlpackage"
        shutil.copytree(str(cml_path), dest, dirs_exist_ok=True)
        exported["coreml"] = dest
        print(f"[Export] CoreML → {dest}")
    except Exception as e:
        print(f"[Warning] CoreML export failed: {e}")

    # ── TensorRT INT8 — Maximum throughput ───────────────────────────────────
    print("[Export] Exporting to TensorRT INT8 (max throughput)...")
    try:
        trt_int8 = model.export(
            format="engine",
            device=0,
            int8=True,              # INT8 quantization — 4x throughput
            data=DATASET_CONFIG["path"] + "/it_assets.yaml",  # Calibration data
            batch=8,                # Larger batch for INT8
            workspace=8,
            imgsz=640,              # Lower res for throughput
        )
        dest = f"{output_dir}/yolo11x_it_assets_int8_b8.engine"
        shutil.copy(str(trt_int8), dest)
        exported["tensorrt_int8"] = dest
        print(f"[Export] TensorRT INT8 → {dest}")
    except Exception as e:
        print(f"[Warning] TensorRT INT8 export failed: {e}")

    # Save export manifest
    manifest = {
        "model_source": model_path,
        "exports": exported,
        "model_info": {
            "classes": DATASET_CONFIG["names"],
            "input_size": 1280,
            "num_classes": 16,
            "architecture": "YOLOv11x",
        },
        "exported_at": __import__("datetime").datetime.utcnow().isoformat(),
    }
    with open(f"{output_dir}/manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"\n[Export] Complete! {len(exported)} formats exported to {output_dir}")
    return exported


# ─────────────────────────────────────────────────────────────────────────────
# Data Preparation
# ─────────────────────────────────────────────────────────────────────────────

def prepare_dataset_from_sources(
    output_dir: str = "./data/it_assets",
    augment_minority_classes: bool = True,
) -> None:
    """
    Prepare training dataset from multiple sources.

    Sources:
    1. Internal enterprise photos (captured by CV cameras)
    2. Open Images Dataset (IT asset categories)
    3. Web-scraped product images
    4. Synthetic data (Blender renders of 3D models)
    5. Augmented versions of minority classes

    Each image needs YOLO annotation format:
    <class_id> <x_center> <y_center> <width> <height> (all normalized 0-1)
    """
    print(f"[Data] Preparing dataset at: {output_dir}")

    # Create directory structure
    for split in ["train", "val", "test"]:
        for subdir in ["images", "labels"]:
            os.makedirs(f"{output_dir}/{subdir}/{split}", exist_ok=True)

    # Stats
    print(f"[Data] Directory structure created")
    print(f"[Data] Next steps:")
    print(f"  1. Place images in {output_dir}/images/train/ etc.")
    print(f"  2. Place YOLO labels in {output_dir}/labels/train/ etc.")
    print(f"  3. Run: python train.py --validate-dataset to check")
    print(f"  4. Run: python train.py --train to start training")


# ─────────────────────────────────────────────────────────────────────────────
# Benchmark
# ─────────────────────────────────────────────────────────────────────────────

def benchmark_model(model_path: str, device: str = "0") -> dict:
    """
    Benchmark model performance across formats.
    Reports: FPS, latency, mAP, GPU memory usage.
    """
    import time
    import numpy as np

    model = YOLO(model_path)

    # Warm-up
    dummy = np.random.randint(0, 255, (1280, 1280, 3), dtype=np.uint8)
    for _ in range(10):
        model.predict(dummy, verbose=False, device=device)

    # Benchmark 100 frames
    latencies = []
    for _ in range(100):
        t = time.perf_counter()
        model.predict(dummy, verbose=False, device=device)
        latencies.append((time.perf_counter() - t) * 1000)

    avg_latency = sum(latencies) / len(latencies)
    p99_latency = sorted(latencies)[98]

    results = {
        "model_path": model_path,
        "device": device,
        "avg_latency_ms": round(avg_latency, 2),
        "p99_latency_ms": round(p99_latency, 2),
        "fps": round(1000 / avg_latency, 1),
        "input_size": "1280x1280",
    }

    print(f"\n[Benchmark] {model_path}")
    print(f"  Avg latency: {avg_latency:.2f} ms")
    print(f"  P99 latency: {p99_latency:.2f} ms")
    print(f"  FPS: {1000 / avg_latency:.1f}")

    return results


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="AI-ITAMS YOLOv11 Training Pipeline")
    subparsers = parser.add_subparsers(dest="command")

    # prepare
    prep = subparsers.add_parser("prepare", help="Prepare dataset structure")
    prep.add_argument("--output", default="./data/it_assets")

    # validate
    val = subparsers.add_parser("validate", help="Validate dataset")
    val.add_argument("--data-dir", default="./data/it_assets")

    # train
    trn = subparsers.add_parser("train", help="Train model")
    trn.add_argument("--model", default="yolo11x", choices=["yolo11n", "yolo11s", "yolo11m", "yolo11l", "yolo11x"])
    trn.add_argument("--data", default="./data/it_assets.yaml")
    trn.add_argument("--resume", action="store_true")
    trn.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    trn.add_argument("--experiment", default="it-asset-detection-v1")

    # export
    exp = subparsers.add_parser("export", help="Export model for production")
    exp.add_argument("--model-path", required=True)
    exp.add_argument("--output-dir", default="./models/production")

    # benchmark
    bench = subparsers.add_parser("benchmark", help="Benchmark model performance")
    bench.add_argument("--model-path", required=True)
    bench.add_argument("--device", default="0")

    args = parser.parse_args()

    if args.command == "prepare":
        prepare_dataset_from_sources(args.output)

    elif args.command == "validate":
        stats = validate_dataset(Path(args.data_dir))
        print(json.dumps(stats, indent=2))

    elif args.command == "train":
        create_dataset_yaml(
            Path(args.data).parent,
            Path("./data/it_assets.yaml"),
        )
        best_model = train(
            model_variant=args.model,
            data_yaml=args.data,
            resume=args.resume,
            gpus=args.gpus,
            experiment_name=args.experiment,
        )
        print(f"\n[Training Complete] Best model: {best_model}")
        # Auto-export
        print("\n[Auto-export] Exporting for production...")
        export_for_production(best_model)

    elif args.command == "export":
        export_for_production(args.model_path, args.output_dir)

    elif args.command == "benchmark":
        benchmark_model(args.model_path, args.device)

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
