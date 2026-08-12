import csv
import json
from pathlib import Path

import torch
from ultralytics import YOLO


# --------------------
# Paths
# --------------------
DATA_DIR = Path(
    "/hdd/huda/rsna_workspace/yolo_cls_dataset"
)

PROJECT_DIR = Path(
    "/hdd/huda/rsna_workspace/yolo_cls_results"
)

SUMMARY_CSV = (
    PROJECT_DIR / "yolo_classification_summary.csv"
)


# --------------------
# Models
# --------------------
MODELS = [
    "yolov8n-cls.pt",
    "yolov8s-cls.pt",
    "yolov8m-cls.pt",
    "yolov8l-cls.pt",
]


# --------------------
# Training settings
# --------------------
EPOCHS = 50
IMAGE_SIZE = 1024
BATCH_SIZE = 16
WORKERS = 8


# --------------------
# Train and test one model
# --------------------
def train_and_test(model_name):

    run_name = model_name.replace(
        ".pt",
        "_rsna_cls"
    )

    print(
        f"\nTraining {model_name}"
    )

    # Load pretrained YOLO
    # classification model
    model = YOLO(model_name)

    model.train(
        data=str(DATA_DIR),
        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        workers=WORKERS,
        project=str(PROJECT_DIR),
        name=run_name,
        exist_ok=True,

        # Light augmentation used
        # for chest X-rays
        flipud=0.0,
        fliplr=0.5,
        scale=0.2,
        translate=0.05,
        degrees=5.0,

        mixup=0.05,
        cutmix=0.05,

        patience=10,
    )

    # --------------------
    # Load best checkpoint
    # --------------------
    best_weights = (
        PROJECT_DIR
        / run_name
        / "weights"
        / "best.pt"
    )

    best_model = YOLO(
        str(best_weights)
    )

    # --------------------
    # Test split
    # --------------------
    results = best_model.val(
        data=str(DATA_DIR),
        split="test",
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        workers=WORKERS,
        project=str(PROJECT_DIR),
        name=f"{run_name}_test",
        exist_ok=True,
        plots=True,
        save_json=True,
    )

    metrics = (
        getattr(
            results,
            "results_dict",
            {}
        )
        or {}
    )

    summary = {
        "model": model_name,
        "top1": metrics.get(
            "metrics/accuracy_top1"
        ),
        "top5": metrics.get(
            "metrics/accuracy_top5"
        ),
        "precision": metrics.get(
            "metrics/precision"
        ),
        "recall": metrics.get(
            "metrics/recall"
        ),
        "f1": metrics.get(
            "metrics/f1"
        ),
    }

    # Save individual model metrics
    output_json = (
        PROJECT_DIR
        / f"{run_name}_test"
        / "summary_metrics.json"
    )

    with open(
        output_json,
        "w"
    ) as file:

        json.dump(
            summary,
            file,
            indent=2
        )

    print(
        f"Finished {model_name}"
    )

    return summary


# --------------------
# Main
# --------------------
if __name__ == "__main__":

    PROJECT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print(
        f"CUDA available: "
        f"{torch.cuda.is_available()}"
    )

    all_results = []

    for model_name in MODELS:

        result = train_and_test(
            model_name
        )

        all_results.append(
            result
        )

    # --------------------
    # Save combined summary
    # --------------------
    if all_results:

        fieldnames = [
            "model",
            "top1",
            "top5",
            "precision",
            "recall",
            "f1",
        ]

        with open(
            SUMMARY_CSV,
            "w",
            newline=""
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames
            )

            writer.writeheader()

            writer.writerows(
                all_results
            )

        print(
            f"\nSummary saved to:"
            f"\n{SUMMARY_CSV}"
        )
