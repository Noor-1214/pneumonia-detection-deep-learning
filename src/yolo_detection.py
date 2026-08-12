import json
from pathlib import Path

from ultralytics import YOLO


# --------------------
# Paths
# --------------------
DATA_YAML = Path(
    "/hdd/huda/rsna_workspace/yolo_dataset/data.yaml"
)

PROJECT_DIR = Path(
    "/hdd/huda/rsna_workspace/yolo_results"
)


# --------------------
# Models
# --------------------
MODELS = [
    "yolov8n.pt",
    "yolov8s.pt",
    "yolov8m.pt",
    "yolov8l.pt",
]


# --------------------
# Training settings
# --------------------
IMAGE_SIZE = 1024
EPOCHS = 50
BATCH_SIZE = 16
WORKERS = 8
SEED = 0


# --------------------
# Train one detector
# --------------------
def train_detector(model_name):

    run_name = model_name.replace(
        ".pt",
        "_pneumonia"
    )

    print(
        f"\nTraining {model_name}"
    )

    model = YOLO(
        model_name
    )

    model.train(
        data=str(DATA_YAML),
        imgsz=IMAGE_SIZE,
        epochs=EPOCHS,
        batch=BATCH_SIZE,
        workers=WORKERS,
        seed=SEED,
        project=str(PROJECT_DIR),
        name=run_name,
        exist_ok=True,

        # Conservative augmentation
        # for chest X-rays
        degrees=10.0,
        translate=0.05,
        scale=0.05,
        shear=0.0,

        fliplr=0.5,
        flipud=0.0,

        mosaic=0.0,
        mixup=0.0,
        copy_paste=0.0,

        # No colour jitter for
        # grayscale radiographs
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.0,
    )

    # --------------------
    # Validation
    # --------------------
    metrics = model.val(
        data=str(DATA_YAML),
        imgsz=IMAGE_SIZE,
        project=str(PROJECT_DIR),
        name=f"{run_name}_val",
        exist_ok=True,
    )

    results_dict = (
        getattr(
            metrics,
            "results_dict",
            {}
        )
        or {}
    )

    summary = {
        "model": model_name,

        "precision":
            results_dict.get(
                "metrics/precision(B)",
                results_dict.get(
                    "metrics/precision",
                    0.0
                )
            ),

        "recall":
            results_dict.get(
                "metrics/recall(B)",
                results_dict.get(
                    "metrics/recall",
                    0.0
                )
            ),

        "mAP50":
            results_dict.get(
                "metrics/mAP50(B)",
                results_dict.get(
                    "metrics/mAP50",
                    0.0
                )
            ),

        "mAP50-95":
            results_dict.get(
                "metrics/mAP50-95(B)",
                results_dict.get(
                    "metrics/mAP50-95",
                    0.0
                )
            ),
    }

    output_dir = (
        PROJECT_DIR
        / f"{run_name}_val"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        output_dir
        / "summary_metrics.json"
    )

    with open(
        output_path,
        "w"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print(
        f"Validation metrics saved to:"
        f"\n{output_path}"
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

    all_results = []

    for model_name in MODELS:

        result = train_detector(
            model_name
        )

        all_results.append(
            result
        )

    print(
        "\nDetection training complete."
    )

    print(
        "\nFinal validation summary:"
    )

    for result in all_results:

        print(
            f"{result['model']} | "
            f"Precision: "
            f"{result['precision']} | "
            f"Recall: "
            f"{result['recall']} | "
            f"mAP50: "
            f"{result['mAP50']} | "
            f"mAP50-95: "
            f"{result['mAP50-95']}"
        )
