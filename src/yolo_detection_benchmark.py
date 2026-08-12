from pathlib import Path

from ultralytics import YOLO


# --------------------
# Paths
# --------------------
ROOT = Path(
    "/home/huda/rsna_workspace2"
)

DATA_YAML = (
    ROOT
    / "yolo_dataset"
    / "data.yaml"
)

PROJECT_DIR = (
    ROOT
    / "yolo_multi_results"
)


# --------------------
# Training settings
# --------------------
EPOCHS = 50
BATCH_SIZE = 16
IMAGE_SIZE = 1024
WORKERS = 8
SEED = 0


# --------------------
# Extended benchmark
# --------------------
MODELS = [
    "yolov9m.pt",
    "yolov10m.pt",
]


# --------------------
# Train one model
# --------------------
def train_model(model_name):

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
        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        workers=WORKERS,
        project=str(PROJECT_DIR),
        name=run_name,
        exist_ok=True,
        seed=SEED,

        # Conservative augmentation
        # matching YOLOv8 experiments
        degrees=10.0,
        translate=0.05,
        scale=0.05,
        shear=0.0,

        fliplr=0.5,
        flipud=0.0,

        mosaic=0.0,
        mixup=0.0,
        copy_paste=0.0,

        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.0,
    )

    print(
        f"{model_name} training complete."
    )


# --------------------
# Main
# --------------------
if __name__ == "__main__":

    PROJECT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    for model_name in MODELS:

        train_model(
            model_name
        )

    print(
        "\nExtended detection "
        "benchmark complete."
    )
