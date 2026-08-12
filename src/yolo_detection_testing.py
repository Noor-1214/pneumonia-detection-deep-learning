import csv
from pathlib import Path

from ultralytics import YOLO


# --------------------
# Paths
# --------------------
DATA_YAML = Path(
    "/home/huda/rsna_workspace2/yolo_dataset/data.yaml"
)

PROJECT_DIR = Path(
    "/home/huda/rsna_workspace2/yolo_results"
)

REPORT_DIR = Path(
    "/home/huda/rsna_workspace2/test_reports"
)

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

SUMMARY_CSV = (
    PROJECT_DIR
    / "test_summary_with_iou.csv"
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
# IoU helpers
# --------------------
def xywhn_to_xyxy_norm(
    cx,
    cy,
    width,
    height
):

    return (
        cx - width / 2,
        cy - height / 2,
        cx + width / 2,
        cy + height / 2
    )


def iou_xyxy_norm(
    box_a,
    box_b
):

    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    intersection_x1 = max(
        ax1,
        bx1
    )

    intersection_y1 = max(
        ay1,
        by1
    )

    intersection_x2 = min(
        ax2,
        bx2
    )

    intersection_y2 = min(
        ay2,
        by2
    )

    intersection_width = max(
        0.0,
        intersection_x2
        - intersection_x1
    )

    intersection_height = max(
        0.0,
        intersection_y2
        - intersection_y1
    )

    intersection = (
        intersection_width
        * intersection_height
    )

    area_a = (
        max(
            0.0,
            ax2 - ax1
        )
        *
        max(
            0.0,
            ay2 - ay1
        )
    )

    area_b = (
        max(
            0.0,
            bx2 - bx1
        )
        *
        max(
            0.0,
            by2 - by1
        )
    )

    union = (
        area_a
        + area_b
        - intersection
    )

    if union > 0:
        return (
            intersection
            / union
        )

    return 0.0


# --------------------
# Mean IoU calculation
# --------------------
def mean_iou_from_txt(
    prediction_dir,
    ground_truth_dir
):

    iou_scores = []

    if not prediction_dir.exists():
        return 0.0

    for prediction_file in (
        prediction_dir.glob("*.txt")
    ):

        stem = prediction_file.stem

        base_stem = (
            stem.split("_dup")[0]
        )

        ground_truth_file = (
            ground_truth_dir
            / f"{base_stem}.txt"
        )

        if not ground_truth_file.exists():

            matches = list(
                ground_truth_dir.glob(
                    f"{base_stem}*.txt"
                )
            )

            ground_truth_file = (
                matches[0]
                if matches
                else None
            )

        # --------------------
        # Predicted boxes
        # --------------------
        predicted_boxes = []

        with prediction_file.open(
            "r"
        ) as file:

            for line in file:

                parts = (
                    line
                    .strip()
                    .split()
                )

                if not parts:
                    continue

                if len(parts) >= 6:

                    cx, cy, width, height = (
                        map(
                            float,
                            parts[-4:]
                        )
                    )

                elif len(parts) == 5:

                    cx, cy, width, height = (
                        map(
                            float,
                            parts[1:5]
                        )
                    )

                else:
                    continue

                predicted_boxes.append(
                    xywhn_to_xyxy_norm(
                        cx,
                        cy,
                        width,
                        height
                    )
                )

        # --------------------
        # Ground-truth boxes
        # --------------------
        ground_truth_boxes = []

        if (
            ground_truth_file
            and ground_truth_file.exists()
        ):

            with ground_truth_file.open(
                "r"
            ) as file:

                for line in file:

                    parts = (
                        line
                        .strip()
                        .split()
                    )

                    if len(parts) >= 5:

                        (
                            cx,
                            cy,
                            width,
                            height
                        ) = map(
                            float,
                            parts[1:5]
                        )

                        ground_truth_boxes.append(
                            xywhn_to_xyxy_norm(
                                cx,
                                cy,
                                width,
                                height
                            )
                        )

        # True negative:
        # no GT and no prediction
        if (
            not ground_truth_boxes
            and not predicted_boxes
        ):
            continue

        # One side empty:
        # localisation failure
        if (
            not ground_truth_boxes
            or not predicted_boxes
        ):

            iou_scores.append(
                0.0
            )

            continue

        # Best GT match for
        # every predicted box
        for predicted_box in predicted_boxes:

            best_iou = max(
                iou_xyxy_norm(
                    predicted_box,
                    ground_truth_box
                )
                for ground_truth_box
                in ground_truth_boxes
            )

            iou_scores.append(
                best_iou
            )

    if not iou_scores:
        return 0.0

    return (
        sum(iou_scores)
        / len(iou_scores)
    )


# --------------------
# Test one detector
# --------------------
def test_model(
    model_name
):

    run_name = model_name.replace(
        ".pt",
        "_pneumonia"
    )

    weights = (
        PROJECT_DIR
        / run_name
        / "weights"
        / "best.pt"
    )

    if not weights.exists():

        print(
            f"Missing weights for "
            f"{model_name}"
        )

        return {
            "model": model_name,
            "precision": None,
            "recall": None,
            "mAP50": None,
            "mAP50-95": None,
            "meanIoU": None
        }

    test_run_name = (
        model_name.replace(
            ".pt",
            "_pneumonia_test"
        )
    )

    print(
        f"\nTesting {model_name}"
    )

    model = YOLO(
        str(weights)
    )

    results = model.val(
        data=str(DATA_YAML),
        split="test",
        imgsz=1024,
        batch=16,
        workers=8,
        project=str(PROJECT_DIR),
        name=test_run_name,
        save_json=True,
        save_txt=True,
        plots=False,
        exist_ok=True
    )

    results_dict = (
        getattr(
            results,
            "results_dict",
            {}
        )
        or {}
    )

    precision = (
        results_dict.get(
            "metrics/precision"
        )
        or results_dict.get(
            "metrics/precision(B)"
        )
    )

    recall = (
        results_dict.get(
            "metrics/recall"
        )
        or results_dict.get(
            "metrics/recall(B)"
        )
    )

    map50 = (
        results_dict.get(
            "metrics/mAP50"
        )
        or results_dict.get(
            "metrics/mAP50(B)"
        )
    )

    map50_95 = (
        results_dict.get(
            "metrics/mAP50-95"
        )
        or results_dict.get(
            "metrics/mAP50-95(B)"
        )
    )

    prediction_labels = (
        PROJECT_DIR
        / test_run_name
        / "labels"
    )

    ground_truth_labels = (
        DATA_YAML.parent
        / "labels"
        / "test"
    )

    mean_iou = mean_iou_from_txt(
        prediction_labels,
        ground_truth_labels
    )

    # --------------------
    # Save report
    # --------------------
    report_path = (
        REPORT_DIR
        / (
            model_name
            .replace(".pt", "")
            + "_test_report.txt"
        )
    )

    with report_path.open(
        "w"
    ) as file:

        file.write(
            f"Model: {model_name}\n"
        )

        file.write(
            f"Weights: {weights}\n"
        )

        file.write(
            f"Precision: {precision}\n"
        )

        file.write(
            f"Recall: {recall}\n"
        )

        file.write(
            f"mAP@0.5: {map50}\n"
        )

        file.write(
            f"mAP@0.5:0.95: "
            f"{map50_95}\n"
        )

        file.write(
            f"Mean IoU: "
            f"{mean_iou:.4f}\n"
        )

    return {
        "model": model_name,
        "precision": precision,
        "recall": recall,
        "mAP50": map50,
        "mAP50-95": map50_95,
        "meanIoU": mean_iou
    }


# --------------------
# Main
# --------------------
if __name__ == "__main__":

    PROJECT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    results = []

    for model_name in MODELS:

        result = test_model(
            model_name
        )

        results.append(
            result
        )

    # --------------------
    # Save combined summary
    # --------------------
    with SUMMARY_CSV.open(
        "w",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "model",
                "precision",
                "recall",
                "mAP50",
                "mAP50-95",
                "meanIoU"
            ]
        )

        writer.writeheader()

        for result in results:
            writer.writerow(
                result
            )

    print(
        f"\nTest summary saved to:"
        f"\n{SUMMARY_CSV}"
    )

    print(
        "\nDetection testing complete."
    )
