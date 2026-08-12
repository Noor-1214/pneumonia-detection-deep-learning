from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from ultralytics import YOLO

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
)


# --------------------
# Paths
# --------------------
ROOT = Path("/hdd/huda/rsna_workspace")

TEST_DIR = ROOT / "yolo_cls_dataset/test"

RESULTS_DIR = (
    ROOT
    / "yolo_cls_results"
    / "test_all_curves"
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# --------------------
# Trained models
# --------------------
MODELS = {
    "yolov8n-cls":
        ROOT
        / "yolo_cls_results"
        / "yolov8n-cls_rsna_cls"
        / "weights"
        / "best.pt",

    "yolov8s-cls":
        ROOT
        / "yolo_cls_results"
        / "yolov8s-cls_rsna_cls"
        / "weights"
        / "best.pt",

    "yolov8m-cls":
        ROOT
        / "yolo_cls_results"
        / "yolov8m-cls_rsna_cls"
        / "weights"
        / "best.pt",

    "yolov8l-cls":
        ROOT
        / "yolo_cls_results"
        / "yolov8l-cls_rsna_cls"
        / "weights"
        / "best.pt",
}


BATCH_SIZE = 16
IMAGE_SIZE = 1024
WORKERS = 8

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
}


# --------------------
# Dataset
# --------------------
class LabeledFolder(Dataset):

    def __init__(
        self,
        root,
        transform
    ):

        self.samples = []
        self.transform = transform

        self.class_to_idx = {
            "normal": 0,
            "pneumonia": 1
        }

        for class_name, label in (
            self.class_to_idx.items()
        ):

            class_dir = (
                Path(root)
                / class_name
            )

            if not class_dir.exists():

                print(
                    f"Warning: missing class "
                    f"folder: {class_dir}"
                )

                continue

            for path in class_dir.rglob("*"):

                if (
                    path.is_file()
                    and path.suffix.lower()
                    in IMAGE_EXTENSIONS
                ):

                    self.samples.append(
                        (
                            str(path),
                            label
                        )
                    )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):

        path, label = (
            self.samples[idx]
        )

        image = cv2.imread(
            path,
            cv2.IMREAD_GRAYSCALE
        )

        if image is None:
            raise RuntimeError(
                f"Failed to read image: "
                f"{path}"
            )

        image = cv2.cvtColor(
            image,
            cv2.COLOR_GRAY2RGB
        )

        image = self.transform(
            image
        )

        return image, path, label


# --------------------
# Image transform
# --------------------
def get_transform(image_size):

    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize(
            (
                image_size,
                image_size
            )
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.5] * 3,
            [0.5] * 3
        )
    ])


# --------------------
# ROC curve
# --------------------
def plot_roc(
    y_true,
    y_scores,
    output_path,
    title
):

    false_positive_rate, (
        true_positive_rate
    ), _ = roc_curve(
        y_true,
        y_scores
    )

    auc_value = roc_auc_score(
        y_true,
        y_scores
    )

    plt.figure()

    plt.plot(
        false_positive_rate,
        true_positive_rate,
        label=f"AUC={auc_value:.3f}"
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--"
    )

    plt.xlabel(
        "False Positive Rate"
    )

    plt.ylabel(
        "True Positive Rate"
    )

    plt.title(title)

    plt.legend(
        loc="lower right"
    )

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=180
    )

    plt.close()

    return auc_value


# --------------------
# Precision-recall curve
# --------------------
def plot_pr(
    y_true,
    y_scores,
    output_path,
    title
):

    precision, recall, _ = (
        precision_recall_curve(
            y_true,
            y_scores
        )
    )

    average_precision = (
        average_precision_score(
            y_true,
            y_scores
        )
    )

    plt.figure()

    plt.plot(
        recall,
        precision,
        label=(
            f"AP="
            f"{average_precision:.3f}"
        )
    )

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(title)

    plt.legend(
        loc="lower left"
    )

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=180
    )

    plt.close()

    return average_precision


# --------------------
# Main evaluation
# --------------------
def main():

    transform = get_transform(
        IMAGE_SIZE
    )

    dataset = LabeledFolder(
        TEST_DIR,
        transform
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=WORKERS
    )

    print(
        f"Loaded test dataset: "
        f"{len(dataset)} images"
    )

    summary = []

    for (
        model_name,
        weights_path
    ) in MODELS.items():

        print(
            f"\nEvaluating "
            f"{model_name}"
        )

        model = YOLO(
            str(weights_path)
        ).to(DEVICE)

        y_true = []
        y_pred = []
        y_scores = []
        records = []

        with torch.no_grad():

            for (
                images,
                paths,
                labels
            ) in loader:

                images = images.to(
                    DEVICE
                )

                results = model(
                    images
                )

                for (
                    result,
                    image_path,
                    true_label
                ) in zip(
                    results,
                    paths,
                    labels
                ):

                    probabilities = (
                        result
                        .probs
                        .data
                        .cpu()
                        .numpy()
                    )

                    pneumonia_score = (
                        float(
                            probabilities[1]
                        )
                    )

                    predicted_class = (
                        int(
                            np.argmax(
                                probabilities
                            )
                        )
                    )

                    true_label = int(
                        true_label
                    )

                    y_true.append(
                        true_label
                    )

                    y_pred.append(
                        predicted_class
                    )

                    y_scores.append(
                        pneumonia_score
                    )

                    records.append({
                        "image":
                            str(
                                image_path
                            ),

                        "prob_normal":
                            float(
                                probabilities[0]
                            ),

                        "prob_pneumonia":
                            pneumonia_score,

                        "pred_label":
                            predicted_class,

                        "pred_name":
                            (
                                "pneumonia"
                                if predicted_class
                                == 1
                                else "normal"
                            ),

                        "true_label":
                            true_label,

                        "true_name":
                            (
                                "pneumonia"
                                if true_label
                                == 1
                                else "normal"
                            )
                    })

        # --------------------
        # Metrics
        # --------------------
        accuracy = accuracy_score(
            y_true,
            y_pred
        )

        precision = precision_score(
            y_true,
            y_pred,
            zero_division=0
        )

        recall = recall_score(
            y_true,
            y_pred,
            zero_division=0
        )

        f1 = f1_score(
            y_true,
            y_pred,
            zero_division=0
        )

        report = (
            classification_report(
                y_true,
                y_pred,
                target_names=[
                    "Normal",
                    "Pneumonia"
                ],
                zero_division=0
            )
        )

        confusion = confusion_matrix(
            y_true,
            y_pred
        )

        # --------------------
        # ROC and PR curves
        # --------------------
        roc_path = (
            RESULTS_DIR
            / f"{model_name}_roc.png"
        )

        pr_path = (
            RESULTS_DIR
            / f"{model_name}_pr.png"
        )

        roc_auc = plot_roc(
            y_true,
            y_scores,
            roc_path,
            f"ROC - {model_name}"
        )

        pr_auc = plot_pr(
            y_true,
            y_scores,
            pr_path,
            f"PR Curve - {model_name}"
        )

        # --------------------
        # Save predictions
        # --------------------
        predictions_path = (
            RESULTS_DIR
            / (
                f"{model_name}"
                "_predictions.csv"
            )
        )

        pd.DataFrame(
            records
        ).to_csv(
            predictions_path,
            index=False
        )

        # --------------------
        # Save report
        # --------------------
        report_path = (
            RESULTS_DIR
            / f"{model_name}_report.txt"
        )

        with open(
            report_path,
            "w"
        ) as file:

            file.write(
                f"Model: "
                f"{model_name}\n"
            )

            file.write(
                f"Weights: "
                f"{weights_path}\n"
            )

            file.write(
                f"Samples: "
                f"{len(dataset)}\n\n"
            )

            file.write(report)

            file.write(
                "\nConfusion Matrix "
                "(rows=true, cols=pred):\n"
            )

            file.write(
                str(confusion)
            )

            file.write(
                f"\n\nROC AUC: "
                f"{roc_auc:.4f}\n"
            )

            file.write(
                f"PR AUC "
                f"(Average Precision): "
                f"{pr_auc:.4f}\n"
            )

        print(report)

        print(
            "Confusion Matrix:\n",
            confusion
        )

        print(
            f"ROC AUC="
            f"{roc_auc:.4f} | "
            f"PR AUC="
            f"{pr_auc:.4f}"
        )

        summary.append({
            "model":
                model_name,

            "weights":
                str(
                    weights_path
                ),

            "samples":
                len(dataset),

            "accuracy":
                round(
                    accuracy,
                    4
                ),

            "precision":
                round(
                    precision,
                    4
                ),

            "recall":
                round(
                    recall,
                    4
                ),

            "f1":
                round(
                    f1,
                    4
                ),

            "roc_auc":
                round(
                    roc_auc,
                    4
                ),

            "pr_auc":
                round(
                    pr_auc,
                    4
                ),

            "predictions_csv":
                str(
                    predictions_path
                ),

            "report":
                str(
                    report_path
                ),

            "roc_curve":
                str(
                    roc_path
                ),

            "pr_curve":
                str(
                    pr_path
                ),
        })

    # --------------------
    # Combined summary
    # --------------------
    summary_df = pd.DataFrame(
        summary
    )

    summary_path = (
        RESULTS_DIR
        / "summary_all_models.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False
    )

    print(
        f"\nCombined summary "
        f"saved to "
        f"{summary_path}"
    )

    print(
        summary_df
    )


if __name__ == "__main__":
    main()
