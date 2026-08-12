import os
import pandas as pd
import cv2

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

from sklearn.metrics import classification_report, f1_score


# --------------------
# Paths
# --------------------
IMAGE_DIR = "/hdd/huda/rsna_workspace/merged_images"
VAL_CSV = "/hdd/huda/rsna_workspace/split_data/val_classification.csv"
EVAL_DIR = "/hdd/huda/rsna_workspace/eval_reports"

os.makedirs(EVAL_DIR, exist_ok=True)


MODEL_CONFIGS = {
    "resnet18": "/hdd/huda/rsna_workspace/best_resnet18_f1_noearlystop.pth",
    "resnet34": "/hdd/huda/rsna_workspace/best_resnet34_f1_noearlystop.pth",
    "efficientnet_b0": "/hdd/huda/rsna_workspace/best_efficientnet_b0_f1_noearlystop.pth",
    "densenet121": "/hdd/huda/rsna_workspace/best_densenet121_f1_noearlystop.pth",
}


# --------------------
# Device
# --------------------
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"Using device: {device}")


# --------------------
# Dataset
# --------------------
class PneumoniaDataset(Dataset):

    def __init__(self, csv_path, image_dir, transform=None):

        self.df = pd.read_csv(csv_path)
        self.image_dir = image_dir
        self.transform = transform

        # Remove records where the image is missing
        self.df["exists"] = self.df["patientId"].apply(
            lambda x: os.path.exists(
                os.path.join(
                    image_dir,
                    f"{x}.jpg"
                )
            )
        )

        self.df = (
            self.df[self.df["exists"]]
            .drop(columns=["exists"])
            .reset_index(drop=True)
        )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):

        row = self.df.iloc[idx]

        img_id = row["patientId"]

        label = torch.tensor(
            row["Target"],
            dtype=torch.long
        )

        img_path = os.path.join(
            self.image_dir,
            f"{img_id}.jpg"
        )

        image = cv2.imread(
            img_path,
            cv2.IMREAD_GRAYSCALE
        )

        image = cv2.cvtColor(
            image,
            cv2.COLOR_GRAY2RGB
        )

        if self.transform:
            image = self.transform(image)

        return image, label


# --------------------
# Transforms
# --------------------
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.5] * 3,
        [0.5] * 3
    )
])


# --------------------
# Model factory
# --------------------
def build_model(model_name):

    if model_name == "resnet18":

        model = models.resnet18(
            weights=None
        )

        model.fc = nn.Linear(
            model.fc.in_features,
            2
        )

    elif model_name == "resnet34":

        model = models.resnet34(
            weights=None
        )

        model.fc = nn.Linear(
            model.fc.in_features,
            2
        )

    elif model_name == "efficientnet_b0":

        model = models.efficientnet_b0(
            weights=None
        )

        model.classifier[1] = nn.Linear(
            model.classifier[1].in_features,
            2
        )

    elif model_name == "densenet121":

        model = models.densenet121(
            weights=None
        )

        model.classifier = nn.Linear(
            model.classifier.in_features,
            2
        )

    else:
        raise ValueError(
            f"Unsupported model: {model_name}"
        )

    return model


# --------------------
# Evaluation
# --------------------
def evaluate_model(
    model_name,
    weights_path,
    val_loader
):

    print(
        f"\nEvaluating {model_name}"
    )

    model = build_model(
        model_name
    )

    model.load_state_dict(
        torch.load(
            weights_path,
            map_location=device
        )
    )

    model = model.to(device)

    model.eval()

    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)

            labels = labels.to(device)

            outputs = model(images)

            predictions = outputs.argmax(1)

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_labels.extend(
                labels.cpu().numpy()
            )

    accuracy = (
        torch.tensor(all_predictions)
        == torch.tensor(all_labels)
    ).sum().item() / len(all_labels)

    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro"
    )

    report = classification_report(
        all_labels,
        all_predictions,
        target_names=[
            "No Pneumonia",
            "Pneumonia"
        ],
        zero_division=0
    )

    print(
        f"Accuracy: {accuracy:.4f}"
    )

    print(
        f"Macro F1: {macro_f1:.4f}"
    )

    print(report)

    # Save individual report
    report_path = os.path.join(
        EVAL_DIR,
        f"{model_name}_evaluation.txt"
    )

    with open(
        report_path,
        "w"
    ) as file:

        file.write(
            f"Model: {model_name}\n"
        )

        file.write(
            f"Weights: {weights_path}\n"
        )

        file.write(
            f"Validation Samples: "
            f"{len(val_loader.dataset)}\n"
        )

        file.write(
            f"Accuracy: "
            f"{accuracy * 100:.2f}%\n"
        )

        file.write(
            f"Macro F1: "
            f"{macro_f1:.4f}\n\n"
        )

        file.write(report)

    return {
        "model": model_name,
        "validation_samples": len(
            val_loader.dataset
        ),
        "accuracy": round(
            accuracy,
            4
        ),
        "macro_f1": round(
            macro_f1,
            4
        ),
        "report_path": report_path
    }


# --------------------
# Main
# --------------------
if __name__ == "__main__":

    val_dataset = PneumoniaDataset(
        VAL_CSV,
        IMAGE_DIR,
        transform
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=16,
        shuffle=False,
        num_workers=4
    )

    summary_rows = []

    for model_name, weights_path in MODEL_CONFIGS.items():

        result = evaluate_model(
            model_name,
            weights_path,
            val_loader
        )

        summary_rows.append(
            result
        )

    summary_df = pd.DataFrame(
        summary_rows
    )

    summary_path = os.path.join(
        EVAL_DIR,
        "cnn_validation_summary.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False
    )

    print(
        f"\nEvaluation complete."
        f"\nSummary saved to:"
        f"\n{summary_path}"
    )
