import os
import pandas as pd
import cv2

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

from sklearn.metrics import (
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)


# --------------------
# Paths
# --------------------
IMAGE_DIR = "/hdd/huda/rsna_workspace/merged_images"
TEST_CSV = "/hdd/huda/rsna_workspace/split_data/test_classification.csv"
TEST_REPORT_DIR = "/hdd/huda/rsna_workspace/test_reports"

os.makedirs(TEST_REPORT_DIR, exist_ok=True)


MODEL_PATHS = {
    "resnet18": "/hdd/huda/rsna_workspace/best_resnet18_f1_noearlystop.pth",
    "resnet34": "/hdd/huda/rsna_workspace/best_resnet34_f1_noearlystop.pth",
    "efficientnet_b0": "/hdd/huda/rsna_workspace/best_efficientnet_b0_f1_noearlystop.pth",
    "densenet121": "/hdd/huda/rsna_workspace/best_densenet121_f1_noearlystop.pth",
}


# --------------------
# Dataset
# --------------------
class PneumoniaDataset(Dataset):

    def __init__(self, csv_path, image_dir, transform=None):

        self.df = pd.read_csv(csv_path)
        self.image_dir = image_dir
        self.transform = transform

        self.df["exists"] = self.df["patientId"].apply(
            lambda x: os.path.exists(
                os.path.join(image_dir, f"{x}.jpg")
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
# Test transforms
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

        model = models.resnet18(weights=None)
        model.fc = nn.Linear(
            model.fc.in_features,
            2
        )

    elif model_name == "resnet34":

        model = models.resnet34(weights=None)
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
            f"Unknown model: {model_name}"
        )

    return model


# --------------------
# Test one model
# --------------------
def test_model(
    model_name,
    weights_path,
    test_loader,
    device
):

    print(f"\nTesting {model_name}")

    model = build_model(model_name)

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

        for images, labels in test_loader:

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

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    precision = precision_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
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
        f"Accuracy: {accuracy:.4f}\n"
        f"Precision: {precision:.4f}\n"
        f"Recall: {recall:.4f}\n"
        f"Macro F1: {macro_f1:.4f}"
    )

    report_path = os.path.join(
        TEST_REPORT_DIR,
        f"{model_name}_test_report.txt"
    )

    with open(report_path, "w") as file:

        file.write(
            f"Model: {model_name}\n"
        )

        file.write(
            f"Test Samples: "
            f"{len(test_loader.dataset)}\n"
        )

        file.write(
            f"Accuracy: {accuracy:.4f}\n"
        )

        file.write(
            f"Precision: {precision:.4f}\n"
        )

        file.write(
            f"Recall: {recall:.4f}\n"
        )

        file.write(
            f"Macro F1: {macro_f1:.4f}\n\n"
        )

        file.write(report)

    return {
        "model": model_name,
        "test_samples": len(
            test_loader.dataset
        ),
        "accuracy": round(
            accuracy,
            4
        ),
        "precision": round(
            precision,
            4
        ),
        "recall": round(
            recall,
            4
        ),
        "macro_f1": round(
            macro_f1,
            4
        )
    }


# --------------------
# Main
# --------------------
if __name__ == "__main__":

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(f"Using device: {device}")

    test_dataset = PneumoniaDataset(
        TEST_CSV,
        IMAGE_DIR,
        transform
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=16,
        shuffle=False,
        num_workers=4
    )

    results = []

    for model_name, weights_path in MODEL_PATHS.items():

        result = test_model(
            model_name,
            weights_path,
            test_loader,
            device
        )

        results.append(result)

    summary_df = pd.DataFrame(
        results
    )

    summary_path = os.path.join(
        TEST_REPORT_DIR,
        "cnn_test_summary.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False
    )

    print(
        f"\nTesting complete."
        f"\nSummary saved to:"
        f"\n{summary_path}"
    )
