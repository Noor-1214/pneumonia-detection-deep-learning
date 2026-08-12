import os
import random
import argparse
import pandas as pd
import cv2

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau

from sklearn.metrics import classification_report, f1_score
from tqdm import tqdm


# --------------------
# Reproducibility
# --------------------
torch.manual_seed(42)
random.seed(42)


# --------------------
# Paths
# --------------------
IMAGE_DIR = "/hdd/huda/rsna_workspace/merged_images"
TRAIN_CSV = "/hdd/huda/rsna_workspace/split_data/train_classification.csv"
VAL_CSV = "/hdd/huda/rsna_workspace/split_data/val_classification.csv"

MODEL_SAVE_PATHS = {
    "resnet18": "/hdd/huda/rsna_workspace/best_resnet18_f1_noearlystop.pth",
    "resnet34": "/hdd/huda/rsna_workspace/best_resnet34_f1_noearlystop.pth",
    "efficientnet_b0": "/hdd/huda/rsna_workspace/best_efficientnet_b0_f1_noearlystop.pth",
    "densenet121": "/hdd/huda/rsna_workspace/best_densenet121_f1_noearlystop.pth",
}


# --------------------
# Device
# --------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


# --------------------
# Remove missing images
# --------------------
def filter_missing_images(csv_path, image_dir):
    df = pd.read_csv(csv_path)

    df["exists"] = df["patientId"].apply(
        lambda x: os.path.exists(
            os.path.join(image_dir, f"{x}.jpg")
        )
    )

    df_filtered = df[df["exists"]].drop(columns=["exists"])

    return df_filtered


# --------------------
# Dataset
# --------------------
class PneumoniaDataset(Dataset):

    def __init__(self, dataframe, image_dir, transform=None):
        self.df = dataframe.reset_index(drop=True)
        self.image_dir = image_dir
        self.transform = transform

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
# Image transforms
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
            weights=models.ResNet18_Weights.DEFAULT
        )

        model.fc = nn.Linear(
            model.fc.in_features,
            2
        )

    elif model_name == "resnet34":

        model = models.resnet34(
            weights=models.ResNet34_Weights.DEFAULT
        )

        model.fc = nn.Linear(
            model.fc.in_features,
            2
        )

    elif model_name == "efficientnet_b0":

        model = models.efficientnet_b0(
            weights=models.EfficientNet_B0_Weights.DEFAULT
        )

        model.classifier[1] = nn.Linear(
            model.classifier[1].in_features,
            2
        )

    elif model_name == "densenet121":

        model = models.densenet121(
            weights=models.DenseNet121_Weights.DEFAULT
        )

        model.classifier = nn.Linear(
            model.classifier.in_features,
            2
        )

    else:
        raise ValueError(
            f"Unsupported model: {model_name}"
        )

    return model.to(device)


# --------------------
# Training
# --------------------
def train_model(model_name):

    print(f"\nTraining {model_name}")

    train_df = filter_missing_images(
        TRAIN_CSV,
        IMAGE_DIR
    )

    val_df = filter_missing_images(
        VAL_CSV,
        IMAGE_DIR
    )

    print(
        f"Training images: {len(train_df)}"
    )

    print(
        f"Validation images: {len(val_df)}"
    )

    train_dataset = PneumoniaDataset(
        train_df,
        IMAGE_DIR,
        transform
    )

    val_dataset = PneumoniaDataset(
        val_df,
        IMAGE_DIR,
        transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=16,
        shuffle=True,
        num_workers=8,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=16,
        shuffle=False,
        num_workers=8,
        pin_memory=True
    )

    model = build_model(
        model_name
    )

    # Weighted loss
    class_counts = (
        train_df["Target"]
        .value_counts()
        .sort_index()
        .tolist()
    )

    total_samples = sum(
        class_counts
    )

    weights = torch.tensor(
        [
            total_samples / count
            for count in class_counts
        ],
        dtype=torch.float
    ).to(device)

    criterion = nn.CrossEntropyLoss(
        weight=weights
    )

    optimizer = Adam(
        model.parameters(),
        lr=1e-4
    )

    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2
    )

    epochs = 30
    best_f1 = 0

    model_save_path = MODEL_SAVE_PATHS[
        model_name
    ]

    for epoch in range(epochs):

        # --------------------
        # Training phase
        # --------------------
        model.train()

        correct = 0
        total = 0

        loop = tqdm(
            train_loader,
            desc=f"{model_name} "
                 f"Epoch {epoch + 1}/{epochs}"
        )

        for images, labels in loop:

            images = images.to(
                device,
                non_blocking=True
            )

            labels = labels.to(
                device,
                non_blocking=True
            )

            optimizer.zero_grad()

            outputs = model(
                images
            )

            loss = criterion(
                outputs,
                labels
            )

            loss.backward()

            optimizer.step()

            predictions = outputs.argmax(1)

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

            loop.set_postfix(
                loss=loss.item(),
                accuracy=100.0
                * correct / total
            )

        # --------------------
        # Validation phase
        # --------------------
        model.eval()

        all_predictions = []
        all_labels = []

        with torch.no_grad():

            for images, labels in val_loader:

                images = images.to(
                    device,
                    non_blocking=True
                )

                labels = labels.to(
                    device,
                    non_blocking=True
                )

                outputs = model(
                    images
                )

                predictions = outputs.argmax(1)

                all_predictions.extend(
                    predictions
                    .cpu()
                    .numpy()
                )

                all_labels.extend(
                    labels
                    .cpu()
                    .numpy()
                )

        val_f1 = f1_score(
            all_labels,
            all_predictions,
            average="macro"
        )

        val_accuracy = (
            torch.tensor(all_predictions)
            == torch.tensor(all_labels)
        ).sum().item() / len(all_labels)

        print(
            f"\nEpoch {epoch + 1}"
            f" | Validation Accuracy: "
            f"{val_accuracy * 100:.2f}%"
            f" | Macro F1: "
            f"{val_f1:.4f}"
        )

        print(
            classification_report(
                all_labels,
                all_predictions,
                target_names=[
                    "No Pneumonia",
                    "Pneumonia"
                ],
                zero_division=0
            )
        )

        scheduler.step(
            val_f1
        )

        # Save best checkpoint
        if val_f1 > best_f1:

            best_f1 = val_f1

            torch.save(
                model.state_dict(),
                model_save_path
            )

            print(
                f"Best {model_name} model "
                f"saved with Macro F1 "
                f"{best_f1:.4f}"
            )

    print(
        f"\n{model_name} training completed."
    )


# --------------------
# Command line
# --------------------
if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=[
            "resnet18",
            "resnet34",
            "efficientnet_b0",
            "densenet121"
        ],
        required=True,
        help="CNN architecture to train"
    )

    args = parser.parse_args()

    train_model(
        args.model
    )
