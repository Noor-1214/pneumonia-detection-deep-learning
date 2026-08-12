import os
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pydicom

from PIL import Image
from sklearn.model_selection import train_test_split
from tqdm import tqdm


# --------------------
# Paths
# --------------------
ROOT = Path(
    "/content/drive/MyDrive/"
    "rsna-pneumonia-detection-challenge/"
    "rsna-pneumonia-detection-challenge"
)

DICOM_DIR = ROOT / "stage_2_train_images"

LABELS_CSV = ROOT / "stage_2_train_labels.csv"

CONVERTED_DIR = ROOT / "converted_images"

OVERSAMPLED_DIR = ROOT / "oversampled_images"

OVERSAMPLED_CSV = ROOT / "oversampled_labels.csv"

PROCESSED_DIR = ROOT / "processed_images"

SPLIT_DIR = ROOT / "split_data"


# --------------------
# DICOM to JPG
# --------------------
def convert_dicoms_to_jpg():

    CONVERTED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    dicom_files = list(
        DICOM_DIR.glob("*.dcm")
    )

    print(
        f"Found {len(dicom_files)} "
        f"DICOM files."
    )

    for dicom_path in tqdm(
        dicom_files,
        desc="Converting DICOM to JPG"
    ):

        try:

            dicom = pydicom.dcmread(
                dicom_path
            )

            pixel_array = (
                dicom.pixel_array
                .astype(np.float32)
            )

            # Min-max normalisation
            # to 8-bit grayscale
            min_value = pixel_array.min()
            max_value = pixel_array.max()

            if max_value > min_value:

                pixel_array = (
                    pixel_array
                    - min_value
                ) / (
                    max_value
                    - min_value
                )

            pixel_array = (
                pixel_array * 255
            ).astype(np.uint8)

            output_path = (
                CONVERTED_DIR
                / f"{dicom_path.stem}.jpg"
            )

            cv2.imwrite(
                str(output_path),
                pixel_array
            )

        except Exception as error:

            print(
                f"Error processing "
                f"{dicom_path.name}: "
                f"{error}"
            )


# --------------------
# Oversampling
# --------------------
def oversample_positive_class():

    OVERSAMPLED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df = pd.read_csv(
        LABELS_CSV
    )

    positive_df = (
        df[df["Target"] == 1]
        .copy()
    )

    negative_df = (
        df[df["Target"] == 0]
        .copy()
    )

    positive_ids = (
        positive_df["patientId"]
        .unique()
    )

    negative_ids = (
        negative_df["patientId"]
        .unique()
    )

    positive_count = len(
        positive_ids
    )

    negative_count = len(
        negative_ids
    )

    # Positive class targeted
    # at approximately 45%
    desired_positive_count = int(
        (negative_count / 55) * 45
    )

    copies_needed = max(
        0,
        desired_positive_count
        - positive_count
    )

    print(
        f"Current positives: "
        f"{positive_count}"
    )

    print(
        f"Current negatives: "
        f"{negative_count}"
    )

    print(
        f"Positive duplicates needed: "
        f"{copies_needed}"
    )

    new_rows = []

    # Duplicate positive images
    for index in tqdm(
        range(copies_needed),
        desc="Oversampling pneumonia class"
    ):

        patient_id = (
            positive_ids[
                index
                % len(positive_ids)
            ]
        )

        source_image = (
            CONVERTED_DIR
            / f"{patient_id}.jpg"
        )

        new_patient_id = (
            f"{patient_id}_dup{index}"
        )

        destination_image = (
            OVERSAMPLED_DIR
            / f"{new_patient_id}.jpg"
        )

        if source_image.exists():

            shutil.copy(
                source_image,
                destination_image
            )

            # Preserve all bounding boxes
            # for duplicated pneumonia image
            bounding_box_rows = (
                positive_df[
                    positive_df[
                        "patientId"
                    ] == patient_id
                ]
                .copy()
            )

            bounding_box_rows[
                "patientId"
            ] = new_patient_id

            new_rows.append(
                bounding_box_rows
            )

    # Copy all original images
    for patient_id in tqdm(
        df["patientId"].unique(),
        desc="Copying original images"
    ):

        source_image = (
            CONVERTED_DIR
            / f"{patient_id}.jpg"
        )

        destination_image = (
            OVERSAMPLED_DIR
            / f"{patient_id}.jpg"
        )

        if source_image.exists():

            shutil.copy(
                source_image,
                destination_image
            )

    if new_rows:

        augmented_df = pd.concat(
            [df, *new_rows],
            ignore_index=True
        )

    else:

        augmented_df = df.copy()

    augmented_df.to_csv(
        OVERSAMPLED_CSV,
        index=False
    )

    print(
        "Oversampling complete."
    )


# --------------------
# Resize and normalise
# --------------------
def resize_and_normalise():

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    target_size = (
        1024,
        1024
    )

    image_files = list(
        OVERSAMPLED_DIR.glob("*.jpg")
    )

    for image_path in tqdm(
        image_files,
        desc="Resizing and normalising"
    ):

        try:

            image = Image.open(
                image_path
            ).convert("L")

            image = image.resize(
                target_size
            )

            image_array = (
                np.array(image)
                .astype(np.float32)
            )

            # Scale to 0-1,
            # then save as 8-bit
            image_array = (
                image_array / 255.0
            )

            image_array = (
                image_array * 255
            ).astype(np.uint8)

            output_path = (
                PROCESSED_DIR
                / image_path.name
            )

            cv2.imwrite(
                str(output_path),
                image_array
            )

        except Exception as error:

            print(
                f"Error processing "
                f"{image_path.name}: "
                f"{error}"
            )


# --------------------
# Patient-level split
# --------------------
def create_data_splits():

    SPLIT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df = pd.read_csv(
        OVERSAMPLED_CSV
    )

    unique_ids = (
        df["patientId"]
        .unique()
    )

    # 70% train
    # 30% temporary
    train_ids, temporary_ids = (
        train_test_split(
            unique_ids,
            test_size=0.30,
            random_state=42
        )
    )

    # Split temporary set equally:
    # 15% validation / 15% test
    validation_ids, test_ids = (
        train_test_split(
            temporary_ids,
            test_size=0.50,
            random_state=42
        )
    )

    id_to_split = {}

    for patient_id in train_ids:
        id_to_split[
            patient_id
        ] = "train"

    for patient_id in validation_ids:
        id_to_split[
            patient_id
        ] = "val"

    for patient_id in test_ids:
        id_to_split[
            patient_id
        ] = "test"

    df["split"] = (
        df["patientId"]
        .map(id_to_split)
    )

    # Object detection:
    # preserve all bounding-box rows
    df[
        df["split"] == "train"
    ].to_csv(
        SPLIT_DIR
        / "train_detection.csv",
        index=False
    )

    df[
        df["split"] == "val"
    ].to_csv(
        SPLIT_DIR
        / "val_detection.csv",
        index=False
    )

    df[
        df["split"] == "test"
    ].to_csv(
        SPLIT_DIR
        / "test_detection.csv",
        index=False
    )

    # Classification:
    # one row per image
    classification_df = (
        df
        .drop_duplicates(
            subset=["patientId"]
        )[
            [
                "patientId",
                "Target",
                "split"
            ]
        ]
    )

    classification_df[
        classification_df[
            "split"
        ] == "train"
    ].to_csv(
        SPLIT_DIR
        / "train_classification.csv",
        index=False
    )

    classification_df[
        classification_df[
            "split"
        ] == "val"
    ].to_csv(
        SPLIT_DIR
        / "val_classification.csv",
        index=False
    )

    classification_df[
        classification_df[
            "split"
        ] == "test"
    ].to_csv(
        SPLIT_DIR
        / "test_classification.csv",
        index=False
    )

    print(
        "Train/validation/test "
        "splitting complete."
    )


# --------------------
# Main pipeline
# --------------------
if __name__ == "__main__":

    convert_dicoms_to_jpg()

    oversample_positive_class()

    resize_and_normalise()

    create_data_splits()

    print(
        "Preprocessing complete."
    )
