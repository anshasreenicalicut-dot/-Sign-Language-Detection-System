
import json
import random
from pathlib import Path

import pandas as pd
import kagglehub


# ==================================================
# CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = ROOT / "data" / "processed"

DATASET_HANDLE = "grassknoted/asl-alphabet"

EXPECTED_CLASSES = (
    {chr(i) for i in range(97, 123)}
    | {"del", "space", "nothing"}
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

RANDOM_SEED = 42


# ==================================================
# DOWNLOAD / LOCATE DATASET
# ==================================================

def download_dataset():

    print("\nChecking Kaggle dataset...")

    dataset_path = kagglehub.dataset_download(
        DATASET_HANDLE
    )

    dataset_path = Path(dataset_path)

    print("Dataset location:", dataset_path)

    return dataset_path


# ==================================================
# FIND TRAINING DIRECTORY
# ==================================================

def find_class_directory(base_path):

    training_folder = (
        base_path
        / "asl_alphabet_train"
        / "asl_alphabet_train"
    )

    if not training_folder.exists():

        raise FileNotFoundError(
            f"Training folder not found: {training_folder}"
        )

    folder_names = {
        folder.name.lower()
        for folder in training_folder.iterdir()
        if folder.is_dir()
    }

    missing = EXPECTED_CLASSES - folder_names

    if missing:

        raise ValueError(
            f"Missing classes: {sorted(missing)}"
        )

    print("\nTraining directory verified:")
    print(training_folder)

    print("Number of classes:", len(folder_names))

    return training_folder


# ==================================================
# NORMALIZE LABELS
# ==================================================

def normalize_label(label):

    label = label.lower()

    if label == "space":
        return "SPACE"

    if label == "del":
        return "DEL"

    if label == "nothing":
        return "NOTHING"

    return label.upper()


# ==================================================
# CREATE DATASET SPLITS
# ==================================================

def create_splits(class_root):

    random.seed(RANDOM_SEED)

    train_records = []
    val_records = []
    test_records = []

    class_directories = sorted(
        [
            folder
            for folder in class_root.iterdir()
            if folder.is_dir()
            and folder.name.lower() in EXPECTED_CLASSES
        ],
        key=lambda folder: normalize_label(folder.name)
    )

    print("\nPreparing images...\n")

    for class_dir in class_directories:

        label = normalize_label(class_dir.name)

        images = [
            image
            for image in class_dir.rglob("*")
            if image.is_file()
            and image.suffix.lower() in IMAGE_EXTENSIONS
        ]

        random.shuffle(images)

        total = len(images)

        if total == 0:

            print("WARNING: No images found:", label)
            continue

        train_end = int(total * 0.70)

        val_end = train_end + int(total * 0.15)

        train_images = images[:train_end]

        val_images = images[train_end:val_end]

        test_images = images[val_end:]

        for image in train_images:

            train_records.append({
                "image_path": str(image.resolve()),
                "label": label
            })

        for image in val_images:

            val_records.append({
                "image_path": str(image.resolve()),
                "label": label
            })

        for image in test_images:

            test_records.append({
                "image_path": str(image.resolve()),
                "label": label
            })

        print(
            f"{label:8} | "
            f"Total: {total:5} | "
            f"Train: {len(train_images):5} | "
            f"Validation: {len(val_images):5} | "
            f"Test: {len(test_images):5}"
        )

    # Create processed directory
    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save training CSV
    pd.DataFrame(train_records).to_csv(
        PROCESSED_DIR / "train.csv",
        index=False
    )

    # Save validation CSV
    pd.DataFrame(val_records).to_csv(
        PROCESSED_DIR / "val.csv",
        index=False
    )

    # Save testing CSV
    pd.DataFrame(test_records).to_csv(
        PROCESSED_DIR / "test.csv",
        index=False
    )

    # Save class names
    classes = sorted(
        normalize_label(folder.name)
        for folder in class_directories
    )

    with open(
        PROCESSED_DIR / "classes.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(classes, file, indent=4)

    # Save summary
    summary = {
        "number_of_classes": len(classes),
        "classes": classes,
        "training_images": len(train_records),
        "validation_images": len(val_records),
        "testing_images": len(test_records),
        "total_images": (
            len(train_records)
            + len(val_records)
            + len(test_records)
        )
    }

    with open(
        PROCESSED_DIR / "dataset_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(summary, file, indent=4)

    print("\n===================================")
    print("DATASET PREPARATION SUCCESSFUL")
    print("===================================")

    print(json.dumps(summary, indent=4))


# ==================================================
# MAIN
# ==================================================

def main():

    dataset_path = download_dataset()

    class_root = find_class_directory(
        dataset_path
    )

    create_splits(class_root)


if __name__ == "__main__":
    main()
