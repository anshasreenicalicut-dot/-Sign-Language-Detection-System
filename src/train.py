

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from sklearn.metrics import (
    accuracy_score,
    classification_report
)

from src.model import ASLCNN


# ==================================================
# CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"

IMAGE_SIZE = 64
BATCH_SIZE = 32
EPOCHS = 15
LEARNING_RATE = 0.0005

# Use all available images
MAX_TRAIN_SAMPLES = None
MAX_VAL_SAMPLES = None
MAX_TEST_SAMPLES = None

RANDOM_SEED = 42
NUM_WORKERS = 0

MODEL_PATH = MODEL_DIR / "asl_cnn.pth"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

torch.set_num_threads(4)


# ==================================================
# REPRODUCIBILITY
# ==================================================

def set_seed():

    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_SEED)


# ==================================================
# DATA AUGMENTATION
# ==================================================

train_transform = transforms.Compose([

    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    transforms.RandomRotation(
        degrees=12
    ),

    transforms.ColorJitter(
        brightness=0.15,
        contrast=0.15,
        saturation=0.10
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        [0.5, 0.5, 0.5],
        [0.5, 0.5, 0.5]
    )
])


eval_transform = transforms.Compose([

    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    transforms.ToTensor(),

    transforms.Normalize(
        [0.5, 0.5, 0.5],
        [0.5, 0.5, 0.5]
    )
])


# ==================================================
# DATASET
# ==================================================

class ASLDataset(Dataset):

    def __init__(
        self,
        csv_path,
        classes,
        transform=None,
        limit=None
    ):

        self.data = pd.read_csv(csv_path)

        if limit is not None and len(self.data) > limit:

            self.data = self.data.sample(
                n=limit,
                random_state=RANDOM_SEED
            ).reset_index(drop=True)

        self.label_to_index = {
            label: index
            for index, label in enumerate(classes)
        }

        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        row = self.data.iloc[index]

        image_path = row["image_path"]

        image = Image.open(
            image_path
        ).convert("RGB")

        if self.transform:
            image = self.transform(image)

        label = self.label_to_index[
            row["label"]
        ]

        return image, label


# ==================================================
# EVALUATION
# ==================================================

def evaluate(model, loader, criterion):

    model.eval()

    total_loss = 0

    predictions_list = []
    labels_list = []

    with torch.inference_mode():

        for images, labels in loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(
                outputs,
                labels
            )

            total_loss += loss.item()

            predictions = outputs.argmax(dim=1)

            predictions_list.extend(
                predictions.cpu().numpy()
            )

            labels_list.extend(
                labels.cpu().numpy()
            )

    avg_loss = total_loss / max(len(loader), 1)

    accuracy = accuracy_score(
        labels_list,
        predictions_list
    )

    return (
        avg_loss,
        accuracy,
        labels_list,
        predictions_list
    )


# ==================================================
# MAIN TRAINING
# ==================================================

def main():

    set_seed()

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n================================")
    print("IMPROVED ASL CNN TRAINING")
    print("================================")

    print("Device:", DEVICE)
    print("Epochs:", EPOCHS)
    print("Batch size:", BATCH_SIZE)
    print("Learning rate:", LEARNING_RATE)

    # ----------------------------------------------
    # LOAD CLASSES
    # ----------------------------------------------

    with open(
        DATA_DIR / "classes.json",
        "r",
        encoding="utf-8"
    ) as file:

        classes = json.load(file)

    print("Number of classes:", len(classes))

    # ----------------------------------------------
    # LOAD DATASETS
    # ----------------------------------------------

    train_dataset = ASLDataset(
        DATA_DIR / "train.csv",
        classes,
        train_transform,
        MAX_TRAIN_SAMPLES
    )

    val_dataset = ASLDataset(
        DATA_DIR / "val.csv",
        classes,
        eval_transform,
        MAX_VAL_SAMPLES
    )

    test_dataset = ASLDataset(
        DATA_DIR / "test.csv",
        classes,
        eval_transform,
        MAX_TEST_SAMPLES
    )

    print("Training images:", len(train_dataset))
    print("Validation images:", len(val_dataset))
    print("Testing images:", len(test_dataset))

    # ----------------------------------------------
    # DATA LOADERS
    # ----------------------------------------------

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    # ----------------------------------------------
    # MODEL
    # ----------------------------------------------

    model = ASLCNN(
        num_classes=len(classes)
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.0001
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2
    )

    best_accuracy = -1.0

    history = []

    # ----------------------------------------------
    # TRAINING LOOP
    # ----------------------------------------------

    for epoch in range(EPOCHS):

        model.train()

        running_loss = 0.0
        correct = 0
        total = 0

        print(
            f"\nEpoch {epoch + 1}/{EPOCHS}"
        )

        for batch_index, (images, labels) in enumerate(
            train_loader
        ):

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad(
                set_to_none=True
            )

            outputs = model(images)

            loss = criterion(
                outputs,
                labels
            )

            loss.backward()

            optimizer.step()

            running_loss += loss.item()

            predictions = outputs.argmax(dim=1)

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

            if (batch_index + 1) % 100 == 0:

                print(
                    f"Batch {batch_index + 1}/"
                    f"{len(train_loader)} | "
                    f"Loss: {loss.item():.4f}"
                )

        train_loss = running_loss / max(
            len(train_loader), 1
        )

        train_accuracy = correct / max(
            total, 1
        )

        # ------------------------------------------
        # VALIDATION
        # ------------------------------------------

        val_loss, val_accuracy, _, _ = evaluate(
            model,
            val_loader,
            criterion
        )

        scheduler.step(val_accuracy)

        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Train Loss: {train_loss:.4f} | "
            f"Train Accuracy: {train_accuracy * 100:.2f}%"
        )

        print(
            f"Val Loss: {val_loss:.4f} | "
            f"Val Accuracy: {val_accuracy * 100:.2f}%"
        )

        print(
            f"Learning Rate: {current_lr:.7f}"
        )

        history.append({

            "epoch": epoch + 1,

            "train_loss": train_loss,

            "train_accuracy": train_accuracy,

            "val_loss": val_loss,

            "val_accuracy": val_accuracy,

            "learning_rate": current_lr
        })

        # ------------------------------------------
        # SAVE BEST MODEL
        # ------------------------------------------

        if val_accuracy > best_accuracy:

            best_accuracy = val_accuracy

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "classes": classes,
                    "image_size": IMAGE_SIZE,
                    "best_validation_accuracy": best_accuracy
                },
                MODEL_PATH
            )

            print("Best model saved!")

    # ----------------------------------------------
    # SAVE TRAINING HISTORY
    # ----------------------------------------------

    pd.DataFrame(history).to_csv(
        OUTPUT_DIR / "training_history.csv",
        index=False
    )

    # ----------------------------------------------
    # LOAD BEST MODEL
    # ----------------------------------------------

    print("\nEvaluating best model...")

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    # ----------------------------------------------
    # FINAL TEST
    # ----------------------------------------------

    test_loss, test_accuracy, y_true, y_pred = evaluate(
        model,
        test_loader,
        criterion
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(classes))),
        target_names=classes,
        zero_division=0
    )

    print("\n================================")
    print("FINAL RESULTS")
    print("================================")

    print(
        f"Best Validation Accuracy: "
        f"{best_accuracy * 100:.2f}%"
    )

    print(
        f"Test Accuracy: "
        f"{test_accuracy * 100:.2f}%"
    )

    print(f"Test Loss: {test_loss:.4f}")

    print("\nClassification Report:")
    print(report)

    with open(
        OUTPUT_DIR / "classification_report.txt",
        "w",
        encoding="utf-8"
    ) as file:

        file.write(report)

    results = {

        "best_validation_accuracy": best_accuracy,

        "test_accuracy": test_accuracy,

        "test_loss": test_loss,

        "number_of_classes": len(classes),

        "training_images": len(train_dataset),

        "validation_images": len(val_dataset),

        "testing_images": len(test_dataset)
    }

    with open(
        OUTPUT_DIR / "evaluation_results.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4
        )

    print("\nTraining completed!")

    print("Model:", MODEL_PATH)

    print(
        "History:",
        OUTPUT_DIR / "training_history.csv"
    )

    print(
        "Results:",
        OUTPUT_DIR / "evaluation_results.json"
    )


if __name__ == "__main__":
    main()
