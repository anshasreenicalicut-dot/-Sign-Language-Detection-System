
import json
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from src.model import ASLCNN


ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "asl_cnn.pth"
CLASSES_PATH = ROOT / "data" / "processed" / "classes.json"

IMAGE_SIZE = 64

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


class ASLPredictor:

    def __init__(self):

        if not MODEL_PATH.exists():
            raise FileNotFoundError(MODEL_PATH)

        checkpoint = torch.load(
            MODEL_PATH,
            map_location=DEVICE,
            weights_only=True
        )

        # Use the exact class order saved during training.
        self.classes = checkpoint["classes"]

        with open(
            CLASSES_PATH,
            "r",
            encoding="utf-8"
        ) as file:
            saved_classes = json.load(file)

        if self.classes != saved_classes:
            raise ValueError(
                "Class mapping mismatch between checkpoint "
                "and classes.json. Please check the training data."
            )

        image_size = checkpoint.get(
            "image_size",
            IMAGE_SIZE
        )

        self.model = ASLCNN(
            num_classes=len(self.classes)
        )

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model.to(DEVICE)
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                [0.5, 0.5, 0.5],
                [0.5, 0.5, 0.5]
            )
        ])

        print("\nASL model loaded successfully!")
        print("Device:", DEVICE)
        print("Classes:", len(self.classes))

    def predict(self, image):

        if not isinstance(image, Image.Image):
            raise TypeError("Input must be a PIL Image.")

        image = image.convert("RGB")

        tensor = self.transform(image)
        tensor = tensor.unsqueeze(0).to(DEVICE)

        with torch.inference_mode():

            outputs = self.model(tensor)

            probabilities = torch.softmax(
                outputs,
                dim=1
            )

            confidence, predicted_index = probabilities.max(
                dim=1
            )

            # Also return the top 3 predictions for debugging.
            top_values, top_indices = torch.topk(
                probabilities,
                k=3,
                dim=1
            )

        predicted_label = self.classes[
            predicted_index.item()
        ]

        confidence_percentage = (
            confidence.item() * 100
        )

        top_predictions = []

        for value, index in zip(
            top_values[0],
            top_indices[0]
        ):

            top_predictions.append({
                "label": self.classes[index.item()],
                "confidence": value.item() * 100
            })

        return (
            predicted_label,
            confidence_percentage,
            top_predictions
        )


if __name__ == "__main__":

    predictor = ASLPredictor()

    image_path = input(
        "\nEnter image path to test: "
    ).strip().strip('"')

    path = Path(image_path)

    if not path.exists():

        print("Image not found.")

    else:

        image = Image.open(path)

        label, confidence, top_predictions = (
            predictor.predict(image)
        )

        print("\nPrediction:", label)
        print(f"Confidence: {confidence:.2f}%")

        print("\nTop 3 predictions:")

        for item in top_predictions:

            print(
                f"{item['label']}: "
                f"{item['confidence']:.2f}%"
            )
