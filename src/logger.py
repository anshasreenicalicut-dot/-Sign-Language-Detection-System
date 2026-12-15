
import csv
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = ROOT / "outputs"
LOG_FILE = OUTPUT_DIR / "predictions.csv"

HEADERS = [
    "Date",
    "Time",
    "Timestamp",
    "Source",
    "Predicted_Sign",
    "Confidence_Percentage"
]


def initialize_log():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    if not LOG_FILE.exists():
        with open(
            LOG_FILE,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.writer(file)
            writer.writerow(HEADERS)

    print("Prediction log initialized.")


def log_prediction(
    source,
    predicted_sign,
    confidence
):

    initialize_log()

    now = datetime.now()

    with open(
        LOG_FILE,
        "a",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            now.strftime("%Y-%m-%d"),
            now.strftime("%H:%M:%S"),
            now.strftime("%Y-%m-%d %H:%M:%S"),
            source,
            predicted_sign,
            round(float(confidence), 2)
        ])

    print(
        f"Logged: {predicted_sign} "
        f"({confidence:.2f}%)"
    )


if __name__ == "__main__":

    initialize_log()

    log_prediction(
        source="Image",
        predicted_sign="A",
        confidence=74.91
    )

    print(f"\nLog saved at: {LOG_FILE}")
