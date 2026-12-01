# Sign Language Detection System Using Deep Learning

## Project Overview

The **Sign Language Detection System** is a deep learning-based application designed to recognize American Sign Language (ASL) alphabet gestures using computer vision and Convolutional Neural Networks (CNN).

The system classifies hand gestures into 29 categories, including the English alphabet (A–Z) and three additional classes: `DEL`, `SPACE`, and `NOTHING`.

The project uses PyTorch to train a custom CNN model and OpenCV for image and webcam processing.

## Project Objectives

- Develop a CNN-based ASL alphabet recognition model.
- Automatically download and organize the ASL dataset.
- Split the dataset into training, validation, and testing sets.
- Train and evaluate a custom CNN architecture.
- Predict sign language gestures from images.
- Support real-time webcam-based recognition.
- Provide a graphical user interface using Tkinter.
- Restrict application access to 6:00 PM–10:00 PM.
- Maintain timestamped prediction records in a CSV file.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.9 | Programming language |
| PyTorch | Deep learning framework |
| CNN | Image classification |
| OpenCV | Computer vision and webcam processing |
| Tkinter | Graphical user interface |
| KaggleHub | Dataset downloading |
| NumPy | Numerical operations |
| Pandas | Dataset management and CSV logging |
| Pillow | Image processing |
| Scikit-learn | Model evaluation |

## Dataset

**Dataset:** ASL Alphabet Dataset

**Kaggle:** https://www.kaggle.com/datasets/grassknoted/asl-alphabet

The dataset contains 29 classes:

- 26 English alphabet classes: A–Z
- DEL
- SPACE
- NOTHING

The dataset is automatically downloaded using KaggleHub and organized into training, validation, and testing sets.

### Dataset Split

| Dataset | Images |
|---|---:|
| Training | 60,900 |
| Validation | 13,050 |
| Testing | 13,050 |
| **Total** | **87,000** |

## Model Architecture

A custom Convolutional Neural Network (CNN) is implemented using PyTorch.

The model consists of:

1. Convolutional layers for feature extraction.
2. Batch Normalization for stable training.
3. ReLU activation functions.
4. Max Pooling for spatial dimensionality reduction.
5. Adaptive Average Pooling.
6. Fully connected classification layers.
7. Dropout for regularization.
8. Softmax-based probability calculation during inference.

### Training Configuration

| Parameter | Value |
|---|---|
| Image size | 64 × 64 |
| Batch size | 32 |
| Epochs | 15 |
| Optimizer | AdamW |
| Learning rate | 0.0005 |
| Loss function | Cross Entropy Loss |
| Device | CPU |
| Number of classes | 29 |

Data augmentation includes small image rotations and brightness, contrast, and saturation adjustments.

## Model Performance

The latest training run produced the following results:

| Evaluation Metric | Result |
|---|---:|
| Training Accuracy | 99.91% |
| Validation Accuracy | 100.00% |
| Testing Accuracy | 99.98% |
| Test Loss | 0.0006 |

All 29 classes achieved approximately 1.00 precision, recall, and F1-score in the reported test evaluation.

**Note:** These results are from a random image-level split of the Kaggle dataset. Independent testing with unseen users, backgrounds, lighting conditions, and camera inputs is necessary to establish real-world performance.

## Project Structure

```text
sign_language_detection/
│
├── app.py
│
├── requirements.txt
│
├── README.md
│
├── src/
│   ├── __init__.py
│   ├── model.py
│   ├── prepare_data.py
│   ├── train.py
│   ├── inference.py
│   └── logger.py
│
├── data/
│   ├── raw/
│   └── processed/
│       ├── train.csv
│       ├── val.csv
│       ├── test.csv
│       ├── classes.json
│       └── dataset_summary.json
│
├── models/
│   └── asl_cnn.pth
│
└── outputs/
    ├── training_history.csv
    ├── evaluation_results.json
    ├── classification_report.txt
    └── predictions.csv
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Navigate to the project directory:

```bash
cd sign_language_detection
```

### 2. Create a virtual environment

```bash
py -3.9 -m venv .venv
```

Activate it in Windows PowerShell:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

Install PyTorch CPU version:

```bash
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

Install the remaining dependencies:

```bash
pip install -r requirements.txt
```

## Running the Project

### Step 1: Download and prepare the dataset

```bash
python -m src.prepare_data
```

This downloads the dataset and generates the training, validation, and testing CSV files.

### Step 2: Train the CNN model

```bash
python -m src.train
```

The trained model is saved as:

```text
models/asl_cnn.pth
```

### Step 3: Test image prediction

```bash
python -m src.inference
```

Enter the image path when prompted.

The model displays:

- Predicted sign.
- Prediction confidence.
- Top three predicted classes.

### Step 4: Run the graphical application

After the GUI implementation is added:

```bash
python app.py
```

The application is intended to support image uploads and real-time webcam recognition, with access restricted to the configured operating hours.

## Prediction Logging

The system maintains a CSV file to record prediction activities.

**Output file:**

```text
outputs/predictions.csv
```

The log includes:

| Column | Description |
|---|---|
| Date | Prediction date |
| Time | Prediction time |
| Timestamp | Complete date and time |
| Source | Image or webcam |
| Predicted_Sign | Recognized sign |
| Confidence_Percentage | Prediction confidence |

## Application Features

- Automatic dataset downloading.
- Automated dataset preparation.
- Custom CNN model training.
- 29-class ASL alphabet classification.
- Image-based prediction.
- Real-time webcam recognition (planned GUI integration).
- Tkinter graphical interface (planned GUI integration).
- 6 PM–10 PM operating-hour restriction (planned GUI integration).
- Timestamped CSV prediction logging.

## Limitations

- The current classifier is designed for static ASL alphabet images.
- Dynamic gestures, particularly J and Z, require motion or video-sequence recognition for reliable interpretation.
- Performance on unseen users and real-world webcam images may differ from the Kaggle test results.
- The model may be affected by poor lighting, hand positioning, image quality, and background variations.
- The system is an alphabet recognition prototype, not a complete natural-language sign language translator.

## Future Enhancements

- Improve real-world recognition using hand landmark detection.
- Implement temporal models for dynamic gestures.
- Extend recognition to complete words and sentences.
- Add text-to-speech output.
- Develop a web-based interface.
- Evaluate performance on independently collected sign language images and videos.
- Improve robustness across different users and environmental conditions.

## Author

**Ansha T V**

## Acknowledgement

Special thanks to the contributors of the ASL Alphabet Dataset on Kaggle.

Dataset: https://www.kaggle.com/datasets/grassknoted/asl-alphabet

---

**Project:** Sign Language Detection System Using Deep Learning  
**Framework:** PyTorch  
**Model:** Custom Convolutional Neural Network  
**Language:** Python
