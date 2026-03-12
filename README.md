
# Handwritten Letter Recognition using Deep Learning

## Overview

This project implements a handwritten English letter recognition system using deep learning.
The model is trained on a dataset containing thousands of handwritten characters and learns to classify each image as one of the **26 English alphabet letters**.

A **Convolutional Neural Network (CNN)** is used to learn patterns in handwritten images. After training the model, the system can predict letters from:

- an input image containing a handwritten character
- a drawing created by the user using the mouse

The goal of this project is to demonstrate how computer vision and deep learning techniques can be combined to build a practical handwritten character recognition system.

---

## Key Features

| Feature | Description |
|------|------|
| Dataset Training | Uses a dataset of handwritten English letters |
| Image Prediction | Predicts letters from image files |
| Drawing Panel | Users can draw letters using the mouse |
| Image Preprocessing | Images are normalized before prediction |
| CNN Classification | Uses a convolutional neural network |
| Visualization | Generates accuracy plot and confusion matrix |

---

## How the System Works

| Step | Process |
|-----|-----|
| 1 | Load handwritten letter dataset |
| 2 | Normalize and reshape images |
| 3 | Build CNN architecture |
| 4 | Train the neural network |
| 5 | Save trained model |
| 6 | User provides image or drawing |
| 7 | System predicts the letter |

---

## Data Preprocessing

Before training the neural network, the dataset goes through several preprocessing steps.

### Dataset Loading

The dataset contains handwritten letters stored in a CSV file.

Each row represents one image:
- First column → letter label
- Remaining columns → pixel values

### Normalization

Pixel values range from **0–255**.
They are scaled to **0–1** by dividing by 255.

### Image Reshaping

Images are reshaped into:

```
28 x 28 x 1
```

Where:
- 28 = image height
- 28 = image width
- 1 = grayscale channel

### Train Test Split

| Dataset | Purpose |
|------|------|
| Training Data | Used to train the neural network |
| Testing Data | Used to evaluate model performance |

---

## Convolutional Neural Network (CNN)

A CNN is used because it performs very well for **image classification tasks**.

CNN models automatically learn features such as:
- edges
- curves
- shapes
- handwriting structures

---

## Model Architecture

### Convolution Layer
Extracts features such as edges and shapes from images.

### ReLU Activation
Introduces non‑linearity.

```
ReLU(x) = max(0, x)
```

### Max Pooling Layer
Reduces spatial size while keeping important features.

### Flatten Layer
Converts feature maps into a vector.

### Fully Connected Layer
Combines extracted features for classification.

### Softmax Output Layer
Outputs probabilities for **26 letters**.

---

## Model Training

| Parameter | Value |
|------|------|
| Optimizer | Adam |
| Loss Function | Sparse Categorical Crossentropy |
| Epochs | 5 |
| Batch Size | 32 |

---

## Model Evaluation

### Accuracy
Measures percentage of correct predictions.

### Confusion Matrix
Shows correct and incorrect predictions for each class.

---

## Visualization

During training two plots are generated:

- Accuracy Plot
- Confusion Matrix

---

## Technology Stack

| Component | Technology |
|------|------|
| Programming Language | Python |
| Deep Learning Framework | TensorFlow / Keras |
| Data Processing | Pandas |
| Numerical Computing | NumPy |
| Visualization | Matplotlib |
| Image Processing | OpenCV |

---

## Project Structure

```
Letter_recognition
│
├── dataset
│   └── A_Z Handwritten Data.csv
│
├── models
│   └── handwritten_letter_model.h5
│
├── src
│   ├── train_model.py
│   ├── preprocess.py
│   ├── predict_letter.py
│   └── draw_predict.py
│
├── results
│   ├── accuracy_plot.png
│   └── confusion_matrix.png
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Installation

Clone the repository

```
git clone https://github.com/MythriReddy-Yampati/handwritten-letter-recognition.git
cd handwritten-letter-recognition
```

Install dependencies

```
pip install -r requirements.txt
```

---

## Training the Model

```
python src/train_model.py
```

---

## Predicting Letters from Image

```
python src/predict_letter.py
```

---

## Drawing and Predicting Letters

```
python src/draw_predict.py
```

### Controls

| Action | Key |
|------|------|
| Draw | Mouse |
| Predict | P |
| Clear | C |
| Quit | Q |

---

## Future Improvements

- Recognizing handwritten words
- Improving prediction for drawn characters
- Building a graphical interface
- Deploying as a web application

---

## Author

**Mythri Reddy**

This project demonstrates handwritten character recognition using deep learning and convolutional neural networks.
