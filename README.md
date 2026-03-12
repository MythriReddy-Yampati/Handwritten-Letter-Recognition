# Handwritten Letter Recognition using Deep Learning

## Overview

This project implements a handwritten English letter recognition system
using deep learning. The model is trained on a dataset containing
thousands of handwritten characters and learns to classify each image as
one of the 26 English alphabet letters.

A Convolutional Neural Network (CNN) is used to learn patterns in
handwritten images. After training the model, the system can predict
letters from:

-   an input image containing a handwritten character
-   a drawing created by the user using the mouse

The project demonstrates how computer vision and deep learning
techniques can be combined to build a practical handwritten character
recognition system.

------------------------------------------------------------------------

# Key Features

  -----------------------------------------------------------------------
  Feature                     Description
  --------------------------- -------------------------------------------
  Dataset Training            Uses a dataset of handwritten English
                              letters for training

  Image Prediction            Predicts letters from uploaded images

  Drawing Panel               Allows users to draw letters using the
                              mouse

  Image Preprocessing         Cleans and normalizes images before
                              prediction

  CNN Classification          Uses a Convolutional Neural Network for
                              classification

  Visualization               Generates accuracy plots and confusion
                              matrix
  -----------------------------------------------------------------------

------------------------------------------------------------------------

# How the System Works

  Step   Process
  ------ -----------------------------------------------------------
  1      The handwritten dataset is loaded
  2      Images are normalized and reshaped
  3      A CNN model is built using convolution and pooling layers
  4      The model is trained using the dataset
  5      The trained model is saved
  6      Users provide an image or draw a letter
  7      The system predicts the letter

------------------------------------------------------------------------

# Data Preprocessing

Before training the neural network, the dataset undergoes several
preprocessing steps to ensure the data is suitable for model training.

### Dataset Loading

The dataset contains handwritten alphabet letters stored in a CSV file.\
Each row represents one image. The first column is the label
representing the letter, while the remaining columns contain pixel
values.

### Normalization

Pixel values range between **0 and 255**. These values are scaled to
**0--1** by dividing by 255.\
Normalization helps the neural network learn patterns more efficiently.

### Image Reshaping

The dataset images are stored as flattened pixel values.\
Before training, each image is reshaped into:

28 × 28 × 1

Where: - 28 = image height - 28 = image width - 1 = grayscale channel

### Train-Test Split

  Dataset         Purpose
  --------------- ------------------------------------
  Training Data   Used to train the neural network
  Testing Data    Used to evaluate the trained model

Splitting the dataset ensures that the model is evaluated on unseen
data.

------------------------------------------------------------------------

# Convolutional Neural Network (CNN)

A Convolutional Neural Network is used because it performs extremely
well in image classification tasks.\
CNN models automatically learn visual patterns such as:

-   edges
-   curves
-   shapes
-   handwriting structures

These learned features help the model distinguish between different
letters.

------------------------------------------------------------------------

# Model Architecture

The CNN architecture consists of several layers that process the input
image step by step.

### Convolution Layer

The convolution layer scans the image using filters that detect patterns
like edges and curves.

### Activation Function (ReLU)

After convolution, the **ReLU activation function** introduces
non-linearity so the network can learn complex patterns.

ReLU(x) = max(0, x)

### Pooling Layer

Pooling reduces the spatial size of the feature maps.

Benefits: - reduces computational cost - prevents overfitting -
preserves important features

The model uses **Max Pooling**.

### Flatten Layer

The flatten layer converts the 2D feature maps into a 1D vector so that
the data can be processed by fully connected layers.

### Fully Connected Layer

This layer combines extracted features and learns relationships between
them to determine the correct letter.

### Softmax Output Layer

The final layer outputs probabilities for each of the **26 alphabet
classes**.\
The letter with the highest probability becomes the predicted output.

------------------------------------------------------------------------

# Model Training

  Parameter       Value
  --------------- ---------------------------------
  Optimizer       Adam
  Loss Function   Sparse Categorical Crossentropy
  Epochs          5
  Batch Size      32

### Optimizer

The **Adam optimizer** updates the network weights efficiently during
training.

### Loss Function

Sparse categorical crossentropy is used because the problem involves
**multi-class classification (26 letters)**.

------------------------------------------------------------------------

# Model Evaluation

Two methods are used to evaluate model performance.

### Accuracy

Accuracy measures how many predictions are correct compared to the total
number of predictions.

### Confusion Matrix

A confusion matrix visualizes how well the model classifies each letter.

It highlights: - correct predictions - misclassified letters

This helps identify which letters are more difficult for the model to
distinguish.

------------------------------------------------------------------------

# Visualization

Two plots are generated during training.

### Accuracy Plot

Shows how the model accuracy improves during training.

### Confusion Matrix

Displays prediction performance across all letter classes.

------------------------------------------------------------------------

# Technology Stack

  Component                 Technology
  ------------------------- --------------------
  Programming Language      Python
  Deep Learning Framework   TensorFlow / Keras
  Data Processing           Pandas
  Numerical Computing       NumPy
  Visualization             Matplotlib
  Image Processing          OpenCV

------------------------------------------------------------------------

# Project Structure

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

------------------------------------------------------------------------

# Installation

Clone the repository

    git clone https://github.com/MythriReddy-Yampati/handwritten-letter-recognition.git
    cd handwritten-letter-recognition

Install dependencies

    pip install -r requirements.txt

------------------------------------------------------------------------

# Training the Model

    python src/train_model.py

This will:

-   train the neural network
-   generate accuracy graphs
-   generate a confusion matrix
-   save the trained model

------------------------------------------------------------------------

# Predicting Letters from an Image

    python src/predict_letter.py

Then provide the image path when prompted.

------------------------------------------------------------------------

# Drawing and Predicting Letters

    python src/draw_predict.py

Controls

  Action    Key
  --------- -------
  Draw      Mouse
  Predict   P
  Clear     C
  Quit      Q

------------------------------------------------------------------------

# Future Improvements

Possible improvements include:

-   recognizing handwritten words
-   improving prediction for drawn characters
-   building a graphical interface
-   deploying the model as a web application

------------------------------------------------------------------------

# Author

Mythri Reddy

This project demonstrates handwritten character recognition using deep
learning and convolutional neural networks.
