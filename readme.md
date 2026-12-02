<div align="center">

<img src=".github/banner.svg" width="100%" alt="CNN Digit Recognition: Keras CNN on MNIST with a draw-and-predict desktop app" />

<img src="https://img.shields.io/badge/python-3.x-0D1219?style=flat-square&logo=python&logoColor=00FF9C&labelColor=080B10" alt="Python" />
<img src="https://img.shields.io/badge/tensorflow-keras-0D1219?style=flat-square&logo=tensorflow&logoColor=00D9FF&labelColor=080B10" alt="TensorFlow / Keras" />
<img src="https://img.shields.io/badge/dataset-MNIST-0D1219?style=flat-square&labelColor=080B10" alt="MNIST" />

[Overview](#overview) · [Models](#models) · [Inference pipeline](#inference-pipeline) · [Run it](#run-it)

</div>

## Overview

A convolutional neural network for handwritten digit classification, plus a small **Tkinter desktop app**: draw a digit with the mouse and the trained model predicts it with a confidence score. The app reproduces MNIST's preprocessing (crop, fit into 20×20, centre in 28×28) so hand-drawn input matches the training distribution.

```mermaid
flowchart LR
    A["train_mnist_cnn.py<br/>MNIST 60k / 10k"] -->|mnist_cnn.keras| C["Deployment_Model.py<br/>Tkinter canvas"]
    U(["mouse drawing"]) --> C
    C --> P["invert → bbox crop → 20×20 fit<br/>→ centre in 28×28 → /255"]
    P --> M["CNN softmax"] --> R["digit + confidence"]

    classDef s fill:#0B2230,stroke:#00D9FF,color:#E6EDF3
    class A,C,P,M,R s
```

## Models

| Script | Data | Architecture | Output |
|---|---|---|---|
| `train_mnist_cnn.py` | MNIST, 28×28 | Conv(32, 3×3) → MaxPool → Conv(64, 3×3) → MaxPool → Dense(128) → Dense(10, softmax). Adam, 5 epochs, batch 64, 10% validation | `mnist_cnn.keras`; prints test accuracy |
| `Digit_Predict_Model_sklearn_CNN.py` | scikit-learn `load_digits`, 8×8 | Conv(32, 3×3) → MaxPool → Dense(64) → Dense(10, softmax). Adam, 20 epochs | `sklearn_digits_cnn.h5` |

Trained weights are git-ignored. Run the training script once to create them, and the script prints the test accuracy for that run.

## Inference pipeline

`Deployment_Model.py` loads `mnist_cnn.keras` and, on **Predict**:

1. inverts the canvas so the stroke is white on black, as in MNIST
2. crops to the drawing's bounding box
3. fits it into 20×20 with LANCZOS resampling, keeping the aspect ratio
4. pastes it centred on a 28×28 black canvas (4 px margin, as in MNIST)
5. normalises to [0, 1], predicts, and shows `argmax` with its softmax confidence

## Run it

```bash
git clone https://github.com/Niranjan20061907/cnn_digit_recognition.git
cd cnn_digit_recognition
python -m venv venv && source venv/bin/activate
pip install tensorflow numpy pillow scikit-learn

python train_mnist_cnn.py          # downloads MNIST, trains, saves mnist_cnn.keras
python Deployment_Model.py         # opens the draw-and-predict window
```

Tkinter ships with most Python installers. On Debian/Ubuntu, install `python3-tk` if it's missing.

---

<div align="center"><sub><code>02 // AI &amp; INTELLIGENT SYSTEMS</code> · part of <a href="https://github.com/Niranjan20061907">Niranjan K's portfolio</a></sub></div>
