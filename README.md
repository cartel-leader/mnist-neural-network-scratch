# MNIST Digit Classifier from Scratch

A 2-layer neural network built from scratch using only NumPy for handwritten digit recognition on the MNIST dataset.

## Architecture
- **Input Layer:** 784 neurons (28x28 flattened grayscale images)
- **Hidden Layer:** 10 neurons with ReLU activation
- **Output Layer:** 10 neurons with Softmax activation
- **Optimizer:** Batch Gradient Descent (Learning Rate: 0.05)

## How to Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt