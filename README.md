# Handwritten Digit Recognition with PyTorch

A deep learning project using a convolutional neural network (CNN) in PyTorch to classify handwritten digits from the MNIST dataset.

## Project Overview

The goal of this project was to build practical experience with PyTorch and convolutional neural networks by training a model to recognize handwritten digits from 0 to 9.

The project includes:
- Training and testing on the MNIST dataset
- A custom CNN built with PyTorch
- Model evaluation on unseen test data
- Saving and reloading trained model weights
- Prediction on a custom handwritten digit image

## Model Architecture

The CNN contains:

- Two convolutional layers
- Max pooling
- ReLU activation functions
- Dropout for regularization
- Two fully connected layers
- Ten output classes corresponding to digits 0–9

The general data flow is:

28×28 grayscale image  
→ convolution + ReLU + pooling  
→ convolution + ReLU + pooling  
→ flatten  
→ fully connected layer  
→ output classification

## Project Structure

```text
DigitRecognition-MNIST-CNN/
├── data/           # Generated when MNIST is downloaded
├── images/
├── models/
│   └── mnist_cnn.pth
├── notebooks/
│   └── HandWrittenDigitRecog.ipynb
├── src/
│   ├── model.py
│   ├── train.py
│   └── predict.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Technologies Used

- Python
- PyTorch
- Torchvision
- Matplotlib
- Pillow

## Training

The model is trained on the MNIST training dataset using:

- Adam optimizer
- Cross-entropy loss
- Batch size of 100
- 10 training epochs

The training script automatically uses CUDA if a compatible GPU is available; otherwise, it runs on the CPU.



## Results

After 10 training epochs, the CNN correctly classified **9,731 out of 10,000 MNIST test images**, achieving a test accuracy of **97.31%**.

| Metric | Result |
| --- | --- |
| Training samples | 60,000 |
| Test samples | 10,000 |
| Training epochs | 10 |
| Test accuracy | **97.31%** |
| Average test loss | 1.4881 |

### Test Accuracy by Epoch

![Test accuracy by epoch](images/test_accuracy.png)

### Test Loss by Epoch

![Test loss by epoch](images/test_loss.png)


### Custom Handwritten Digit Prediction

The trained model was also tested on a handwritten digit image outside the MNIST test set.

![Custom handwritten digit](images/my_image2.jpg)

**Model prediction:** `6`

## Installation

Clone the repository and install the required Python packages:

```bash
pip install -r requirements.txt
```

## Usage

### Train the Model

From the project root, run:

```bash
python src/train.py
```

The trained model weights are saved to:

`models/mnist_cnn.pth`

### Run a Prediction

To classify the custom handwritten digit image using the saved model:

```bash
python src/predict.py
```

The prediction is printed to the terminal and the input image is displayed.



## What I Learned

Through this project, I gained hands-on experience with:

- PyTorch tensors, datasets, and DataLoaders
- Building a convolutional neural network with PyTorch
- Training models using forward propagation and backpropagation
- Using cross-entropy loss and the Adam optimizer
- Evaluating model performance on unseen test data
- Saving and loading trained model weights
- Running inference on custom image data
- Tracking and visualizing model performance across training epochs
- Refactoring an experimental Jupyter notebook into a structured Python project