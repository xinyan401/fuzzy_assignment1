# Artificial Neural Network (ANN) for Handwritten Digit Classification

## 1. Project Overview

This project implements an Artificial Neural Network (ANN) from scratch using Python and NumPy to classify handwritten digits.

The main objective is to investigate how different learning rates and network architectures affect ANN training performance and validation accuracy.

Four experiments are conducted and compared using training loss and validation accuracy.

## 2. Dataset

The project uses the built-in Digits dataset from Scikit-learn.

- Total samples: 1,797
- Number of classes: 10 (digits 0–9)
- Image size: 8 × 8 pixels
- Input features: 64
- Training samples: 1,437
- Validation samples: 360

### Data Preprocessing
- Pixel values are normalized by dividing by 16.0.
- The dataset is split into 80% training and 20% validation data.
- Stratified sampling is used to maintain class distribution.
- Random state is set to 42 for reproducibility.

## 3. ANN Implementation

The neural network is implemented from scratch using NumPy.

Main components include:

- He Weight Initialization
- ReLU Activation Function
- Softmax Activation Function
- One-Hot Encoding
- Forward Propagation
- Cross-Entropy Loss
- Backpropagation
- Mini-Batch Gradient Descent

## 4. Experimental Configurations

Four ANN configurations are evaluated:

| Experiment | Architecture | Learning Rate |
|---|---|---|
| Original | [64, 128, 64, 10] | 0.1 |
| Modification 1 | [64, 128, 64, 10] | 0.01 |
| Modification 2 | [64, 128, 64, 10] | 0.5 |
| Modification 3 | [64, 64, 32, 10] | 0.1 |

Common training settings:
- Epochs: 200
- Batch Size: 64
- Optimizer: Mini-Batch Gradient Descent

## 5. Requirements and Installation

### Prerequisites
- Python
- pip

### Step 1: Install Dependencies

Open a terminal in the project directory and run:

```bash
pip install -r requirements.txt
```

### Step 2: Run the Program

Execute the following command:

```bash
python main.py
```

The program will automatically:
1. Load and preprocess the Digits dataset.
2. Train all four ANN configurations.
3. Display training progress and final results.
4. Generate comparison graphs.
5. Generate the confusion matrix for Modification 2.
6. Compare the trainable parameters of the Original model and Modification 3.
7. Save experimental results and visualizations in the `experiments` folder.

## 6. Generated Outputs

After running the program, an `experiments` folder will be created automatically.

The folder contains:

- `experiment_results.csv` – Final performance comparison of all four experiments.
- `training_loss_comparison.png` – Training loss comparison.
- `validation_accuracy_comparison.png` – Validation accuracy comparison.
- `learning_rate_first_30_epochs.png` – Initial training loss comparison for different learning rates.
- Individual training loss and validation accuracy graphs for each experiment.
- `modification_2_confusion_matrix.png` – Confusion matrix of Modification 2.
- `network_parameter_comparison.png` – Trainable parameter comparison between the Original model and Modification 3.

All generated results are saved automatically after execution.

---

**Project:** BAI 3124 – Fuzzy System and Evolutionary Computing

**Assignment:** Individual Assignment – Build a Neural Network Using Python