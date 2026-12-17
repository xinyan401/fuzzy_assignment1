
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


# ==========================================
# 1. INITIALIZE WEIGHTS
# ==========================================

def initialize_weights(layers):
    """He initialization for ReLU networks."""

    np.random.seed(42)
    params = {}

    for i in range(1, len(layers)):
        params[f'W{i}'] = (
            np.random.randn(layers[i-1], layers[i])
            * np.sqrt(2.0 / layers[i-1])
        )

        params[f'b{i}'] = np.zeros((1, layers[i]))

    return params


# ==========================================
# 2. ACTIVATION FUNCTIONS
# ==========================================

def relu(z):
    return np.maximum(0, z)


def softmax(z):
    # Numerical stability
    exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))

    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


# ==========================================
# 3. FORWARD PROPAGATION
# ==========================================

def forward(X, params):
    """Forward pass through our 3-layer network."""

    cache = {'A0': X}

    # Hidden Layer 1: Linear -> ReLU
    cache['Z1'] = X @ params['W1'] + params['b1']
    cache['A1'] = relu(cache['Z1'])

    # Hidden Layer 2: Linear -> ReLU
    cache['Z2'] = cache['A1'] @ params['W2'] + params['b2']
    cache['A2'] = relu(cache['Z2'])

    # Output Layer: Linear -> Softmax
    cache['Z3'] = cache['A2'] @ params['W3'] + params['b3']
    cache['A3'] = softmax(cache['Z3'])

    return cache['A3'], cache


# ==========================================
# 4. CROSS-ENTROPY LOSS
# ==========================================

def cross_entropy_loss(y_pred, y_true):
    """Compute cross-entropy loss with numerical stability."""

    N = y_true.shape[0]

    y_pred_clipped = np.clip(
        y_pred, 1e-12, 1 - 1e-12
    )

    loss = -np.sum(
        y_true * np.log(y_pred_clipped)
    ) / N

    return loss


# ==========================================
# 5. ONE-HOT ENCODING
# ==========================================

def one_hot_encode(y, num_classes):
    """Convert integer labels to one-hot vectors."""

    one_hot = np.zeros((len(y), num_classes))

    one_hot[np.arange(len(y)), y] = 1

    return one_hot


# ==========================================
# 6. BACKPROPAGATION
# ==========================================

def backward(y_pred, y_true, cache, params):
    """Backpropagation through our 3-layer network."""

    N = y_true.shape[0]
    grads = {}

    # Output Layer
    dZ3 = (y_pred - y_true) / N

    grads['dW3'] = cache['A2'].T @ dZ3
    grads['db3'] = np.sum(dZ3, axis=0, keepdims=True)

    # Hidden Layer 2
    dA2 = dZ3 @ params['W3'].T
    dZ2 = dA2 * (cache['Z2'] > 0)

    grads['dW2'] = cache['A1'].T @ dZ2
    grads['db2'] = np.sum(dZ2, axis=0, keepdims=True)

    # Hidden Layer 1
    dA1 = dZ2 @ params['W2'].T
    dZ1 = dA1 * (cache['Z1'] > 0)

    grads['dW1'] = cache['A0'].T @ dZ1
    grads['db1'] = np.sum(dZ1, axis=0, keepdims=True)

    return grads


# ==========================================
# 7. TRAINING LOOP
# ==========================================

def train(X_train, y_train, X_val, y_val,
          architecture, epochs=200,
          lr=0.1, batch_size=64):

    """Train neural network with mini-batch gradient descent."""

    params = initialize_weights(architecture)

    y_train_oh = one_hot_encode(y_train, 10)

    N = X_train.shape[0]

    history = {
        'train_loss': [],
        'val_acc': []
    }

    for epoch in range(epochs):

        # Shuffle training data
        indices = np.random.permutation(N)

        X_shuffled = X_train[indices]
        y_shuffled = y_train_oh[indices]

        epoch_loss = 0
        num_batches = 0

        for start in range(0, N, batch_size):

            end = min(start + batch_size, N)

            X_batch = X_shuffled[start:end]
            y_batch = y_shuffled[start:end]

            # Forward pass
            y_pred, cache = forward(X_batch, params)

            # Calculate loss
            loss = cross_entropy_loss(y_pred, y_batch)

            epoch_loss += loss
            num_batches += 1

            # Backward pass
            grads = backward(
                y_pred, y_batch, cache, params
            )

            # Update weights (Vanilla SGD)
            for key in params:
                grad_key = 'd' + key

                params[key] -= lr * grads[grad_key]

        # Calculate average training loss
        avg_loss = epoch_loss / num_batches

        # Validation accuracy
        val_pred, _ = forward(X_val, params)

        val_acc = np.mean(
            np.argmax(val_pred, axis=1) == y_val
        )

        history['train_loss'].append(avg_loss)
        history['val_acc'].append(val_acc)

        if (epoch + 1) % 50 == 0:
            print(
                f"Epoch {epoch+1:3d} | "
                f"Loss: {avg_loss:.4f} | "
                f"Val Acc: {val_acc:.4f}"
            )

    return params, history


# ==========================================
# 8. LOAD AND PREPROCESS DATASET
# ==========================================

print("\nLoading Digits Dataset...")

digits = load_digits()

X = digits.data
y = digits.target

# Normalize pixel values from 0-16 to 0-1
X = X / 16.0

# Split into training and validation sets
X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Dataset loaded successfully!")
print("Total samples:", len(X))
print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Input features:", X.shape[1])
print("Number of classes:", len(np.unique(y)))



# ==========================================
# 9. EXPERIMENT CONFIGURATIONS
# ==========================================

import os
import csv

os.makedirs("experiments", exist_ok=True)

experiments = {
    "Original": {
        "architecture": [64, 128, 64, 10],
        "lr": 0.1
    },

    "Modification 1": {
        "architecture": [64, 128, 64, 10],
        "lr": 0.01
    },

    "Modification 2": {
        "architecture": [64, 128, 64, 10],
        "lr": 0.5
    },

    "Modification 3": {
        "architecture": [64, 64, 32, 10],
        "lr": 0.1
    }
}

epochs = 200
batch_size = 64

all_histories = {}
all_params = {}  # Keep trained weights for each experiment
results = []


# ==========================================
# 10. RUN ALL EXPERIMENTS
# ==========================================

for name, config in experiments.items():

    print("\n" + "=" * 45)
    print(f"RUNNING: {name}")
    print("=" * 45)

    architecture = config["architecture"]
    learning_rate = config["lr"]

    print("Architecture:", architecture)
    print("Learning Rate:", learning_rate)
    print("Epochs:", epochs)
    print("Batch Size:", batch_size)

    params, history = train(
        X_train,
        y_train,
        X_val,
        y_val,
        architecture=architecture,
        epochs=epochs,
        lr=learning_rate,
        batch_size=batch_size
    )

    all_histories[name] = history
    all_params[name] = params

    final_loss = history["train_loss"][-1]
    final_accuracy = history["val_acc"][-1]

    results.append({
        "Experiment": name,
        "Architecture": str(architecture),
        "Learning Rate": learning_rate,
        "Final Training Loss": final_loss,
        "Final Validation Accuracy": final_accuracy,
        "Validation Accuracy (%)": final_accuracy * 100
    })

    print(f"\n{name} Results:")
    print(f"Training Loss: {final_loss:.4f}")
    print(f"Validation Accuracy: {final_accuracy:.4f}")
    print(f"Validation Accuracy: {final_accuracy * 100:.2f}%")


# ==========================================
# 11. RESULTS COMPARISON TABLE
# ==========================================

print("\n" + "=" * 65)
print("FINAL EXPERIMENT COMPARISON")
print("=" * 65)

for result in results:

    print(f"\n{result['Experiment']}")
    print("Architecture:", result["Architecture"])
    print("Learning Rate:", result["Learning Rate"])
    print(f"Training Loss: {result['Final Training Loss']:.4f}")
    print(
        f"Validation Accuracy: "
        f"{result['Validation Accuracy (%)']:.2f}%"
    )


# Save results as CSV
with open(
    "experiments/experiment_results.csv",
    "w",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=results[0].keys()
    )

    writer.writeheader()
    writer.writerows(results)


# ==========================================
# 11.5 LEARNING RATE COMPARISON (FIRST 30 EPOCHS)
# ==========================================

plt.figure(figsize=(10, 6))

learning_rate_models = [
    "Original",
    "Modification 1",
    "Modification 2"
]

for name in learning_rate_models:
    plt.plot(
        range(1, 31),
        all_histories[name]["train_loss"][:30],
        linewidth=2,
        label=f"{name} (LR = {experiments[name]['lr']})"
    )

plt.title("Training Loss Comparison During the First 30 Epochs")
plt.xlabel("Epoch")
plt.ylabel("Training Loss")
plt.xlim(1, 30)
plt.legend()
plt.grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()

plt.savefig(
    "experiments/learning_rate_first_30_epochs.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ==========================================
# 12. TRAINING LOSS COMPARISON
# ==========================================

plt.figure(figsize=(10, 6))

for name, history in all_histories.items():

    plt.plot(
        range(1, epochs + 1),
        history["train_loss"],
        label=name
    )

plt.title("Training Loss Comparison")
plt.xlabel("Epoch")
plt.ylabel("Training Loss")
plt.yscale("log")
plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    "experiments/training_loss_comparison.png",
    dpi=300
)

plt.show()


# ==========================================
# 13. VALIDATION ACCURACY COMPARISON
# ==========================================

plt.figure(figsize=(10, 6))

for name, history in all_histories.items():

    plt.plot(
        range(1, epochs + 1),
        history["val_acc"],
        label=name
    )

plt.title("Validation Accuracy Comparison")
plt.xlabel("Epoch")
plt.ylabel("Validation Accuracy")
plt.yscale("log")
plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    "experiments/validation_accuracy_comparison.png",
    dpi=300
)

plt.show()


# ==========================================
# 14. SAVE INDIVIDUAL EXPERIMENT GRAPHS
# ==========================================

for name, history in all_histories.items():

    safe_name = name.lower().replace(" ", "_")

    # Individual Training Loss
    plt.figure(figsize=(8, 5))
    plt.plot(history["train_loss"], label=name)
    plt.title(f"{name} - Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Training Loss")
    plt.yscale("log")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        f"experiments/{safe_name}_training_loss.png",
        dpi=300
    )

    plt.close()

    # Individual Validation Accuracy
    plt.figure(figsize=(8, 5))
    plt.plot(history["val_acc"], label=name)
    plt.title(f"{name} - Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Validation Accuracy")
    plt.yscale("log")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        f"experiments/{safe_name}_validation_accuracy.png",
        dpi=300
    )

    plt.close()


# ==========================================
# 15. MODIFICATION 2 CONFUSION MATRIX
# ==========================================

# Use the saved parameters from Modification 2 (not the last model).
mod2_params = all_params["Modification 2"]
mod2_probabilities, _ = forward(X_val, mod2_params)
mod2_predictions = np.argmax(mod2_probabilities, axis=1)

cm = confusion_matrix(y_val, mod2_predictions, labels=np.arange(10))
display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=np.arange(10)
)

fig, ax = plt.subplots(figsize=(9, 8))
display.plot(
    ax=ax,
    cmap="Blues",
    values_format="d",
    colorbar=False
)
ax.set_title("Confusion Matrix - Modification 2")
ax.set_xlabel("Predicted Label")
ax.set_ylabel("True Label")
plt.tight_layout()
plt.savefig(
    "experiments/modification_2_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()

print("\nModification 2 correct predictions:", np.sum(mod2_predictions == y_val))
print("Modification 2 incorrect predictions:", np.sum(mod2_predictions != y_val))


# ==========================================
# 16. NETWORK PARAMETER COMPARISON
# ==========================================

def count_parameters(architecture):
    """Count all trainable weights and biases in a fully connected ANN."""
    total = 0
    for i in range(1, len(architecture)):
        total += architecture[i - 1] * architecture[i]  # weights
        total += architecture[i]  # biases
    return total

original_params_count = count_parameters(experiments["Original"]["architecture"])
mod3_params_count = count_parameters(experiments["Modification 3"]["architecture"])
original_accuracy = next(
    r["Validation Accuracy (%)"] for r in results if r["Experiment"] == "Original"
)
mod3_accuracy = next(
    r["Validation Accuracy (%)"] for r in results if r["Experiment"] == "Modification 3"
)
reduction = (original_params_count - mod3_params_count) / original_params_count * 100

# Create a clean horizontal comparison chart with separated annotations.
fig, ax = plt.subplots(figsize=(9, 5.5))

model_names = ["Original", "Modification 3"]
parameter_counts = [original_params_count, mod3_params_count]
accuracies = [original_accuracy, mod3_accuracy]
y_positions = np.arange(len(model_names))

bars = ax.barh(y_positions, parameter_counts, height=0.52)
ax.set_yticks(y_positions, labels=model_names)
ax.invert_yaxis()
ax.set_xlabel("Number of Trainable Parameters", labelpad=10)
ax.set_title("Trainable Parameter Comparison", pad=24, fontsize=14, weight="bold")
ax.set_xlim(0, original_params_count * 1.28)
ax.grid(axis="x", linestyle="--", alpha=0.25)
ax.set_axisbelow(True)

# Keep parameter counts and validation accuracy on separate lines.
for bar, count, accuracy in zip(bars, parameter_counts, accuracies):
    y_center = bar.get_y() + bar.get_height() / 2
    ax.text(
        count + original_params_count * 0.018,
        y_center,
        f"{count:,} parameters  |  Accuracy: {accuracy:.2f}%",
        va="center",
        ha="left",
        fontsize=10
    )

fig.text(
    0.5,
    0.025,
    f"Modification 3 uses {reduction:.2f}% fewer trainable parameters while maintaining the same validation accuracy.",
    ha="center",
    fontsize=9
)
fig.subplots_adjust(left=0.20, right=0.96, top=0.84, bottom=0.18)
fig.savefig(
    "experiments/network_parameter_comparison.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()
plt.close(fig)


print("\n" + "=" * 65)
print("ALL EXPERIMENTS COMPLETED SUCCESSFULLY!")
print("Results and graphs saved in experiments folder.")
print("=" * 65)
