"""Reproduce the best Titanic submission using only NumPy and pandas.

Run from the project root:
    python src/train_titanic_mlp.py

The Kaggle train.csv and test.csv files must be placed in data/.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FEATURE_COLS = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Title_int"]


def load_features(data_dir):
    """Load data and apply the same preprocessing to train and test."""
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")

    # Fill missing values with statistics computed from the training data only.
    age_median = train["Age"].median()
    fare_median = train["Fare"].median()
    for frame in (train, test):
        frame["Age"] = frame["Age"].fillna(age_median)
        frame["Fare"] = frame["Fare"].fillna(fare_median)
        frame["Sex"] = frame["Sex"].map({"male": 0, "female": 1})
        frame["Title"] = frame["Name"].str.extract(r",\s*([A-Za-z]+)\.")

    title_map = {
        "Mr": 0,
        "Miss": 1,
        "Mrs": 2,
        "Master": 3,
        "Mlle": 1,
        "Mme": 2,
        "Ms": 1,
    }
    for frame in (train, test):
        frame["Title_int"] = frame["Title"].map(title_map).fillna(4)

    X = train[FEATURE_COLS].to_numpy(dtype=float)
    y = train["Survived"].to_numpy(dtype=int)
    X_test = test[FEATURE_COLS].to_numpy(dtype=float)

    if np.isnan(X).any() or np.isnan(X_test).any():
        raise ValueError("Features still contain missing values after preprocessing.")

    return train, test, X, y, X_test


def split_train_validation(X, y, seed):
    """Use a fixed shuffle so the experiment can be reproduced."""
    rng = np.random.default_rng(seed)
    indices = rng.permutation(X.shape[0])
    split_index = int(X.shape[0] * 0.8)
    train_indices = indices[:split_index]
    val_indices = indices[split_index:]
    return (
        X[train_indices],
        y[train_indices],
        X[val_indices],
        y[val_indices],
        train_indices,
        val_indices,
    )


def softmax(x):
    """Row-wise softmax with max subtraction for numerical stability."""
    x = x - np.max(x, axis=1, keepdims=True)
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)


def initialize_parameters(input_size, seed):
    """He initialization for a 7 -> 16 -> 16 -> 2 ReLU network."""
    rng = np.random.default_rng(seed)
    hidden1_size = 16
    hidden2_size = 16
    output_size = 2

    return {
        "W1": np.sqrt(2 / input_size) * rng.standard_normal((input_size, hidden1_size)),
        "b1": np.zeros(hidden1_size),
        "W2": np.sqrt(2 / hidden1_size) * rng.standard_normal((hidden1_size, hidden2_size)),
        "b2": np.zeros(hidden2_size),
        "W3": np.sqrt(2 / hidden2_size) * rng.standard_normal((hidden2_size, output_size)),
        "b3": np.zeros(output_size),
    }


def forward(X, params):
    hidden1_output = np.maximum(X @ params["W1"] + params["b1"], 0)
    hidden2_output = np.maximum(hidden1_output @ params["W2"] + params["b2"], 0)
    probs = softmax(hidden2_output @ params["W3"] + params["b3"])
    return probs


def accuracy(X, y, params):
    return (np.argmax(forward(X, params), axis=1) == y).mean()


def train_model(X_train, y_train, X_val, y_val, learning_rate, iterations, seed):
    params = initialize_parameters(X_train.shape[1], seed)
    batch_size = X_train.shape[0]
    W1, b1 = params["W1"], params["b1"]
    W2, b2 = params["W2"], params["b2"]
    W3, b3 = params["W3"], params["b3"]

    for i in range(iterations):
        # Forward propagation.
        hidden1_input = X_train @ W1 + b1
        mask1 = hidden1_input <= 0
        hidden1_output = hidden1_input.copy()
        hidden1_output[mask1] = 0

        hidden2_input = hidden1_output @ W2 + b2
        mask2 = hidden2_input <= 0
        hidden2_output = hidden2_input.copy()
        hidden2_output[mask2] = 0

        probs = softmax(hidden2_output @ W3 + b3)

        # Softmax + cross-entropy gradient at the output scores.
        dscores = probs.copy()
        dscores[np.arange(batch_size), y_train] -= 1
        dscores /= batch_size

        dW3 = hidden2_output.T @ dscores
        db3 = np.sum(dscores, axis=0)

        dhidden2_output = dscores @ W3.T
        dhidden2_input = dhidden2_output.copy()
        dhidden2_input[mask2] = 0
        dW2 = hidden1_output.T @ dhidden2_input
        db2 = np.sum(dhidden2_input, axis=0)

        dhidden1_output = dhidden2_input @ W2.T
        dhidden1_input = dhidden1_output.copy()
        dhidden1_input[mask1] = 0
        dW1 = X_train.T @ dhidden1_input
        db1 = np.sum(dhidden1_input, axis=0)

        # Full-batch gradient descent.
        W1 -= learning_rate * dW1
        b1 -= learning_rate * db1
        W2 -= learning_rate * dW2
        b2 -= learning_rate * db2
        W3 -= learning_rate * dW3
        b3 -= learning_rate * db3

        if (i + 1) % 500 == 0 or i == 0:
            correct_probs = probs[np.arange(batch_size), y_train]
            loss = -np.log(correct_probs + 1e-7).mean()
            print(
                f"iteration={i + 1:4d} loss={loss:.6f} "
                f"train_acc={accuracy(X_train, y_train, params):.6f} "
                f"val_acc={accuracy(X_val, y_val, params):.6f}"
            )

    return params


def print_validation_audit(train, val_indices, X_val, y_val, params):
    """Show where the remaining validation errors are concentrated."""
    val_probs = forward(X_val, params)
    val_audit = train.iloc[val_indices].copy()
    val_audit["pred"] = val_probs.argmax(axis=1)
    val_audit["wrong"] = val_audit["pred"] != val_audit["Survived"]
    error_grid = val_audit.groupby(["Pclass", "Sex"])["wrong"].mean().unstack()
    print("\nValidation error rate by Pclass and Sex (Sex: 0=male, 1=female):")
    print(error_grid)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data_dir = PROJECT_ROOT / "data"
    output_dir = PROJECT_ROOT / "submissions"
    output_dir.mkdir(exist_ok=True)

    train, test, X, y, X_test = load_features(data_dir)
    X_train, y_train, X_val, y_val, _, val_indices = split_train_validation(X, y, args.seed)

    # Standardization statistics come from the training split only.
    feature_mean = X_train.mean(axis=0)
    feature_std = X_train.std(axis=0)
    X_train_scaled = (X_train - feature_mean) / feature_std
    X_val_scaled = (X_val - feature_mean) / feature_std
    X_test_scaled = (X_test - feature_mean) / feature_std

    params = train_model(
        X_train_scaled,
        y_train,
        X_val_scaled,
        y_val,
        args.learning_rate,
        args.iterations,
        args.seed,
    )

    train_accuracy = accuracy(X_train_scaled, y_train, params)
    val_accuracy = accuracy(X_val_scaled, y_val, params)
    print(f"\nFinal train accuracy: {train_accuracy:.6f}")
    print(f"Final validation accuracy: {val_accuracy:.6f}")
    print_validation_audit(train, val_indices, X_val_scaled, y_val, params)

    test_pred = np.argmax(forward(X_test_scaled, params), axis=1)
    submission = pd.DataFrame({"PassengerId": test["PassengerId"], "Survived": test_pred})
    assert submission.shape == (418, 2)
    assert set(np.unique(test_pred)).issubset({0, 1})

    submission_path = output_dir / "mlp2_relu_He_title-v3_reproduced.csv"
    params_path = output_dir / "mlp2_relu_He_title-v3_reproduced_params.npz"
    submission.to_csv(submission_path, index=False)
    np.savez(
        params_path,
        **params,
        feature_mean=feature_mean,
        feature_std=feature_std,
        val_indices=val_indices,
    )
    print(f"\nSaved submission: {submission_path}")
    print(f"Saved parameters: {params_path}")


if __name__ == "__main__":
    main()
