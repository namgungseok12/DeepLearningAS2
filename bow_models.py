
import numpy as np


# --------------------------
# 공통 유틸
# --------------------------

def sigmoid(x):
    x = np.clip(x, -30, 30)
    return 1.0 / (1.0 + np.exp(-x))


def binary_accuracy(y_hat, y_true):
    preds = (y_hat >= 0.5).astype(np.float32)
    return np.mean((preds == y_true).astype(np.float32))


# --------------------------
# Logistic Regression
# --------------------------

def train_logistic_regression(X_train, y_train, X_dev, y_dev,
                              lr=0.1, reg_lambda=1e-4, num_epochs=300):
    N, D = X_train.shape
    W = 0.01 * np.random.randn(D).astype(np.float32)
    b = 0.0

    for epoch in range(1, num_epochs + 1):
        z = X_train.dot(W) + b
        y_hat = sigmoid(z)

        eps = 1e-8
        loss = -np.mean(
            y_train * np.log(y_hat + eps) +
            (1 - y_train) * np.log(1 - y_hat + eps)
        )
        loss += 0.5 * reg_lambda * np.sum(W * W)

        dz = (y_hat - y_train) / N
        dW = X_train.T.dot(dz) + reg_lambda * W
        db = np.sum(dz)

        W -= lr * dW
        b -= lr * db

        if epoch % 20 == 0 or epoch == 1:
            train_acc = binary_accuracy(sigmoid(X_train.dot(W) + b), y_train)
            dev_acc = binary_accuracy(sigmoid(X_dev.dot(W) + b), y_dev)
            print(f"[LogReg] Epoch {epoch:3d} | loss={loss:.4f} "
                  f"| train_acc={train_acc:.3f} | dev_acc={dev_acc:.3f}")

    return W, b


# --------------------------
# MLP (1 hidden layer)
# --------------------------

def train_mlp(X_train, y_train, X_dev, y_dev,
              hidden_size=64, lr=0.01, reg_lambda=1e-4, num_epochs=300):
    N, D = X_train.shape
    H = hidden_size

    W1 = (np.random.randn(D, H) / np.sqrt(D)).astype(np.float32)
    b1 = np.zeros(H, dtype=np.float32)
    W2 = (np.random.randn(H, 1) / np.sqrt(H)).astype(np.float32)
    b2 = np.zeros(1, dtype=np.float32)

    y_train_col = y_train.reshape(-1, 1)

    for epoch in range(1, num_epochs + 1):
        # forward
        z1 = X_train.dot(W1) + b1      # (N,H)
        h = np.maximum(0, z1)          # ReLU
        z2 = h.dot(W2) + b2            # (N,1)
        y_hat = sigmoid(z2)            # (N,1)

        eps = 1e-8
        loss = -np.mean(
            y_train_col * np.log(y_hat + eps) +
            (1 - y_train_col) * np.log(1 - y_hat + eps)
        )
        loss += 0.5 * reg_lambda * (np.sum(W1 * W1) + np.sum(W2 * W2))

        # backward
        N_batch = X_train.shape[0]
        dz2 = (y_hat - y_train_col) / N_batch      # (N,1)
        dW2 = h.T.dot(dz2) + reg_lambda * W2       # (H,1)
        db2 = dz2.sum(axis=0)                      # (1,)

        dh = dz2.dot(W2.T)                         # (N,H)
        dz1 = dh.copy()
        dz1[z1 <= 0] = 0                           # ReLU backward

        dW1 = X_train.T.dot(dz1) + reg_lambda * W1 # (D,H)
        db1 = dz1.sum(axis=0)                      # (H,)

        # update
        W1 -= lr * dW1
        b1 -= lr * db1
        W2 -= lr * dW2
        b2 -= lr * db2

        if epoch % 20 == 0 or epoch == 1:
            y_hat_train = sigmoid(
                np.maximum(0, X_train.dot(W1) + b1).dot(W2) + b2
            )
            y_hat_dev = sigmoid(
                np.maximum(0, X_dev.dot(W1) + b1).dot(W2) + b2
            )
            train_acc = binary_accuracy(y_hat_train.reshape(-1), y_train)
            dev_acc = binary_accuracy(y_hat_dev.reshape(-1), y_dev)

            print(f"[MLP]    Epoch {epoch:3d} | loss={loss:.4f} "
                  f"| train_acc={train_acc:.3f} | dev_acc={dev_acc:.3f}")

    params = (W1, b1, W2, b2)
    return params


def mlp_predict_proba(X, params):
    W1, b1, W2, b2 = params
    z1 = X.dot(W1) + b1
    h = np.maximum(0, z1)
    z2 = h.dot(W2) + b2
    return sigmoid(z2).reshape(-1)
