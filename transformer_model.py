# transformer_model.py
# -*- coding: utf-8 -*-

import numpy as np


# ==========================
# 유틸 함수들
# ==========================

def sigmoid(x):
    x = np.clip(x, -30, 30)
    return 1.0 / (1.0 + np.exp(-x))


def binary_accuracy(y_hat, y_true):
    preds = (y_hat >= 0.5).astype(np.float32)
    return np.mean((preds == y_true).astype(np.float32))


def bce_loss(y_hat, y_true, eps=1e-8):
    """
    기본 Binary Cross-Entropy Loss (가중치 없는 버전)
    y_hat, y_true: (N,)
    """
    return -np.mean(
        y_true * np.log(y_hat + eps) +
        (1 - y_true) * np.log(1 - y_hat + eps)
    )


def softmax(x, axis=-1):
    x_max = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - x_max)
    return e / np.sum(e, axis=axis, keepdims=True)


def positional_encoding(max_len, d_model):
    """
    고정 sinusoidal positional encoding (파라미터 X)
    반환: (max_len, d_model)
    """
    pe = np.zeros((max_len, d_model), dtype=np.float32)
    position = np.arange(0, max_len, dtype=np.float32)[:, None]
    div_term = np.exp(
        np.arange(0, d_model, 2, dtype=np.float32) * (-np.log(10000.0) / d_model)
    )
    pe[:, 0::2] = np.sin(position * div_term)
    pe[:, 1::2] = np.cos(position * div_term)
    return pe


# ==========================
# Self-Attention Classifier
# ==========================

class SelfAttentionClassifier:
    """
    Single-head self-attention + mean pooling + sigmoid classifier.

    - 입력: X_ids (N, T)  # 정수 시퀀스, pad 토큰은 0이라고 가정
    - 구조:
        Embedding
      + Positional Encoding(고정)
      + Self-Attention(Q,K,V)
      + Output projection(W_o)
      + Time mean pooling
      + Linear + Sigmoid
    """

    def __init__(self, vocab_size, d_model=64, max_seq_len=256, seed=42):
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_seq_len = max_seq_len

        rng = np.random.RandomState(seed)

        # Embedding: (V, D)
        self.E = 0.01 * rng.randn(vocab_size, d_model).astype(np.float32)

        # 고정 positional encoding
        self.PE = positional_encoding(max_seq_len, d_model)  # (T_max, D)

        # Self-attention projection matrices
        self.W_q = (rng.randn(d_model, d_model) / np.sqrt(d_model)).astype(np.float32)
        self.W_k = (rng.randn(d_model, d_model) / np.sqrt(d_model)).astype(np.float32)
        self.W_v = (rng.randn(d_model, d_model) / np.sqrt(d_model)).astype(np.float32)
        self.W_o = (rng.randn(d_model, d_model) / np.sqrt(d_model)).astype(np.float32)

        # Classifier head
        self.W_cls = (rng.randn(d_model, 1) / np.sqrt(d_model)).astype(np.float32)
        self.b_cls = np.zeros(1, dtype=np.float32)

        # Gradients
        self.grads = {
            "E":     np.zeros_like(self.E),
            "W_q":   np.zeros_like(self.W_q),
            "W_k":   np.zeros_like(self.W_k),
            "W_v":   np.zeros_like(self.W_v),
            "W_o":   np.zeros_like(self.W_o),
            "W_cls": np.zeros_like(self.W_cls),
            "b_cls": np.zeros_like(self.b_cls),
        }

    # --------------------------
    # Forward
    # --------------------------
    def forward(self, X_ids):
        """
        X_ids: (N, T)  int64
        return:
            y_hat: (N,)
            cache: dict (backward에 사용)
        """
        N, T = X_ids.shape
        D = self.d_model

        # 1) Embedding lookup
        H = self.E[X_ids]          # (N, T, D)

        # 2) Positional encoding 더하기 (고정)
        H = H + self.PE[:T][None, :, :]   # (N, T, D)

        # 3) Self-attention
        Q = H @ self.W_q   # (N, T, D)
        K = H @ self.W_k   # (N, T, D)
        V = H @ self.W_v   # (N, T, D)

        scale = np.sqrt(D).astype(np.float32)
        # scores: (N, T, T)
        scores = np.matmul(Q, np.transpose(K, (0, 2, 1))) / scale
        A = softmax(scores, axis=-1)           # (N, T, T)

        H_attn = np.matmul(A, V)               # (N, T, D)
        H_out = H_attn @ self.W_o              # (N, T, D)

        # 4) Mean pooling over time
        H_mean = H_out.mean(axis=1)            # (N, D)

        # 5) Classifier
        z = H_mean @ self.W_cls + self.b_cls   # (N, 1)
        y_hat = sigmoid(z).reshape(-1)         # (N,)

        cache = {
            "X_ids":  X_ids,
            "H":      H,
            "Q":      Q,
            "K":      K,
            "V":      V,
            "scores": scores,
            "A":      A,
            "H_attn": H_attn,
            "H_out":  H_out,
            "H_mean": H_mean,
            "z":      z,
            "y_hat":  y_hat,
        }
        return y_hat, cache

    # --------------------------
    # Backward
    # --------------------------
    def backward(self, cache, y_true, sample_weight=None):
        """
        cache + y_true를 이용해 모든 파라미터의 gradient 계산.

        y_true: (N,)
        sample_weight: (N,) or None
            - None이면 모든 샘플 weight=1
            - 클래스 불균형 보정할 때 (예: SLI에 더 큰 weight) 사용
        """
        X_ids = cache["X_ids"]
        H = cache["H"]
        Q = cache["Q"]; K = cache["K"]; V = cache["V"]
        scores = cache["scores"]; A = cache["A"]
        H_attn = cache["H_attn"]; H_out = cache["H_out"]
        H_mean = cache["H_mean"]
        y_hat = cache["y_hat"]

        N, T = X_ids.shape
        D = self.d_model

        # grad 초기화
        for k in self.grads:
            self.grads[k].fill(0.0)

        # sample weight
        if sample_weight is None:
            sw = np.ones_like(y_true, dtype=np.float32)
        else:
            sw = sample_weight.astype(np.float32)
        sw = sw.reshape(N, 1)   # (N,1)

        # 1) dL/dz (BCE + sigmoid)
        #   일반 BCE: dz = (y_hat - y_true)/N
        #   가중치 포함: dz = (y_hat - y_true) * w / N
        dz = (y_hat - y_true).reshape(N, 1) * sw / N      # (N,1)

        # Classifier head
        dW_cls = H_mean.T @ dz          # (D,1)
        db_cls = dz.sum(axis=0)         # (1,)
        dH_mean = dz @ self.W_cls.T     # (N,D)

        # 2) Mean pooling 역전파: H_mean = mean_t H_out
        dH_out = np.repeat(dH_mean[:, None, :], T, axis=1) / T   # (N,T,D)

        # 3) H_out = H_attn @ W_o
        # dW_o: (D,D)
        dW_o = np.einsum("ntd,ntk->dk", H_attn, dH_out)
        dH_attn = dH_out @ self.W_o.T

        # 4) H_attn = A @ V
        dA = np.matmul(dH_attn, np.transpose(V, (0, 2, 1)))      # (N,T,T)
        dV = np.matmul(np.transpose(A, (0, 2, 1)), dH_attn)      # (N,T,D)

        # 5) softmax(scores) = A 역전파
        dScores = np.zeros_like(scores)
        for n in range(N):
            for t in range(T):
                a = A[n, t]          # (T,)
                da = dA[n, t]        # (T,)
                dot = np.sum(da * a)
                dScores[n, t] = a * (da - dot)

        scale = np.sqrt(D).astype(np.float32)
        dQ = np.matmul(dScores, K) / scale                          # (N,T,D)
        dK = np.matmul(np.transpose(dScores, (0, 2, 1)), Q) / scale # (N,T,D)

        # 6) Q,K,V = H @ W_q,W_k,W_v
        dH = np.zeros_like(H)                      # (N,T,D)

        dW_q = np.einsum("ntd,ntk->dk", H, dQ)     # (D,D)
        dH += dQ @ self.W_q.T

        dW_k = np.einsum("ntd,ntk->dk", H, dK)     # (D,D)
        dH += dK @ self.W_k.T

        dW_v = np.einsum("ntd,ntk->dk", H, dV)     # (D,D)
        dH += dV @ self.W_v.T

        # 7) H = E[X_ids] + PE   (PE는 고정이라 gradient 없음)
        dE = np.zeros_like(self.E)
        for n in range(N):
            for t in range(T):
                wid = X_ids[n, t]
                dE[wid] += dH[n, t]

        # grad 저장
        self.grads["E"]     = dE
        self.grads["W_q"]   = dW_q
        self.grads["W_k"]   = dW_k
        self.grads["W_v"]   = dW_v
        self.grads["W_o"]   = dW_o
        self.grads["W_cls"] = dW_cls
        self.grads["b_cls"] = db_cls

    # --------------------------
    # 파라미터 업데이트
    # --------------------------
    def step(self, lr=0.001):
        self.E     -= lr * self.grads["E"]
        self.W_q   -= lr * self.grads["W_q"]
        self.W_k   -= lr * self.grads["W_k"]
        self.W_v   -= lr * self.grads["W_v"]
        self.W_o   -= lr * self.grads["W_o"]
        self.W_cls -= lr * self.grads["W_cls"]
        self.b_cls -= lr * self.grads["b_cls"]
