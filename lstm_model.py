# lstm_model.py
# -*- coding: utf-8 -*-

import numpy as np


# ==========================
# 유틸 함수
# ==========================

def sigmoid(x):
    x = np.clip(x, -30, 30)
    return 1.0 / (1.0 + np.exp(-x))


def binary_accuracy(y_hat, y_true):
    preds = (y_hat >= 0.5).astype(np.float32)
    return np.mean((preds == y_true).astype(np.float32))


def bce_loss(y_hat, y_true, eps=1e-8):
    return -np.mean(
        y_true * np.log(y_hat + eps) +
        (1 - y_true) * np.log(1 - y_hat + eps)
    )


# ==========================
# LSTM Classifier
# ==========================

class LSTMClassifier:
    """
    단일 레이어 LSTM + 마지막 hidden state 기반 이진 분류기.
    - 입력: X_ids (N, T)
    - 구조: Embedding -> LSTM -> h_T -> Linear + Sigmoid
    """

    def __init__(self, vocab_size, emb_dim=64, hidden_dim=64, max_seq_len=256, seed=42):
        self.vocab_size = vocab_size
        self.emb_dim = emb_dim
        self.hidden_dim = hidden_dim
        self.max_seq_len = max_seq_len

        rng = np.random.RandomState(seed)

        # Embedding
        self.E = 0.01 * rng.randn(vocab_size, emb_dim).astype(np.float32)

        # LSTM weights
        # x_t: (N, D), h_{t-1}: (N, H)
        # z_t = x_t W_x + h_{t-1} W_h + b  -> (N, 4H)
        # i, f, o, g = split(z_t)
        D = emb_dim
        H = hidden_dim
        self.W_x = (rng.randn(D, 4 * H) / np.sqrt(D)).astype(np.float32)
        self.W_h = (rng.randn(H, 4 * H) / np.sqrt(H)).astype(np.float32)
        self.b = np.zeros(4 * H, dtype=np.float32)

        # Classifier head
        self.W_out = (rng.randn(H, 1) / np.sqrt(H)).astype(np.float32)
        self.b_out = np.zeros(1, dtype=np.float32)

        # Gradients
        self.grads = {
            "E":      np.zeros_like(self.E),
            "W_x":    np.zeros_like(self.W_x),
            "W_h":    np.zeros_like(self.W_h),
            "b":      np.zeros_like(self.b),
            "W_out":  np.zeros_like(self.W_out),
            "b_out":  np.zeros_like(self.b_out),
        }

    # --------------------------
    # Forward
    # --------------------------
    def forward(self, X_ids):
        """
        X_ids: (N, T)
        return:
          y_hat: (N,)
          cache: dict
        """
        N, T = X_ids.shape
        D = self.emb_dim
        H = self.hidden_dim

        # Embedding lookup
        X_emb = self.E[X_ids]  # (N, T, D)

        # 초기 hidden, cell
        h_prev = np.zeros((N, H), dtype=np.float32)
        c_prev = np.zeros((N, H), dtype=np.float32)

        # time-step 별 값 저장
        hs = []       # h_t
        cs = []       # c_t
        gates = []    # (i, f, o, g)
        xs = []       # x_t

        for t in range(T):
            x_t = X_emb[:, t, :]  # (N, D)
            xs.append(x_t)

            z = x_t @ self.W_x + h_prev @ self.W_h + self.b  # (N, 4H)

            z_i = z[:, 0:H]
            z_f = z[:, H:2*H]
            z_o = z[:, 2*H:3*H]
            z_g = z[:, 3*H:4*H]

            i = sigmoid(z_i)
            f = sigmoid(z_f)
            o = sigmoid(z_o)
            g = np.tanh(z_g)

            c_t = f * c_prev + i * g
            h_t = o * np.tanh(c_t)

            hs.append(h_t)
            cs.append(c_t)
            gates.append((i, f, o, g))

            h_prev = h_t
            c_prev = c_t

        h_T = hs[-1]  # 마지막 시점 hidden (N, H)

        z_out = h_T @ self.W_out + self.b_out  # (N, 1)
        y_hat = sigmoid(z_out).reshape(-1)      # (N,)

        cache = {
            "X_ids": X_ids,
            "X_emb": X_emb,
            "hs": hs,
            "cs": cs,
            "gates": gates,
            "z_out": z_out,
            "h_T": h_T,
        }
        return y_hat, cache

    # --------------------------
    # Backward
    # --------------------------
    def backward(self, cache, y_true):
        """
        BCE + sigmoid 기준 backward.
        y_true: (N,)
        """
        X_ids = cache["X_ids"]
        X_emb = cache["X_emb"]     # (N, T, D)
        hs = cache["hs"]           # list of length T, each (N,H)
        cs = cache["cs"]           # list of length T, each (N,H)
        gates = cache["gates"]     # list of (i,f,o,g)
        h_T = cache["h_T"]
        z_out = cache["z_out"]

        N, T = X_ids.shape
        D = self.emb_dim
        H = self.hidden_dim

        # grad 초기화
        for k in self.grads:
            self.grads[k].fill(0.0)

        # ---- output layer ----
        y_hat = sigmoid(z_out).reshape(-1)  # (N,)
        dz_out = (y_hat - y_true).reshape(N, 1) / N   # (N,1)

        dW_out = hs[-1].T @ dz_out                  # (H,1)
        db_out = dz_out.sum(axis=0)                 # (1,)
        dh_T = dz_out @ self.W_out.T                # (N,H)

        # LSTM 역전파 준비
        dW_x = np.zeros_like(self.W_x)
        dW_h = np.zeros_like(self.W_h)
        db = np.zeros_like(self.b)
        dE = np.zeros_like(self.E)

        dh_next = dh_T
        dc_next = np.zeros((N, H), dtype=np.float32)

        for t in reversed(range(T)):
            x_t = X_emb[:, t, :]     # (N,D)
            h_t = hs[t]              # (N,H)
            c_t = cs[t]
            i, f, o, g = gates[t]

            h_prev = hs[t-1] if t > 0 else np.zeros_like(h_t)
            c_prev = cs[t-1] if t > 0 else np.zeros_like(c_t)

            # h_t = o * tanh(c_t)
            tanh_c = np.tanh(c_t)
            dh = dh_next
            dc = dc_next

            do = dh * tanh_c
            dc = dc + dh * o * (1.0 - tanh_c**2)

            df = dc * c_prev
            di = dc * g
            dg = dc * i

            # gate pre-activation gradients
            di_pre = di * i * (1.0 - i)
            df_pre = df * f * (1.0 - f)
            do_pre = do * o * (1.0 - o)
            dg_pre = dg * (1.0 - g**2)

            dz = np.concatenate([di_pre, df_pre, do_pre, dg_pre], axis=1)  # (N,4H)

            dW_x += x_t.T @ dz              # (D,4H)
            dW_h += h_prev.T @ dz           # (H,4H)
            db += dz.sum(axis=0)            # (4H,)

            dx_t = dz @ self.W_x.T          # (N,D)
            dh_prev = dz @ self.W_h.T       # (N,H)
            dc_prev = dc * f                # (N,H)

            # embedding gradient 누적
            for n in range(N):
                wid = X_ids[n, t]
                dE[wid] += dx_t[n]

            dh_next = dh_prev
            dc_next = dc_prev

        # gradient 저장
        self.grads["E"] = dE
        self.grads["W_x"] = dW_x
        self.grads["W_h"] = dW_h
        self.grads["b"] = db
        self.grads["W_out"] = dW_out
        self.grads["b_out"] = db_out

    # --------------------------
    # 파라미터 업데이트
    # --------------------------
    def step(self, lr=0.001):
        self.E      -= lr * self.grads["E"]
        self.W_x    -= lr * self.grads["W_x"]
        self.W_h    -= lr * self.grads["W_h"]
        self.b      -= lr * self.grads["b"]
        self.W_out  -= lr * self.grads["W_out"]
        self.b_out  -= lr * self.grads["b_out"]
