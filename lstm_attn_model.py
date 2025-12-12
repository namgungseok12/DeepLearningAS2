# lstm_attn_model.py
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


def softmax(x, axis=-1):
    x_max = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - x_max)
    return e / np.sum(e, axis=axis, keepdims=True)


# ==========================
# LSTM + Attention Classifier
# ==========================

class LSTMAttnClassifier:
    """
    Embedding -> LSTM -> Attention pooling -> Sigmoid classifier

    Attention은 단일 query vector q_att에 대해
      score_t = h_t · q_att
      alpha = softmax(score)
      h_att = Σ_t alpha_t * h_t
    로 계산.
    """

    def __init__(self, vocab_size, emb_dim=64, hidden_dim=64,
                 max_seq_len=256, seed=42):
        self.vocab_size = vocab_size
        self.emb_dim = emb_dim
        self.hidden_dim = hidden_dim
        self.max_seq_len = max_seq_len

        rng = np.random.RandomState(seed)

        # Embedding
        self.E = 0.01 * rng.randn(vocab_size, emb_dim).astype(np.float32)

        # LSTM weights
        D = emb_dim
        H = hidden_dim

        # x_t: (N,D), h_{t-1}: (N,H)
        # z_t = x_t W_x + h_{t-1} W_h + b  -> (N,4H)
        self.W_x = (rng.randn(D, 4 * H) / np.sqrt(D)).astype(np.float32)
        self.W_h = (rng.randn(H, 4 * H) / np.sqrt(H)).astype(np.float32)
        self.b = np.zeros(4 * H, dtype=np.float32)

        # Attention query vector
        self.q_att = (rng.randn(H) / np.sqrt(H)).astype(np.float32)   # (H,)

        # Classifier head
        self.W_out = (rng.randn(H, 1) / np.sqrt(H)).astype(np.float32)
        self.b_out = np.zeros(1, dtype=np.float32)

        # Gradients
        self.grads = {
            "E":      np.zeros_like(self.E),
            "W_x":    np.zeros_like(self.W_x),
            "W_h":    np.zeros_like(self.W_h),
            "b":      np.zeros_like(self.b),
            "q_att":  np.zeros_like(self.q_att),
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

        # LSTM forward
        h_prev = np.zeros((N, H), dtype=np.float32)
        c_prev = np.zeros((N, H), dtype=np.float32)

        hs = []
        cs = []
        gates = []   # (i,f,o,g) per time step
        xs = []

        for t in range(T):
            x_t = X_emb[:, t, :]   # (N,D)
            xs.append(x_t)

            z = x_t @ self.W_x + h_prev @ self.W_h + self.b  # (N,4H)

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

        # hs: list length T of (N,H) -> (N,T,H)
        H_seq = np.stack(hs, axis=1)

        # Attention pooling
        # scores = H_seq · q_att  -> (N,T)
        scores = np.tensordot(H_seq, self.q_att, axes=(2, 0))  # (N,T)
        alpha = softmax(scores, axis=1)                        # (N,T)

        # h_att = Σ_t alpha_t * h_t
        h_att = (alpha[:, :, None] * H_seq).sum(axis=1)        # (N,H)

        # Classifier
        z_out = h_att @ self.W_out + self.b_out    # (N,1)
        y_hat = sigmoid(z_out).reshape(-1)         # (N,)

        cache = {
            "X_ids": X_ids,
            "X_emb": X_emb,
            "hs": hs,
            "cs": cs,
            "gates": gates,
            "H_seq": H_seq,
            "scores": scores,
            "alpha": alpha,
            "h_att": h_att,
            "z_out": z_out,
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
        X_emb = cache["X_emb"]
        hs = cache["hs"]
        cs = cache["cs"]
        gates = cache["gates"]
        H_seq = cache["H_seq"]      # (N,T,H)
        scores = cache["scores"]    # (N,T)
        alpha = cache["alpha"]      # (N,T)
        h_att = cache["h_att"]
        z_out = cache["z_out"]

        N, T = X_ids.shape
        D = self.emb_dim
        H = self.hidden_dim

        # grad 초기화
        for k in self.grads:
            self.grads[k].fill(0.0)

        # ----- Output layer -----
        y_hat = sigmoid(z_out).reshape(-1)   # (N,)
        dz_out = (y_hat - y_true).reshape(N, 1) / N   # (N,1)

        dW_out = h_att.T @ dz_out           # (H,1)
        db_out = dz_out.sum(axis=0)         # (1,)
        dh_att = dz_out @ self.W_out.T      # (N,H)

        # ----- Attention backward -----
        # h_att = Σ_t alpha_t * H_t
        # dH_seq_from_hatt
        dH_seq = alpha[:, :, None] * dh_att[:, None, :]   # (N,T,H)

        # d alpha
        # alpha: (N,T), dh_att: (N,H), H_seq: (N,T,H)
        # dα[n,t] = dh_att[n] · H_seq[n,t]
        d_alpha = np.sum(dh_att[:, None, :] * H_seq, axis=2)  # (N,T)

        # alpha = softmax(scores)
        d_scores = np.zeros_like(scores)
        for n in range(N):
            a = alpha[n]        # (T,)
            da = d_alpha[n]     # (T,)
            dot = np.sum(da * a)
            d_scores[n] = a * (da - dot)

        # scores = H_seq @ q_att
        dH_seq_scores = d_scores[:, :, None] * self.q_att[None, None, :]  # (N,T,H)
        dq_att = np.sum(H_seq * d_scores[:, :, None], axis=(0, 1))        # (H,)

        dH_seq += dH_seq_scores  # total dH_seq

        # ----- LSTM backward (BPTT) -----
        dW_x = np.zeros_like(self.W_x)
        dW_h = np.zeros_like(self.W_h)
        db = np.zeros_like(self.b)
        dE = np.zeros_like(self.E)

        dh_next = np.zeros((N, H), dtype=np.float32)
        dc_next = np.zeros((N, H), dtype=np.float32)

        for t in reversed(range(T)):
            x_t = X_emb[:, t, :]   # (N,D)
            h_t = hs[t]
            c_t = cs[t]
            i, f, o, g = gates[t]

            h_prev = hs[t-1] if t > 0 else np.zeros_like(h_t)
            c_prev = cs[t-1] if t > 0 else np.zeros_like(c_t)

            # 현재 시점으로 들어오는 gradient: dH_seq[:,t,:] + dh_next
            dh = dh_next + dH_seq[:, t, :]
            dc = dc_next

            tanh_c = np.tanh(c_t)

            do = dh * tanh_c
            dc = dc + dh * o * (1.0 - tanh_c**2)

            df = dc * c_prev
            di = dc * g
            dg = dc * i

            di_pre = di * i * (1.0 - i)
            df_pre = df * f * (1.0 - f)
            do_pre = do * o * (1.0 - o)
            dg_pre = dg * (1.0 - g**2)

            dz = np.concatenate([di_pre, df_pre, do_pre, dg_pre], axis=1)  # (N,4H)

            dW_x += x_t.T @ dz                # (D,4H)
            dW_h += h_prev.T @ dz             # (H,4H)
            db += dz.sum(axis=0)              # (4H,)

            dx_t = dz @ self.W_x.T            # (N,D)
            dh_prev = dz @ self.W_h.T         # (N,H)
            dc_prev = dc * f                  # (N,H)

            # Embedding grad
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
        self.grads["q_att"] = dq_att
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
        self.q_att  -= lr * self.grads["q_att"]
        self.W_out  -= lr * self.grads["W_out"]
        self.b_out  -= lr * self.grads["b_out"]
