import numpy as np


def sigmoid(x):
    x = np.clip(x, -30, 30)
    return 1.0 / (1.0 + np.exp(-x))


def binary_accuracy(y_hat, y_true):
    preds = (y_hat >= 0.5).astype(np.float32)
    return np.mean((preds == y_true).astype(np.float32))


def bce_loss(y_hat, y_true, eps=1e-8):
    """
    y_hat, y_true: shape (N,)
    """
    return -np.mean(
        y_true * np.log(y_hat + eps) +
        (1 - y_true) * np.log(1 - y_hat + eps)
    )


class SimpleRNNClassifier:
    """
    Embedding + 1-layer RNN + Linear + Sigmoid
    - 입력: X_ids (N, T)  정수 시퀀스
    - 출력: y_hat (N,)
    """

    def __init__(self, vocab_size, embed_dim=64, hidden_size=64, seed=42):
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.hidden_size = hidden_size

        rng = np.random.RandomState(seed)

        # Embedding: (V, d)
        self.E = 0.01 * rng.randn(vocab_size, embed_dim).astype(np.float32)

        # RNN: h_t = tanh(W_xh x_t + W_hh h_{t-1} + b_h)
        self.W_xh = (rng.randn(embed_dim, hidden_size) / np.sqrt(embed_dim)).astype(np.float32)
        self.W_hh = (rng.randn(hidden_size, hidden_size) / np.sqrt(hidden_size)).astype(np.float32)
        self.b_h = np.zeros(hidden_size, dtype=np.float32)

        # Output: z = W_o h_T + b_o  -> sigmoid
        self.W_o = (rng.randn(hidden_size, 1) / np.sqrt(hidden_size)).astype(np.float32)
        self.b_o = np.zeros(1, dtype=np.float32)

        # grad placeholders
        self.grads = {
            "E": np.zeros_like(self.E),
            "W_xh": np.zeros_like(self.W_xh),
            "W_hh": np.zeros_like(self.W_hh),
            "b_h": np.zeros_like(self.b_h),
            "W_o": np.zeros_like(self.W_o),
            "b_o": np.zeros_like(self.b_o),
        }

    def forward(self, X_ids):
        """
        X_ids: (N, T)  int64
        return:
            y_hat: (N,)
            cache: forward 중간 값들 (backward에 사용)
        """
        N, T = X_ids.shape
        H = self.hidden_size
        d = self.embed_dim

        # 각 time step의 h_t와 x_t를 저장 (BPTT용)
        hs = np.zeros((N, T, H), dtype=np.float32)
        xs = np.zeros((N, T, d), dtype=np.float32)

        # pad 토큰은 0이라고 가정
        pad_id = 0

        for n in range(N):
            h_t = np.zeros(H, dtype=np.float32)
            for t in range(T):
                wid = X_ids[n, t]
                if wid == pad_id:
                    # 패딩이면 그냥 이전 상태 유지 (혹은 continue)
                    hs[n, t] = h_t
                    xs[n, t] = 0.0
                    continue

                x_t = self.E[wid]          # (d,)
                xs[n, t] = x_t
                h_t = np.tanh(x_t @ self.W_xh + h_t @ self.W_hh + self.b_h)
                hs[n, t] = h_t

        # 마지막 time step의 hidden state를 representation으로 사용
        # (패딩이 뒤에만 있다고 가정)
        h_T = hs[:, -1, :]    # (N, H)

        z = h_T @ self.W_o + self.b_o    # (N, 1)
        y_hat = sigmoid(z).reshape(-1)   # (N,)

        cache = {
            "X_ids": X_ids,
            "hs": hs,
            "xs": xs,
            "h_T": h_T,
            "z": z,
            "y_hat": y_hat,
        }
        return y_hat, cache

    def backward(self, cache, y_true):
        """
        cache + y_true를 이용해 모든 파라미터의 gradient 계산
        y_true: (N,)
        """
        X_ids = cache["X_ids"]
        hs = cache["hs"]
        xs = cache["xs"]
        h_T = cache["h_T"]
        z = cache["z"]
        y_hat = cache["y_hat"]

        N, T = X_ids.shape
        H = self.hidden_size
        d = self.embed_dim

        # grad 초기화
        for k in self.grads:
            self.grads[k].fill(0.0)

        # dL/dz (BCE + sigmoid)
        # z: (N,1), y_hat: (N,), y_true: (N,)
        dz = (y_hat - y_true).reshape(N, 1) / N   # (N,1)

        # W_o, b_o
        dW_o = h_T.T @ dz               # (H,1)
        db_o = dz.sum(axis=0)           # (1,)

        # 마지막 hidden으로부터의 gradient
        dh_T = dz @ self.W_o.T          # (N,H)

        # RNN BPTT
        dW_xh = np.zeros_like(self.W_xh)
        dW_hh = np.zeros_like(self.W_hh)
        db_h = np.zeros_like(self.b_h)
        dE = np.zeros_like(self.E)

        pad_id = 0

        for n in range(N):
            dh_next = dh_T[n].copy()    # (H,)
            for t in reversed(range(T)):
                wid = X_ids[n, t]
                h_t = hs[n, t]          # (H,)

                if wid == pad_id:
                    # 패딩이면 넘어감
                    continue

                # h_{t-1}
                if t == 0:
                    h_prev = np.zeros(H, dtype=np.float32)
                else:
                    h_prev = hs[n, t-1]

                x_t = xs[n, t]          # (d,)

                # h_t = tanh(u_t), u_t = W_xh x_t + W_hh h_prev + b_h
                du = dh_next * (1.0 - h_t ** 2)   # (H,)

                dW_xh += np.outer(x_t, du)        # (d,H)
                dW_hh += np.outer(h_prev, du)     # (H,H)
                db_h += du

                # 다음 time step으로 전파될 dh
                dh_next = du @ self.W_hh.T        # (H,)

                # embedding gradient
                dE[wid] += du @ self.W_xh.T       # (d,)

        self.grads["E"] = dE
        self.grads["W_xh"] = dW_xh
        self.grads["W_hh"] = dW_hh
        self.grads["b_h"] = db_h
        self.grads["W_o"] = dW_o
        self.grads["b_o"] = db_o

    def step(self, lr=0.001):
        """
        SGD 업데이트
        """
        self.E  -= lr * self.grads["E"]
        self.W_xh -= lr * self.grads["W_xh"]
        self.W_hh -= lr * self.grads["W_hh"]
        self.b_h  -= lr * self.grads["b_h"]
        self.W_o  -= lr * self.grads["W_o"]
        self.b_o  -= lr * self.grads["b_o"]
