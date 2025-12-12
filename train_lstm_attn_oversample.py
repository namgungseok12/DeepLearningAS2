# train_lstm_attn_oversample.py
# -*- coding: utf-8 -*-

import numpy as np
from enni_data import load_split_texts, build_vocab_seq, texts_to_sequences
from lstm_attn_model import LSTMAttnClassifier, bce_loss, binary_accuracy


def confusion(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(np.float32)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    return tp, fp, tn, fn


def oversample_minority(X, y, factor=3):
    """
    SLI(1) 샘플을 factor배로 복제해서 oversampling.
    factor=3이면 SLI 샘플을 3배(원본 + 2배 복제).
    """
    X_pos = X[y == 1]
    y_pos = y[y == 1]

    if X_pos.shape[0] == 0:
        return X, y

    X_aug = np.concatenate([X, np.repeat(X_pos, factor - 1, axis=0)], axis=0)
    y_aug = np.concatenate([y, np.repeat(y_pos, factor - 1, axis=0)], axis=0)
    return X_aug, y_aug


def main():
    np.random.seed(42)

    print("=== ENNI 데이터 로드 ===")
    train_texts, y_train = load_split_texts("train")
    dev_texts,   y_dev   = load_split_texts("dev")
    test_texts,  y_test  = load_split_texts("test")

    print(f"Train: {len(train_texts)}, Dev: {len(dev_texts)}, Test: {len(test_texts)}")

    print("\n=== Vocab (sequence용) 생성 ===")
    word_to_id, id_to_word = build_vocab_seq(train_texts, min_freq=2, max_vocab_size=5000)
    vocab_size = len(word_to_id)
    print("Vocab size (seq):", vocab_size)

    max_seq_len = 256
    print("\n=== 텍스트를 정수 시퀀스로 변환 ===")
    X_train = texts_to_sequences(train_texts, word_to_id, max_seq_len=max_seq_len)
    X_dev   = texts_to_sequences(dev_texts,   word_to_id, max_seq_len=max_seq_len)
    X_test  = texts_to_sequences(test_texts,  word_to_id, max_seq_len=max_seq_len)

    print("X_train (orig):", X_train.shape, "SLI ratio:", y_train.mean())

    # ===== oversampling 적용 =====
    X_train_os, y_train_os = oversample_minority(X_train, y_train, factor=3)
    print("X_train (oversampled):", X_train_os.shape, "SLI ratio:", y_train_os.mean())

    # LSTM + Attention 모델
    model = LSTMAttnClassifier(
        vocab_size=vocab_size,
        emb_dim=64,
        hidden_dim=64,
        max_seq_len=max_seq_len,
        seed=42
    )

    lr = 0.001
    num_epochs = 50

    print("\n=== LSTM + Attention (oversampled) training start ===")
    for epoch in range(1, num_epochs + 1):
        # full-batch training on oversampled data
        y_hat_train, cache = model.forward(X_train_os)
        loss = bce_loss(y_hat_train, y_train_os)

        model.backward(cache, y_train_os)
        model.step(lr=lr)

        # dev 평가는 원래 dev set으로
        y_hat_dev, _ = model.forward(X_dev)
        train_acc = binary_accuracy(y_hat_train, y_train_os)
        dev_acc   = binary_accuracy(y_hat_dev,   y_dev)

        if epoch == 1 or epoch % 5 == 0:
            print(f"[LSTM+Attn-os] Epoch {epoch:3d} | loss={loss:.4f} "
                  f"| train_acc={train_acc:.3f} | dev_acc={dev_acc:.3f}")

    # === test 평가 ===
    y_hat_test, _ = model.forward(X_test)
    test_acc = binary_accuracy(y_hat_test, y_test)

    print("\n[LSTM+Attn-os] Final accuracy")
    print("Train acc:", binary_accuracy(y_hat_train, y_train_os))
    print("Dev   acc:", binary_accuracy(y_hat_dev,   y_dev))
    print("Test  acc:", test_acc)

    # threshold sweep
    print("\n[LSTM+Attn-os] Threshold sweep (Test set)")
    for thr in [0.50, 0.40, 0.30, 0.20]:
        tp, fp, tn, fn = confusion(y_test, y_hat_test, threshold=thr)
        precision = tp / (tp + fp + 1e-8)
        recall    = tp / (tp + fn + 1e-8)
        f1        = 2 * precision * recall / (precision + recall + 1e-8)

        print(f"thr={thr:.2f} -> "
              f"TP={tp}, FP={fp}, TN={tn}, FN={fn}, "
              f"prec={precision:.3f}, rec={recall:.3f}, f1={f1:.3f}")


if __name__ == "__main__":
    main()
