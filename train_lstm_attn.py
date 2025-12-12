# train_lstm_attn.py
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

    print("X_train:", X_train.shape)
    print("X_dev:  ", X_dev.shape)
    print("X_test: ", X_test.shape)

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

    print("\n=== LSTM + Attention training start ===")
    for epoch in range(1, num_epochs + 1):
        # full-batch training
        y_hat_train, cache = model.forward(X_train)
        loss = bce_loss(y_hat_train, y_train)

        model.backward(cache, y_train)
        model.step(lr=lr)

        # dev 평가
        y_hat_dev, _ = model.forward(X_dev)
        train_acc = binary_accuracy(y_hat_train, y_train)
        dev_acc   = binary_accuracy(y_hat_dev,   y_dev)

        if epoch == 1 or epoch % 5 == 0:
            print(f"[LSTM+Attn] Epoch {epoch:3d} | loss={loss:.4f} "
                  f"| train_acc={train_acc:.3f} | dev_acc={dev_acc:.3f}")

    # test 평가
    y_hat_test, _ = model.forward(X_test)
    test_acc = binary_accuracy(y_hat_test, y_test)

    print("\n[LSTM+Attn] Final accuracy")
    print("Train acc:", binary_accuracy(y_hat_train, y_train))
    print("Dev   acc:", binary_accuracy(y_hat_dev,   y_dev))
    print("Test  acc:", test_acc)

    # 혼동행렬 + F1
    tp, fp, tn, fn = confusion(y_test, y_hat_test)
    precision = tp / (tp + fp + 1e-8)
    recall    = tp / (tp + fn + 1e-8)
    f1        = 2 * precision * recall / (precision + recall + 1e-8)

    print("TP, FP, TN, FN:", tp, fp, tn, fn)
    print("precision:", precision, "recall:", recall, "f1:", f1)


if __name__ == "__main__":
    main()
