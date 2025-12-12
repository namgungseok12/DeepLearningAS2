import numpy as np
from enni_data import load_split_texts, build_vocab_seq, texts_to_sequences
from transformer_model import SelfAttentionClassifier, bce_loss, binary_accuracy


def confusion(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(np.float32)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    return tp, fp, tn, fn


def weighted_bce_loss(y_hat, y_true, sample_weight, eps=1e-8):
    base = -(y_true * np.log(y_hat + eps) +
             (1 - y_true) * np.log(1 - y_hat + eps))   # (N,)
    return np.mean(sample_weight * base)


def main():
    np.random.seed(42)

    print("=== ENNI 데이터 로드 ===")
    train_texts, y_train = load_split_texts("train")
    dev_texts,   y_dev   = load_split_texts("dev")
    test_texts,  y_test  = load_split_texts("test")

    print(f"Train: {len(train_texts)}, Dev: {len(dev_texts)}, Test: {len(test_texts)}")

    # SLI에 더 큰 가중치를 주기 (weighted BCE)
    pos_ratio = y_train.mean()         # SLI 비율 ≈ 0.1886
    neg_ratio = 1.0 - pos_ratio        # TD  비율 ≈ 0.8114

    w_pos = neg_ratio                  # SLI 쪽 가중치 ~0.81
    w_neg = pos_ratio                  # TD  쪽 가중치 ~0.19

    print("w_pos (SLI):", w_pos, "w_neg (TD):", w_neg)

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

    # Transformer-style Self-Attention 모델
    model = SelfAttentionClassifier(
        vocab_size=vocab_size,
        d_model=64,
        max_seq_len=max_seq_len,
        seed=42
    )

    lr = 0.001
    num_epochs = 50

    print("\n=== Transformer-style Self-Attention (weighted) training start ===")
    for epoch in range(1, num_epochs + 1):
        # forward (train)
        y_hat_train, cache = model.forward(X_train)

        # 클래스별 가중치 적용 (SLI=1 -> w_pos, TD=0 -> w_neg)
        sample_weight = np.where(y_train == 1, w_pos, w_neg).astype(np.float32)

        # weighted BCE loss
        loss = weighted_bce_loss(y_hat_train, y_train, sample_weight)

        # backward + update
        model.backward(cache, y_train, sample_weight=sample_weight)
        model.step(lr=lr)

        # dev 성능 모니터링
        y_hat_dev, _ = model.forward(X_dev)
        train_acc = binary_accuracy(y_hat_train, y_train)
        dev_acc   = binary_accuracy(y_hat_dev,   y_dev)

        if epoch == 1 or epoch % 5 == 0:
            print(f"[SA-w] Epoch {epoch:3d} | loss={loss:.4f} "
                  f"| train_acc={train_acc:.3f} | dev_acc={dev_acc:.3f}")

    # Test 평가
    y_hat_test, _ = model.forward(X_test)
    test_acc = binary_accuracy(y_hat_test, y_test)

    print("\n[SA-w] Final accuracy")
    print("Train acc:", binary_accuracy(y_hat_train, y_train))
    print("Dev   acc:", binary_accuracy(y_hat_dev,   y_dev))
    print("Test  acc:", test_acc)

    tp, fp, tn, fn = confusion(y_test, y_hat_test)
    precision = tp / (tp + fp + 1e-8)
    recall    = tp / (tp + fn + 1e-8)
    f1        = 2 * precision * recall / (precision + recall + 1e-8)

    print("TP, FP, TN, FN:", tp, fp, tn, fn)
    print("precision:", precision, "recall:", recall, "f1:", f1)


if __name__ == "__main__":
    main()
