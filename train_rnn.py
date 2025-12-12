import numpy as np
from enni_data import load_split_texts, build_vocab_seq, texts_to_sequences
from rnn_model import SimpleRNNClassifier, bce_loss, binary_accuracy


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

    # -----------------------
    # RNN 모델 초기화
    # -----------------------
    model = SimpleRNNClassifier(
        vocab_size=vocab_size,
        embed_dim=64,
        hidden_size=64,
        seed=42
    )

    lr = 0.001
    num_epochs = 50

    print("\n=== RNN training start ===")
    for epoch in range(1, num_epochs + 1):
        # full-batch 학습 (데이터가 작으니까)
        y_hat_train, cache = model.forward(X_train)
        loss = bce_loss(y_hat_train, y_train)

        model.backward(cache, y_train)
        model.step(lr=lr)

        # Dev 평가
        y_hat_dev, _ = model.forward(X_dev)

        train_acc = binary_accuracy(y_hat_train, y_train)
        dev_acc   = binary_accuracy(y_hat_dev,   y_dev)

        if epoch == 1 or epoch % 5 == 0:
            print(f"[RNN] Epoch {epoch:3d} | loss={loss:.4f} "
                  f"| train_acc={train_acc:.3f} | dev_acc={dev_acc:.3f}")

    # 최종 Test 평가
    y_hat_test, _ = model.forward(X_test)
    test_acc = binary_accuracy(y_hat_test, y_test)

    print("\n[RNN] Final accuracy")
    print("Train acc:", binary_accuracy(y_hat_train, y_train))
    print("Dev   acc:", binary_accuracy(y_hat_dev,   y_dev))
    print("Test  acc:", test_acc)


if __name__ == "__main__":
    main()
