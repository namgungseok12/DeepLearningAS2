
import numpy as np
from enni_data import (
    load_split_utterances,
    build_vocab_seq,
    texts_to_sequences
)
from rnn_model import SimpleRNNClassifier, bce_loss, binary_accuracy


def main():
    np.random.seed(42)

    print("=== ENNI 발화 단위 데이터 로드 ===")
    train_texts, y_train = load_split_utterances(
        "train",
        speakers=("CHI",),
        min_tokens=2   # 단어 1개짜리 발화는 너무 짧으니 제거
    )
    dev_texts,   y_dev   = load_split_utterances(
        "dev",
        speakers=("CHI",),
        min_tokens=2
    )
    test_texts,  y_test  = load_split_utterances(
        "test",
        speakers=("CHI",),
        min_tokens=2
    )

    print(f"Train utterances: {len(train_texts)}, Dev: {len(dev_texts)}, Test: {len(test_texts)}")

    # ===== Vocab 생성 (발화 텍스트 기준) =====
    print("\n=== Vocab (utterance용) 생성 ===")
    word_to_id, id_to_word = build_vocab_seq(
        train_texts,
        min_freq=2,
        max_vocab_size=5000
    )
    vocab_size = len(word_to_id)
    print("Vocab size (utterance):", vocab_size)

    max_seq_len = 64   # 문장은 256까지 안 가도 되게 짧게
    print("\n=== 발화를 정수 시퀀스로 변환 ===")
    X_train = texts_to_sequences(train_texts, word_to_id, max_seq_len=max_seq_len)
    X_dev   = texts_to_sequences(dev_texts,   word_to_id, max_seq_len=max_seq_len)
    X_test  = texts_to_sequences(test_texts,  word_to_id, max_seq_len=max_seq_len)

    print("X_train:", X_train.shape)
    print("X_dev:  ", X_dev.shape)
    print("X_test: ", X_test.shape)

    # ===== RNN 모델 정의 =====
    model = SimpleRNNClassifier(
        vocab_size=vocab_size,
        embed_dim=64,
        hidden_size=64,
        seed=42
    )

    lr = 0.001
    num_epochs = 50

    print("\n=== Utterance-level RNN training start ===")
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
            print(f"[RNN-utt] Epoch {epoch:3d} | loss={loss:.4f} "
                  f"| train_acc={train_acc:.3f} | dev_acc={dev_acc:.3f}")

    # 최종 Test 평가 (utterance 수준)
    y_hat_test, _ = model.forward(X_test)
    test_acc = binary_accuracy(y_hat_test, y_test)

    print("\n[RNN-utt] Final accuracy (utterance level)")
    print("Train acc:", binary_accuracy(y_hat_train, y_train))
    print("Dev   acc:", binary_accuracy(y_hat_dev,   y_dev))
    print("Test  acc:", test_acc)


if __name__ == "__main__":
    main()
