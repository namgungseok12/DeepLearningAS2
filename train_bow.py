
import numpy as np
from enni_data import load_split_texts, build_vocab, texts_to_bow
from bow_models import (
    train_logistic_regression,
    train_mlp,
    mlp_predict_proba,
    sigmoid,
    binary_accuracy,
)


def main():
    np.random.seed(42)

    print("=== ENNI 데이터 로드 ===")
    train_texts, y_train = load_split_texts("train")
    dev_texts,   y_dev   = load_split_texts("dev")
    test_texts,  y_test  = load_split_texts("test")

    print(f"Train: {len(train_texts)}, Dev: {len(dev_texts)}, Test: {len(test_texts)}")

    print("\n=== Vocab 생성 ===")
    word_to_id, id_to_word = build_vocab(train_texts, min_freq=2, max_vocab_size=5000)
    V = len(word_to_id)
    print("Vocab size:", V)

    print("\n=== BoW 벡터화 ===")
    X_train = texts_to_bow(train_texts, word_to_id)
    X_dev   = texts_to_bow(dev_texts,   word_to_id)
    X_test  = texts_to_bow(test_texts,  word_to_id)

    print("X_train:", X_train.shape)
    print("X_dev:  ", X_dev.shape)
    print("X_test: ", X_test.shape)

    # -----------------------
    # 1) Logistic Regression
    # -----------------------
    print("\n======================")
    print(" LogReg training start")
    print("======================")
    W, b = train_logistic_regression(
        X_train, y_train, X_dev, y_dev,
        lr=0.1, reg_lambda=1e-4, num_epochs=300
    )

    y_hat_train = sigmoid(X_train.dot(W) + b)
    y_hat_dev   = sigmoid(X_dev.dot(W) + b)
    y_hat_test  = sigmoid(X_test.dot(W) + b)

    print("\n[LogReg] Final accuracy")
    print("Train acc:", binary_accuracy(y_hat_train, y_train))
    print("Dev   acc:", binary_accuracy(y_hat_dev,   y_dev))
    print("Test  acc:", binary_accuracy(y_hat_test,  y_test))

    # -----------------------
    # 2) MLP
    # -----------------------
    print("\n======================")
    print(" MLP training start")
    print("======================")
    mlp_params = train_mlp(
        X_train, y_train, X_dev, y_dev,
        hidden_size=64, lr=0.01, reg_lambda=1e-4, num_epochs=300
    )

    y_hat_train_mlp = mlp_predict_proba(X_train, mlp_params)
    y_hat_dev_mlp   = mlp_predict_proba(X_dev,   mlp_params)
    y_hat_test_mlp  = mlp_predict_proba(X_test,  mlp_params)

    print("\n[MLP] Final accuracy")
    print("Train acc:", binary_accuracy(y_hat_train_mlp, y_train))
    print("Dev   acc:", binary_accuracy(y_hat_dev_mlp,   y_dev))
    print("Test  acc:", binary_accuracy(y_hat_test_mlp,  y_test))


if __name__ == "__main__":
    main()
