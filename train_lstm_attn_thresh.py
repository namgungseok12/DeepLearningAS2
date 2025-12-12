# train_lstm_attn_thresh.py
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


def precision_recall_f1(y_true, y_prob, threshold=0.5, eps=1e-8):
    tp, fp, tn, fn = confusion(y_true, y_prob, threshold)
    precision = tp / (tp + fp + eps)
    recall    = tp / (tp + fn + eps)
    f1        = 2 * precision * recall / (precision + recall + eps)
    return precision, recall, f1, tp, fp, tn, fn


def find_best_threshold_dev(y_dev, y_hat_dev, thresholds):
    best_thr = None
    best_f1 = -1.0
    best_stats = None

    print("\n[Dev] Threshold sweep")
    for thr in thresholds:
        precision, recall, f1, tp, fp, tn, fn = precision_recall_f1(y_dev, y_hat_dev, threshold=thr)
        print(f"thr={thr:.2f} -> TP={tp}, FP={fp}, TN={tn}, FN={fn}, "
              f"prec={precision:.3f}, rec={recall:.3f}, f1={f1:.3f}")

        if f1 > best_f1:
            best_f1 = f1
            best_thr = thr
            best_stats = (precision, recall, f1, tp, fp, tn, fn)

    return best_thr, best_stats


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
    num_epochs = 500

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

    # ==========================
    # 1) 기본 threshold=0.5 결과
    # ==========================
    y_hat_test, _ = model.forward(X_test)
    base_test_acc = binary_accuracy(y_hat_test, y_test)
    base_prec, base_rec, base_f1, tp, fp, tn, fn = precision_recall_f1(y_test, y_hat_test, threshold=0.5)

    print("\n[LSTM+Attn] Baseline (thr=0.50) on Test")
    print("Test acc:", base_test_acc)
    print("TP, FP, TN, FN:", tp, fp, tn, fn)
    print("precision:", base_prec, "recall:", base_rec, "f1:", base_f1)

    # ==========================
    # 2) Dev로 최적 threshold 찾기
    # ==========================
    # Dev에서 여러 thr에 대해 SLI F1이 최대가 되는 thr 선택
    thresholds = np.linspace(0.1, 0.9, 17)  # 0.10, 0.15, ..., 0.90
    best_thr, (best_prec_dev, best_rec_dev, best_f1_dev, tp_d, fp_d, tn_d, fn_d) = \
        find_best_threshold_dev(y_dev, y_hat_dev, thresholds)

    print("\n[Dev] Best threshold")
    print(f"best_thr={best_thr:.2f} -> "
          f"TP={tp_d}, FP={fp_d}, TN={tn_d}, FN={fn_d}, "
          f"prec={best_prec_dev:.3f}, rec={best_rec_dev:.3f}, f1={best_f1_dev:.3f}")

    # ==========================
    # 3) 찾은 threshold로 Test 평가
    # ==========================
    best_prec_test, best_rec_test, best_f1_test, tp_t, fp_t, tn_t, fn_t = \
        precision_recall_f1(y_test, y_hat_test, threshold=best_thr)
    best_test_acc = (tp_t + tn_t) / len(y_test)

    print("\n[LSTM+Attn] Test with best_thr from Dev")
    print(f"threshold={best_thr:.2f}")
    print(f"TP={tp_t}, FP={fp_t}, TN={tn_t}, FN={fn_t}")
    print("Test acc:", best_test_acc)
    print("precision:", best_prec_test, "recall:", best_rec_test, "f1:", best_f1_test)


if __name__ == "__main__":
    main()
