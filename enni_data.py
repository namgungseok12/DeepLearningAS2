# enni_data.py
# -*- coding: utf-8 -*-

import csv
import os
import re
from pathlib import Path
import numpy as np
import pandas as pd

from utils import extract_utterances  # ssuai/slp 레포에 이미 있음


# --------------------------
# 텍스트 전처리 & 토크나이저
# --------------------------

def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)   # 알파벳/숫자/공백만 남기기
    text = re.sub(r"\s+", " ", text).strip()   # 다중 공백 정리
    return text


def tokenize(text: str):
    if not text:
        return []
    return text.split(" ")


# --------------------------
# ENNI csv 로더
# --------------------------

def load_split_texts(split_name: str):
    """
    ENNI_train/dev/test.csv 를 읽어서
    (texts, labels) 반환
    labels: TD=0, SLI=1
    """
    csv_path = Path(f"ENNI_{split_name}.csv")
    texts = []
    labels = []

    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            filename = row["filename"]
            group = row["group"]  # "TD" or "SLI"

            utterances = extract_utterances(filename, ["CHI"])
            child_sents = [u.clean_text for u in utterances if u.clean_text.strip()]
            full_text = " ".join(child_sents)

            texts.append(full_text)
            labels.append(1 if group == "SLI" else 0)

    labels = np.array(labels, dtype=np.float32)
    return texts, labels


# --------------------------
# Vocab & BoW
# --------------------------

def build_vocab(texts, min_freq=2, max_vocab_size=5000):
    """
    train 텍스트에서 단어 빈도를 세고 vocab 생성
    """
    freq = {}
    for text in texts:
        tokens = tokenize(clean_text(text))
        for w in tokens:
            if not w:
                continue
            freq[w] = freq.get(w, 0) + 1

    # min_freq 이상만, 빈도 순 정렬
    items = [(w, c) for w, c in freq.items() if c >= min_freq]
    items.sort(key=lambda x: x[1], reverse=True)

    if max_vocab_size is not None:
        items = items[:max_vocab_size]

    word_to_id = {}
    id_to_word = []

    # 0: <unk>
    word_to_id["<unk>"] = 0
    id_to_word.append("<unk>")

    idx = 1
    for w, _ in items:
        word_to_id[w] = idx
        id_to_word.append(w)
        idx += 1

    return word_to_id, id_to_word


def texts_to_bow(texts, word_to_id):
    """
    텍스트 리스트를 Bag-of-Words 행렬로 변환
    X shape: (N, V)
    """
    N = len(texts)
    V = len(word_to_id)
    X = np.zeros((N, V), dtype=np.float32)

    for i, text in enumerate(texts):
        tokens = tokenize(clean_text(text))
        for w in tokens:
            if not w:
                continue
            j = word_to_id.get(w, 0)  # 모르는 단어는 <unk>
            X[i, j] += 1.0

        # L2 정규화 (길이 보정, 선택 사항이지만 그대로 둠)
        norm = np.linalg.norm(X[i])
        if norm > 0:
            X[i] /= norm

    return X

# --------------------------
# 시퀀스용 vocab (pad 포함)
# --------------------------

def build_vocab_seq(texts, min_freq=2, max_vocab_size=5000):
    """
    RNN/시퀀스용 vocab 생성.
    0: <pad>, 1: <unk>
    """
    freq = {}

    for text in texts:
        tokens = tokenize(clean_text(text))  # << 여기 그냥 직접 호출
        for w in tokens:
            if not w:
                continue
            freq[w] = freq.get(w, 0) + 1

    items = [(w, c) for w, c in freq.items() if c >= min_freq]
    items.sort(key=lambda x: x[1], reverse=True)

    if max_vocab_size is not None:
        items = items[:max_vocab_size]

    word_to_id = {}
    id_to_word = []

    # 0: <pad>, 1: <unk>
    word_to_id["<pad>"] = 0
    id_to_word.append("<pad>")
    word_to_id["<unk>"] = 1
    id_to_word.append("<unk>")

    idx = 2
    for w, _ in items:
        word_to_id[w] = idx
        id_to_word.append(w)
        idx += 1

    return word_to_id, id_to_word


def texts_to_sequences(texts, word_to_id, max_seq_len=256):
    """
    텍스트 리스트 -> 정수 시퀀스 (패딩 포함)
    X_ids shape: (N, T)
    pad = 0, unk = 1 (build_vocab_seq 기준)
    """
    pad_id = word_to_id.get("<pad>", 0)
    unk_id = word_to_id.get("<unk>", 1)

    N = len(texts)
    T = max_seq_len
    X_ids = np.full((N, T), pad_id, dtype=np.int64)

    for i, text in enumerate(texts):
        tokens = tokenize(clean_text(text))  # << 여기도 직접 호출
        ids = [word_to_id.get(w, unk_id) for w in tokens]
        ids = ids[:T]
        X_ids[i, :len(ids)] = ids

    return X_ids


def load_split_utterances(split,
                          csv_prefix="ENNI",
                          split_dir="split",
                          speakers=("CHI",),
                          min_tokens=1,
                          base_dir="."):
    """
    문장(발화) 단위 로더.
    - split: "train" / "dev" / "test"
    - speakers: 추출할 화자 (기본: CHI)
    - min_tokens: 너무 짧은 발화는 버리기 위한 최소 토큰 수
    - 반환: (texts, labels)
      * texts: 각 발화의 clean_text 문자열 리스트
      * labels: 각 발화에 대한 0/1 레이블 (TD=0, SLI=1)
    """
    csv_path = os.path.join(base_dir, split_dir, f"{csv_prefix}_{split}.csv")
    df = pd.read_csv(csv_path)

    texts = []
    labels = []

    for _, row in df.iterrows():
        group = row["group"]           # "SLI" or "TD"
        filename = row["filename"]     # 예: ENNI/SLI/A/413.cha

        label = 1.0 if group == "SLI" else 0.0

        cha_path = os.path.join(base_dir, filename)
        # CHI 발화만 뽑기
        utts = extract_utterances(cha_path, list(speakers))

        for utt in utts:
            text = (utt.clean_text or "").strip()
            if not text:
                continue
            # 토큰 수 기준으로 너무 짧은 발화 제거 (옵션)
            if len(text.split()) < min_tokens:
                continue

            texts.append(text)
            labels.append(label)

    if len(texts) == 0:
        print(f"[WARN] load_split_utterances('{split}') -> no utterances found")

    return texts, np.array(labels, dtype=np.float32)
