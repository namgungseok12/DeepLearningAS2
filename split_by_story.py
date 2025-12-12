# split_by_story.py
import os
import argparse
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

def group_split(df, group_col, test_size, seed):
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    idx_train, idx_test = next(gss.split(df, groups=df[group_col]))
    return df.iloc[idx_train].reset_index(drop=True), df.iloc[idx_test].reset_index(drop=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", required=True, help="input csv (must include story_id)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--text_col", default="text")
    ap.add_argument("--label_col", default="label")
    ap.add_argument("--group_col", default="story_id")
    ap.add_argument("--valid_ratio", type=float, default=0.1)
    ap.add_argument("--test_ratio", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    df = pd.read_csv(args.in_csv)

    needed = {args.text_col, args.label_col, args.group_col}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}. CSV columns={list(df.columns)}")

    # 1) test split (by story)
    trainval, test = group_split(df, args.group_col, test_size=args.test_ratio, seed=args.seed)

    # 2) valid split (by story) from remaining
    # valid_ratio is ratio of 전체가 아니라 trainval에서의 비율로 재계산
    valid_size_in_trainval = args.valid_ratio / (1.0 - args.test_ratio)
    train, valid = group_split(trainval, args.group_col, test_size=valid_size_in_trainval, seed=args.seed)

    # sanity: group overlap check
    tr_g = set(train[args.group_col].unique())
    va_g = set(valid[args.group_col].unique())
    te_g = set(test[args.group_col].unique())
    assert tr_g.isdisjoint(va_g) and tr_g.isdisjoint(te_g) and va_g.isdisjoint(te_g), "Story leakage detected!"

    train.to_csv(os.path.join(args.out_dir, "train.csv"), index=False)
    valid.to_csv(os.path.join(args.out_dir, "valid.csv"), index=False)
    test.to_csv(os.path.join(args.out_dir, "test.csv"), index=False)

    def stat(name, d):
        return (name, len(d), d[args.group_col].nunique())

    print("Saved:")
    print(stat("train", train))
    print(stat("valid", valid))
    print(stat("test ", test))

if __name__ == "__main__":
    main()
