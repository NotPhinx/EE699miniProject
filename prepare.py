"""
Usage:
    python prepare_data.py path/to/openpowerlifting-YYYY-MM-DD-xxxx.csv

Writes data/train.csv, data/val.csv, data/test.csv

"""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

RAW_COLS = ["Name", "Sex", "Event", "Equipment", "Age", "BodyweightKg",
            "Best3SquatKg", "Best3BenchKg", "Best3DeadliftKg", "Place"]

FEATURES = ["squat", "bench", "bodyweight", "age", "is_male"]
TARGET = "deadlift"


def log(step, df, name_col="Name"):
    print(f"  {step:<52} {len(df):>10,} rows  {df[name_col].nunique():>9,} lifters")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv", help="path to the OpenPowerlifting bulk CSV")
    p.add_argument("--n", type=int, default=100_000, help="rows to keep after filtering")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="data")
    args = p.parse_args()

    print("Reading CSV...")
    df = pd.read_csv(args.csv, usecols=RAW_COLS, low_memory=False)

    print("\nFiltering log")
    log("All rows", df)

    # Full-power meets only
    df = df[df["Event"] == "SBD"]
    log("Event = SBD (all three lifts)", df)

    # Raw lifts only
    df = df[df["Equipment"] == "Raw"]
    log("Equipment = Raw", df)

    df = df[df["Sex"].isin(["M", "F"])]
    log("Sex = M or F", df)

    # drop disqualifications.
    df = df[~df["Place"].astype(str).isin(["DQ", "DD"])]
    log("Not disqualified", df)

    # Best3 < 0 means all three attempts failed; NaN means not recorded.
    # (x > 0) is False for NaN, so this drops both
    for c in ["Best3SquatKg", "Best3BenchKg", "Best3DeadliftKg"]:
        df = df[df[c] > 0]
    log("Successful squat, bench and deadlift", df)

    df = df.dropna(subset=["Age", "BodyweightKg"])
    log("Age and bodyweight recorded", df)

    df = df[df["Age"].between(14, 80) & df["BodyweightKg"].between(40, 200)]
    log("Age 14-80, bodyweight 40-200 kg", df)

    # Remove data-entry errors already in the data, so the 0% condition is truly
    # clean
    ratio = df["Best3DeadliftKg"] / df["Best3SquatKg"]
    df = df[ratio.between(0.6, 1.8)]
    log("Deadlift/squat ratio 0.6-1.8 (existing errors)", df)

    if len(df) > args.n:
        df = df.sample(n=args.n, random_state=args.seed)
    log(f"Random sample (target {args.n:,})", df)

    df = pd.DataFrame({
        "lifter": df["Name"],
        "squat": df["Best3SquatKg"],
        "bench": df["Best3BenchKg"],
        "bodyweight": df["BodyweightKg"],
        "age": df["Age"],
        "is_male": (df["Sex"] == "M").astype(int),
        "deadlift": df["Best3DeadliftKg"],
    }).reset_index(drop=True)

    # split by lifter: the same person appears at many meets, and having them in
    # both train and test would leak answers
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=args.seed)
    trainval_idx, test_idx = next(gss.split(df, groups=df["lifter"]))
    trainval, test = df.iloc[trainval_idx], df.iloc[test_idx]

    gss = GroupShuffleSplit(n_splits=1, test_size=0.2 / 0.85, random_state=args.seed)
    train_idx, val_idx = next(gss.split(trainval, groups=trainval["lifter"]))
    train, val = trainval.iloc[train_idx], trainval.iloc[val_idx]

    #no lifter appears in more than one split
    s_tr, s_va, s_te = set(train["lifter"]), set(val["lifter"]), set(test["lifter"])
    assert not (s_tr & s_va) and not (s_tr & s_te) and not (s_va & s_te), "lifter leak!"

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    for name, part in [("train", train), ("val", val), ("test", test)]:
        part.to_csv(out / f"{name}.csv", index=False)

    print("\nSplit (by lifter, no overlap)")
    for name, part in [("train", train), ("val", val), ("test", test)]:
        print(f"  {name:<6} {len(part):>8,} rows  {part['lifter'].nunique():>8,} lifters")

    print("\nTraining-set summary (kg / years)")
    print(train[FEATURES + [TARGET]].describe().round(1).to_string())
    print(f"\nSaved to {out.resolve()}/")


if __name__ == "__main__":
    main()