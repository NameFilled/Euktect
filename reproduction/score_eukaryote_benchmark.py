"""Score one published benchmark FASTA/manifest and one Euktect prediction CSV."""

import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
from statistics import mean, stdev


GROUPS = {f"G{i:02}" for i in range(1, 6)}
CLASSES = {"Eukaryote", "Bacteria", "Archaea", "Virus"}


def evaluate(manifest, predictions):
    truth = {}
    balance = Counter()
    cells = set()
    with manifest.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            key = row["fragment_id"]
            group, label = row["group"], row["label"]
            if key in truth or group not in GROUPS or label not in CLASSES:
                raise ValueError(f"Invalid manifest row: {key}")
            truth[key] = (group, label == "Eukaryote")
            cells.add((row["dataset"], row["length"]))
            balance[group, label] += 1
    if len(cells) != 1 or balance != {(g, c): 1000 for g in GROUPS for c in CLASSES}:
        raise ValueError("Expected one full Figshare benchmark cell, 1,000 records per group and class")
    counts = defaultdict(Counter)
    with predictions.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            key = row["sequence_id"]
            if key not in truth or row["predict_label"] not in {"0", "1", "2", "3"}:
                raise ValueError(f"Unexpected or duplicate prediction: {key}")
            group, positive = truth.pop(key)
            called = row["predict_label"] == "0"
            counts[group][("TP" if called else "FN") if positive else ("FP" if called else "TN")] += 1
    if truth:
        raise ValueError(f"Missing predictions for {len(truth)} fragments")
    result = []
    for group in sorted(GROUPS):
        c = counts[group]
        f1 = 2 * c["TP"] / (2 * c["TP"] + c["FP"] + c["FN"])
        result.append({"group": group, **{k: c[k] for k in ("TP", "FP", "FN", "TN")}, "F1": f1})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    results = evaluate(args.manifest, args.predictions)
    with args.output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    values = [row["F1"] for row in results]
    print(f"Mean F1 {mean(values):.6f}, sample SD {stdev(values):.6f}")


if __name__ == "__main__":
    main()
