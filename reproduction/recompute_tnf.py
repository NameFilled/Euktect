"""Recompute Fig. 5c clustering and UMAP from frozen 4-mer features or the notebook cohort."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, completeness_score
from threadpoolctl import threadpool_limits
from umap import UMAP


INPUT_SHA256 = "658478594315c0e8768263e7e02a385a5648715812a72775adddd22f8ad1fc45"
WORDS = tuple("".join(window) for window in product("ACGT", repeat=4))


def features_from_cohort(path):
    if sha256(path.read_bytes()).hexdigest() != INPUT_SHA256:
        raise ValueError("Notebook cohort SHA-256 does not match the revised figure input")
    with path.open(newline="", encoding="utf-8") as stream:
        records = list(csv.DictReader(stream))
    rows = []
    for record in records:
        seq = record["sequence"]
        if len(seq) != 1000:
            raise ValueError("Expected 1000 bp sequences")
        counts = Counter(seq[i:i + 4] for i in range(len(seq) - 3))
        vector = [counts[word] for word in WORDS]
        total = sum(vector)
        rows.append([value / total if total else 0.0 for value in vector])
    return np.array(rows), np.array([row["true_label"] for row in records])


def recompute(matrix, labels, receipt):
    if matrix.shape != (1000, 256) or len(labels) != 1000 or set(Counter(labels).values()) != {100}:
        raise ValueError("Expected 1,000 rows of 256 features and ten evenly represented labels")
    sums = matrix.sum(axis=1)
    if not np.all(np.isfinite(matrix) & (matrix >= 0)) or not np.all((sums == 0) | np.isclose(sums, 1)):
        raise ValueError("Expected finite normalized 4-mer features")
    with threadpool_limits(limits=1):
        clusters = KMeans(**receipt["kmeans"]).fit_predict(matrix)
        positions = UMAP(**receipt["umap"]).fit_transform(matrix)
    if positions.shape != (1000, 2) or not np.isfinite(positions).all():
        raise ValueError("Unexpected UMAP result")
    return clusters, positions, {"completeness": completeness_score(labels, clusters),
                                 "adjusted_rand_index": adjusted_rand_score(labels, clusters)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for results")
    parser.add_argument("--cohort", type=Path, help="Optional exact archived notebook CSV")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output directory already exists")
    inputs = Path(__file__).resolve().parent / "inputs/tnf_4mer"
    receipt = json.loads((inputs / "receipt.json").read_text())
    if args.cohort:
        matrix, labels = features_from_cohort(args.cohort)
    else:
        with np.load(inputs / "four_mer_features.npz", allow_pickle=False) as data:
            matrix, labels = data["features"], data["labels"]
    clusters, positions, scores = recompute(matrix, labels, receipt)
    args.output.mkdir()
    points = args.output / "Fig5c_points.csv"
    with points.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("input_row_1_based", "true_label", "kmeans_cluster", "umap1", "umap2"))
        writer.writerows((i, label, cluster, *xy) for i, (label, cluster, xy) in
                         enumerate(zip(labels, clusters, positions, strict=True), start=1))
    (args.output / "receipt.json").write_text(json.dumps({
        "samples": len(labels),
        "metrics_on_same_cohort": {"4": scores},
        "outputs_sha256": {points.name: sha256(points.read_bytes()).hexdigest()},
    }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(scores))


if __name__ == "__main__":
    main()
