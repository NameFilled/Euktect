"""Replay the verified historical Fig. 5d point layer and its published annotations."""

import argparse
from hashlib import sha256
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    expected = "77d46cccba013ae89a3e5fb5b33a5b4998d359d6a5fcc5bb4a55504d286f6c1f"
    if sha256(args.archive.read_bytes()).hexdigest() != expected:
        parser.error("Archived embedding layer differs from the verified file")
    with Image.open(args.archive) as image:
        layer = image.crop((232, 322, 5154, 4543))
    fig, axes = plt.subplots(figsize=(4.2, 4.45), layout="constrained")
    axes.imshow(layer, aspect="auto", interpolation="none")
    axes.set_xticks([])
    axes.set_yticks([])
    axes.set_xlabel("UMAP1")
    axes.set_ylabel("UMAP2")
    axes.set_title("Fungi phylum model embedding\ncompleteness=0.6683\nARI=0.5290", fontsize=10)
    fig.savefig(args.output)
    plt.close(fig)


if __name__ == "__main__":
    main()
