"""Redraw the historical Extended Data Fig. 2 and cross-check the paper's geometry."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


BAR_COLORS = {"euk": "#94221F", "bac": "#F2B342"}
ERROR_COLORS = {"euk": "#155289", "bac": "#335A30"}
NUMERIC_FIELDS = ("euk_mean", "bac_mean", "total_stack_mean", "euk_se", "bac_se")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load_points(input_dir):
    receipt = json.loads((input_dir / "receipt.json").read_text())
    table = input_dir / "plot_points.csv"
    if digest(table) != receipt["summary_sha256"]:
        raise ValueError("Plot point file differs from the input receipt")
    with table.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if ([row["ratio"] for row in rows] != [f"1:{i}" for i in range(1, 6)]
            or any(int(row["n"]) != 10 for row in rows)):
        raise ValueError("Expected the published ratios and ten repeats per ratio")
    data = {field: np.array([float(row[field]) for row in rows]) for field in NUMERIC_FIELDS}
    if (any(np.any(~np.isfinite(values) | (values < 0)) for values in data.values())
            or not np.allclose(data["euk_mean"] + data["bac_mean"], data["total_stack_mean"],
                               atol=1e-9, rtol=0)):
        raise ValueError("Invalid bar means or standard errors")
    return [row["ratio"] for row in rows], data


def islands(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def check_paper(paper, temp, data):
    prefix = temp / "paper"
    subprocess.run(["pdfimages", "-f", "28", "-l", "28", "-png", paper, prefix], check=True)
    with Image.open(temp / "paper-000.png") as rgb, Image.open(temp / "paper-001.png") as alpha:
        if rgb.size != (3456, 3456) or rgb.mode != "RGB" or alpha.size != rgb.size or alpha.mode != "L":
            raise ValueError("Expected the figure RGB image and mask on bioRxiv v1 page 28")
        image = np.asarray(rgb, dtype=np.int16)
        visible = np.asarray(alpha) > 150

    def color(hexcode, tolerance):
        expected = np.array([int(hexcode[i:i + 2], 16) for i in (1, 3, 5)])
        return visible & (np.max(np.abs(image - expected), axis=2) < tolerance)

    red = color(BAR_COLORS["euk"], 30)
    yellow = color(BAR_COLORS["bac"], 36)
    errors = {part: color(colour, 40) for part, colour in ERROR_COLORS.items()}
    # x=925 crosses the ticks just left of the vertical axis, excluding the labels.
    ticks = islands((visible & (image.max(axis=2) < 80))[:, 925])
    if len(ticks) != 9:
        raise ValueError("Could not identify all nine publication y-axis ticks")
    slope, origin = np.polyfit(np.arange(40000, -1, -5000), ticks.mean(axis=1) - 0.5, 1)
    bar_spans = islands(red[2246])
    if len(bar_spans) != 5:
        raise ValueError("Could not identify all five publication bars")

    top_deltas = []
    cap_deltas = []
    merged = []
    for i, (left, right) in enumerate(bar_spans):
        center = (left + right) // 2
        # Measure the left interior of each bar, away from its error lines and the legend.
        lo, hi = left + 35, center - 25
        for mask, value in ((red, data["euk_mean"][i]), (yellow, data["total_stack_mean"][i])):
            tops = np.flatnonzero(mask[950:, lo:hi].sum(axis=1) > (hi - lo) * 0.68)
            if not len(tops):
                raise ValueError(f"Missing stacked color in bar {i + 1}")
            top_deltas.append(abs(tops[0] + 950 - 0.5 - (origin + slope * value)))

        for part, column in (("euk", "euk_mean"), ("bac", "total_stack_mean")):
            value, se = data[column][i], data[f"{part}_se"][i]
            endpoints = origin + slope * np.array([value + se, value - se])
            if abs(endpoints[1] - endpoints[0]) < 3:
                endpoints = np.array([endpoints.mean()])
                merged.append({"ratio": f"1:{i + 1}", "component": part})
            counts = errors[part][:, center - 36:center + 36].sum(axis=1)
            for endpoint in endpoints:
                pixels = np.arange(round(endpoint) - 8, round(endpoint) + 9)
                weights = np.maximum(counts[pixels].astype(int) - 18, 0)
                if not weights.sum():
                    raise ValueError(f"Missing error cap in bar {i + 1} for {part}")
                cap_deltas.append(abs(np.average(pixels, weights=weights) - endpoint))

    if max(top_deltas) > 2 or max(cap_deltas) > 4:
        raise ValueError("Recovered plot points do not fit the published chart")
    return {
        "paper_pdf_sha256": digest(paper), "paper_page_1_based": 28, "y_tick_count": len(ticks),
        "pixels_per_count": abs(slope), "tested_bar_tops": len(top_deltas),
        "tested_error_cap_positions": len(cap_deltas),
        "visually_merged_error_caps": merged,
        "max_bar_top_residual_px": float(max(top_deltas)),
        "max_error_cap_residual_px": float(max(cap_deltas)),
    }


def render(ratios, data, output):
    fig, ax = plt.subplots(figsize=(6.1, 5.8), layout="constrained")
    ax.bar(ratios, data["euk_mean"], color=BAR_COLORS["euk"], label="Eukaryotic sequences")
    ax.bar(ratios, data["bac_mean"], bottom=data["euk_mean"], color=BAR_COLORS["bac"],
           label="Bacterial sequences")
    for part, column in (("euk", "euk_mean"), ("bac", "total_stack_mean")):
        ax.errorbar(ratios, data[column], yerr=data[f"{part}_se"], fmt="none",
                    color=ERROR_COLORS[part], capsize=4, linewidth=1.1)
    ax.set_ylim(0, 42700)
    ax.set_yticks(np.arange(0, 40001, 5000))
    ax.set_xlabel("Simulated contig ratio (eukaryotic:bacterial)")
    ax.set_ylabel("Sequences in recovered eukaryotic MAGs (mean and SE)")
    ax.set_title("Eukaryotic MAG construction simulation")
    ax.legend(loc="upper left", frameon=False)
    fig.savefig(output, format="pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Output directory from restore_plot_inputs.py")
    parser.add_argument("output", type=Path, help="New output directory")
    parser.add_argument("--paper", type=Path, help="Optional Euktect bioRxiv v1 PDF for geometric checks")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")

    ratios, data = load_points(args.input)
    replay = {}
    if args.paper:
        with TemporaryDirectory(dir=args.output.parent) as tmp:
            replay = check_paper(args.paper, Path(tmp), data)
    args.output.mkdir()
    pdf = args.output / "SupplementaryFig3.pdf"
    render(ratios, data, pdf)
    (args.output / "receipt.json").write_text(json.dumps({
        "scope": "Replot archived binning simulation summaries",
        "input_receipt_sha256": digest(args.input / "receipt.json"),
        "plot_points_sha256": digest(args.input / "plot_points.csv"),
        "renderer_sha256": digest(Path(__file__)),
        "output_pdf_sha256": digest(pdf),
        **replay,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
