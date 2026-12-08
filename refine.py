"""Refine a MAG using the Euktect FASTA prediction CSV and EukCC."""

import argparse
import csv
from decimal import Decimal, InvalidOperation, localcontext
from pathlib import Path
import re
import shutil
import subprocess

from euktect.fasta import fasta_records
from euktect.refinement_search import ARCHIVED_FAST_PRECISION, ARCHIVED_FAST_SEARCH, PUBLIC_SEARCH, search


UNSCORED = {
    1: ("no_placement_markers", r"No placement marker genes found for [^/]+\."),
    204: ("no_predicted_proteins", r"Metaeuk produced empty fasta\."),
}


def number(value, upper=None):
    result = Decimal(value)
    if not result.is_finite() or result < 0 or (upper is not None and result > upper):
        raise ValueError(f"Invalid nonnegative numeric value: {value}")
    return result


def read_probabilities(path):
    probabilities = {}
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"sequence_id", "label_0_probability"} <= set(reader.fieldnames or ()):
            raise ValueError("CSV must contain sequence_id and label_0_probability")
        for row in reader:
            identifier = row["sequence_id"]
            if not identifier or identifier in probabilities:
                raise ValueError(f"Missing or duplicate probability ID: {identifier!r}")
            probabilities[identifier] = number(row["label_0_probability"], upper=1)
    if not probabilities:
        raise ValueError("No scored contigs in probability CSV")
    return probabilities


def eukcc_quality(args, version, point_dir, selected_fasta):
    out = point_dir / "eukcc"
    command = [args.eukcc, "single", "--out", str(out), "--threads", str(args.threads),
               str(selected_fasta), "--db", str(args.eukcc_db)]
    log = point_dir / "process.log"
    with log.open("w", encoding="utf-8") as stream:
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=False)
    quality_file = out / "eukcc.csv"
    if result.returncode:
        known = UNSCORED.get(result.returncode)
        eukcc_log = out / "eukcc.log"
        if version == "EukCC version 2.1.2" and known and not quality_file.exists() and eukcc_log.is_file():
            lines = eukcc_log.read_text(errors="replace").rstrip().splitlines()
            if lines and re.fullmatch(r"\d{2}-\d{2}-\d{4} \d{2}:\d{2}:\d{2}:\s+" + known[1], lines[-1]):
                return {"outcome": known[0]}
        raise RuntimeError(f"EukCC exited {result.returncode}; see {log}")
    with quality_file.open(encoding="utf-8", newline="") as stream:
        row, = csv.DictReader(stream, delimiter="\t")
    return {"outcome": "scored", "completeness": str(number(row["completeness"], upper=100) / 100),
            "contamination": str(number(row["contamination"]) / 100)}


def refine(args):
    probabilities = read_probabilities(args.prob_file)
    contigs = dict(fasta_records(args.fasta))
    missing = probabilities.keys() - contigs.keys()
    if missing:
        raise ValueError(f"Prediction IDs absent from FASTA, for example {min(missing)!r}")
    version_result = subprocess.run([args.eukcc, "--version"], check=True, capture_output=True,
                                    text=True, timeout=15)
    version = version_result.stdout.strip() or version_result.stderr.strip()
    run = args.workdir / "runs" / args.fasta.stem
    run.mkdir(parents=True, exist_ok=False)
    measured = {}

    def measure(threshold):
        selected = tuple(key for key in contigs if key in probabilities
                         and (not threshold or probabilities[key] > threshold))
        if not selected:
            return {"outcome": "empty_selection", "selected_records": 0}
        if selected not in measured:
            point = run / format(threshold, "f")
            point.mkdir()
            fasta = point / "selected.fasta"
            with fasta.open("wb") as stream:
                for key in selected:
                    stream.write(b">" + key.encode() + b"\n" + contigs[key] + b"\n")
            measured[selected] = {**eukcc_quality(args, version, point, fasta),
                                  "selected_fasta": str(fasta), "selected_records": len(selected)}
        return measured[selected]

    policy = ARCHIVED_FAST_SEARCH if args.archived_search else PUBLIC_SEARCH
    with localcontext() as context:
        context.prec = 60
        result = search(args.input_MAG_quality, args.precision, measure, policy)
    fields = ("threshold", "completeness", "contamination", "goal", "outcome", "selected_records")
    reports = args.workdir / "report"
    reports.mkdir(exist_ok=True)
    report = reports / f"{args.fasta.stem}_threshold_completeness_contamination.csv"
    with report.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(result["visits"])

    selected = result["selected"]
    if selected:
        output = args.workdir / "refined_result" / args.fasta.stem
        output.mkdir(parents=True, exist_ok=False)
        name = f"refined_{args.fasta.stem}_{selected['goal']}_thd{selected['threshold']}.fa"
        shutil.copyfile(selected["selected_fasta"], output / name)
        print(output / name)
    else:
        print("No passing quality point was observed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fasta", required=True, type=Path)
    parser.add_argument("--prob_file", "--prob-file", required=True, type=Path)
    parser.add_argument("--workdir", required=True, type=lambda path: Path(path).resolve())
    parser.add_argument("--eukcc_db", "--eukcc-db", required=True, type=lambda path: Path(path).resolve())
    parser.add_argument("--input_MAG_quality", "--input-mag-quality", choices=("LQ", "MQ"), default="LQ")
    parser.add_argument("--eukcc", default="eukcc", help="EukCC executable on PATH or explicit path")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--precision", type=Decimal, default=Decimal("1e-16"))
    parser.add_argument("--archived-search", action="store_true",
                        help="Use the Fig. 3 historical first-passing search")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if (not args.precision.is_finite() or not ARCHIVED_FAST_PRECISION <= args.precision < 1
            or (args.archived_search and args.precision != ARCHIVED_FAST_PRECISION)):
        parser.error("Precision must be within [1e-16, 1); --archived-search requires 1e-16")
    if not args.eukcc_db.exists():
        parser.error("--eukcc-db must exist")
    try:
        refine(args)
    except (OSError, ValueError, InvalidOperation, KeyError, TypeError, RuntimeError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"Euktect refinement failed: {exc}\n")


if __name__ == "__main__":
    main()
