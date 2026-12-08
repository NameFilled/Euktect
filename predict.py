"""Predict Euktect classes from FASTA and write a refinement-compatible CSV."""

import argparse
from collections import Counter
import csv
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import torch

from euktect.contig_policy import ARCHIVED_MQ_POLICY, CLASSES, contig_probabilities, contig_windows
from euktect.fasta import fasta_records
from euktect.models import bundle_model, load_config, load_model


BASES = bytes.maketrans(b"ACGT", bytes((7, 8, 9, 10)))
HISTORICAL_BASES = bytes(dict(zip(b"ACGTN", range(7, 12))).get(i, 6) for i in range(256))


def encode_native(sequence):
    if sequence.translate(None, b"ACGT"):
        raise ValueError("selected sequence contains bases outside A/C/G/T")
    return sequence.translate(BASES)


def benchmark_windows(sequence, width):
    length = len(sequence)
    if length not in (500, 1000, 1500):
        raise ValueError("the published benchmark uses 500, 1000 or 1500 bp fragments")
    if width == 500:
        return [sequence[i:i + 500] for i in range(0, length, 500)]
    if length <= width:
        return [sequence]
    return [sequence[:width], sequence[-width:]]


def historical_windows(sequence, width, limit):
    full, remainder = divmod(len(sequence), width)
    if not full:
        return [sequence.ljust(width, b"N")]
    windows = [sequence[start:start + width] for start in range(0, min(full, limit) * width, width)]
    if remainder and full < limit:
        windows.append(sequence[-width:])
    return windows


def predict_fasta(args):
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    if args.models_dir:
        model_files = {width: bundle_model(args.models_dir, width) for width in (500, 1000, 1500)}
        classes = len(CLASSES)
        checkpoints = [path for path, _ in model_files.values()]
        input_paths = [args.input, *checkpoints, *(path.with_suffix(".json") for path in checkpoints)]
    else:
        config_path = args.cfg or args.ckpt.with_suffix(".json")
        config = load_config(args.ckpt, config_path)
        classes = len(CLASSES) if config["runtime"] == "native" else config["classes"]
        input_paths = [args.input, args.ckpt, config_path]
    if any(args.output.resolve() == path.resolve() for path in input_paths):
        raise ValueError("Output CSV must differ from every input file")
    if args.benchmark_fragments and config["runtime"] != "native":
        raise ValueError("--benchmark-fragments requires a revised superkingdom checkpoint")
    models = {}
    statuses = Counter()
    staged = None
    try:
        with NamedTemporaryFile("w", encoding="utf-8", newline="", dir=args.output.parent,
                                prefix=".euktect-", delete=False) as stream:
            staged = Path(stream.name)
            writer = csv.writer(stream)
            writer.writerow(("sequence_id", *(f"label_{i}_probability" for i in range(classes)), "predict_label"))
            with torch.inference_mode():
                for identifier, sequence in fasta_records(args.input):
                    try:
                        if args.models_dir:
                            width, windows = contig_windows(len(sequence), args.contig_policy)
                            if width is None:
                                statuses["skipped_le_500"] += 1
                                continue
                            tokens = [encode_native(sequence[start:stop]) for start, stop in windows]
                            checkpoint, config = model_files[width]
                        else:
                            checkpoint = args.ckpt
                            width = config["fragment_length_bp"]
                            if config["runtime"] == "native":
                                if args.benchmark_fragments:
                                    tokens = [encode_native(window) for window in benchmark_windows(sequence, width)]
                                else:
                                    if len(sequence) != width:
                                        raise ValueError(f"expected exactly {width} bp, found {len(sequence)}")
                                    tokens = [encode_native(sequence)]
                            else:
                                tokens = [window.translate(HISTORICAL_BASES) + b"\x01"
                                          for window in historical_windows(sequence, width, args.max_chunk)]
                        if checkpoint not in models:
                            models[checkpoint] = load_model(checkpoint, config, device)
                        ids = torch.tensor([list(row) for row in tokens], dtype=torch.long, device=device)
                        model = models[checkpoint]
                        if args.benchmark_fragments:
                            logits = model.head(model.backbone(ids).float().mean(dim=1)).float()
                            probabilities = logits.softmax(dim=1).mean(dim=0).cpu().tolist()
                        elif config["runtime"] == "native":
                            logits = model(ids).float()
                            probabilities = contig_probabilities(logits.cpu().tolist(), args.contig_policy)
                        else:
                            probabilities = model(ids).float().mean(dim=0).softmax(dim=0).cpu().tolist()
                        label = max(range(classes), key=probabilities.__getitem__)
                        writer.writerow((identifier, *probabilities, label))
                        statuses["scored"] += 1
                    except ValueError as exc:
                        raise ValueError(f"FASTA record {identifier!r}: {exc}") from exc
        if not statuses["scored"]:
            raise ValueError("No FASTA records were scored")
        staged.replace(args.output)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)
    return statuses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Input FASTA")
    parser.add_argument("--output", required=True, type=Path, help="Output CSV")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--models-dir", type=Path, help="Extracted Figshare v2 model_ckpt_cfg for contig inference")
    mode.add_argument("--ckpt", type=Path, help="Single Figshare v2 .pt or historical .ckpt")
    parser.add_argument("--cfg", type=Path, help="Configuration file; .json inferred from .pt by default")
    parser.add_argument("--device", help="Torch device, such as cpu or cuda:0")
    parser.add_argument("--max_chunk", "--max-chunk", type=int, default=10, help="Historical model window cap")
    parser.add_argument("--benchmark-fragments", action="store_true",
                        help="Use the Fig. 2g–h cross-length protocol with a revised --ckpt")
    parser.add_argument("--archived-mq", dest="contig_policy", action="store_const", const=ARCHIVED_MQ_POLICY,
                        help="Use the archived 1500 bp MQ geometry for Fig. 3 inputs")
    args = parser.parse_args()
    if args.models_dir and (args.cfg or args.benchmark_fragments):
        parser.error("--cfg and --benchmark-fragments are only valid with --ckpt")
    if args.ckpt and args.contig_policy:
        parser.error("--archived-mq requires --models-dir")
    if args.max_chunk < 1:
        parser.error("--max-chunk must be positive")
    try:
        statuses = predict_fasta(args)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.exit(1, f"Euktect prediction failed: {exc}\n")
    print(f"Scored {statuses['scored']} records; skipped {statuses['skipped_le_500']} records at ≤500 bp.",
          file=sys.stderr)


if __name__ == "__main__":
    main()
