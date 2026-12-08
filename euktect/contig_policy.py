"""The contig window and score policy observed in the historical Fig. 3/4 runners."""

from __future__ import annotations

import math
from collections.abc import Sequence


MAX_WINDOWS = 10
ARCHIVED_MQ_POLICY = "archived_mq_1500_window_geometry"
CLASSES = ("Eukaryote", "Bacteria", "Archaea", "Virus")


def model_width(length: int) -> int | None:
    if length < 0:
        raise ValueError("Contig length must be nonnegative")
    if length <= 500:
        return None
    if length < 1000:
        return 500
    if length < 1500:
        return 1000
    return 1500


def contig_windows(length: int, policy=None) -> tuple[int | None, tuple[tuple[int, int], ...]]:
    """Return model width and zero-based half-open windows in inference order."""
    width = model_width(length)
    if policy is not None and (policy != ARCHIVED_MQ_POLICY or width != 1500):
        raise ValueError("The archived MQ policy requires a contig routed to 1500 bp")
    if width is None:
        return None, ()
    full, remainder = divmod(length, width)
    if policy == ARCHIVED_MQ_POLICY and full <= 100:
        windows = tuple((start, start + width) for start in range(0, full * width, width))
        return width, windows + (((length - width, length),) if remainder else ())
    windows = tuple((start, start + width)
                    for start in range(0, min(full, MAX_WINDOWS) * width, width))
    if remainder and full < MAX_WINDOWS:
        windows += ((length - width, length),)
    return width, windows


def contig_probabilities(logits: Sequence[Sequence[float]], policy=None) -> tuple[float, ...]:
    """Take softmax after averaging the four logits over observed windows."""
    if policy not in (None, ARCHIVED_MQ_POLICY):
        raise ValueError("Unknown contig scoring policy")
    limit = 101 if policy == ARCHIVED_MQ_POLICY else MAX_WINDOWS
    if not 1 <= len(logits) <= limit:
        raise ValueError(f"Expected one to {limit} chunk logit rows")
    if any(len(row) != len(CLASSES) or not all(map(math.isfinite, row)) for row in logits):
        raise ValueError("Each chunk must contain four finite logits")
    means = tuple(math.fsum(values) / len(logits) for values in zip(*logits))
    shift = max(means)
    numerators = tuple(math.exp(value - shift) for value in means)
    total = math.fsum(numerators)
    return tuple(value / total for value in numerators)
