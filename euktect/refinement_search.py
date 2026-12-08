"""Search EukCC quality points using exact decimal thresholds."""

from decimal import Decimal


TARGETS = {"HQ": (Decimal("0.90"), Decimal("0.05")),
           "MQ": (Decimal("0.50"), Decimal("0.10"))}
PUBLIC_SEARCH = "decimal_midpoint_HQ_first_MQ_only_for_LQ"
ARCHIVED_FAST_SEARCH = "archived_fast_first_passing"
SEARCH_POLICIES = (PUBLIC_SEARCH, ARCHIVED_FAST_SEARCH)
ARCHIVED_FAST_PRECISION = Decimal("1e-16")
UNSCORED_EUKCC_OUTCOMES = ("no_placement_markers", "no_predicted_proteins")


def search(input_quality, precision, measure, policy=PUBLIC_SEARCH):
    """Try HQ first and fall back to MQ only for initial LQ MAGs.

    ``measure`` reports a scored point, empty selection or a recognized unscored EukCC result.
    Tool errors must raise. Search only considers the visited points.
    """
    if input_quality not in ("LQ", "MQ"):
        raise ValueError("Initial MAG quality must be LQ or MQ")
    if not Decimal("1e-16") <= precision < 1:
        raise ValueError("Search precision must be from 1e-16 up to, but excluding, 1")
    if policy not in SEARCH_POLICIES:
        raise ValueError("Unknown Fig. 3 threshold search policy")
    archived_fast = policy == ARCHIVED_FAST_SEARCH
    if archived_fast and precision != ARCHIVED_FAST_PRECISION:
        raise ValueError("The archived fast search uses 16 decimal places and a precision of 1e-16")
    cache = {}
    visits = []
    for goal in ("HQ", "MQ") if input_quality == "LQ" else ("HQ",):
        minimum, maximum = TARGETS[goal]
        low, high = Decimal(0), Decimal(1)
        best = None
        stop = "precision_reached"
        while high - low > precision:
            threshold = (low + high) / 2
            if archived_fast:
                threshold = threshold.quantize(ARCHIVED_FAST_PRECISION)
            if threshold not in cache:
                cache[threshold] = measure(threshold)
            point = cache[threshold]
            visits.append({"goal": goal, "threshold": str(threshold), **point})
            if point["outcome"] == "empty_selection" or point["outcome"] in UNSCORED_EUKCC_OUTCOMES:
                high = threshold
                continue
            if point["outcome"] != "scored":
                raise ValueError(f"Unexpected quality point outcome: {point['outcome']}")
            complete = Decimal(point["completeness"])
            contam = Decimal(point["contamination"])
            if complete >= minimum and contam <= maximum:
                best = {"goal": goal, "threshold": str(threshold), **point}
                if archived_fast:
                    stop = "first_passing_threshold"
                    break
                high = threshold
            elif complete < minimum and contam > maximum:
                stop = "both_quality_criteria_failed"
                break
            elif contam > maximum:
                low = threshold
            else:
                high = threshold
        if best is not None:
            return {"outcome": "passing_point_found", "selected": best,
                    "stop_reason": stop, "visits": visits}
    return {"outcome": "no_passing_point_observed", "selected": None,
            "stop_reason": stop, "visits": visits}
