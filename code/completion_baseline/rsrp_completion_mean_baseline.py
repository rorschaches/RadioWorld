"""Mean RSRP completion baseline for NR/<scene>/MR.csv.

Only originally measured beam RSRP values are used as masked evaluation targets.
This is a no-training reference method, not a train/test generalization result.
"""

import argparse
import json
import math
import random
from pathlib import Path


# The shared MR parser lives in code/.
if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import add_scene_arguments, extract_cells, iter_measurements, scene_directories


def beam_prediction(cells, target_pci, target_beam):
    """Mask one measured beam; average other beams of the same cell."""
    beams = cells.get(target_pci, {})
    if target_beam not in beams or len(beams) < 2:
        return None
    visible = [value for beam, value in beams.items() if beam != target_beam]
    return beams[target_beam], sum(visible) / len(visible)


def cell_prediction(cells, target_pci):
    """Mask a whole cell; average all measured beams in other visible cells."""
    targets = cells.get(target_pci, {})
    visible = [
        value
        for pci, beams in cells.items()
        if pci != target_pci
        for value in beams.values()
    ]
    if not targets or not visible:
        return []
    prediction = sum(visible) / len(visible)
    return [(beam, truth, prediction) for beam, truth in sorted(targets.items())]


def _new_stats():
    return {"rows": 0, "targets": 0, "sum_abs": 0.0, "sum_sq": 0.0}


def _add(stats, truth, prediction):
    error = truth - prediction
    stats["targets"] += 1
    stats["sum_abs"] += abs(error)
    stats["sum_sq"] += error * error


def _finish(stats):
    n = stats["targets"]
    return {
        "rows": stats["rows"],
        "targets": n,
        "mae_db": stats["sum_abs"] / n if n else None,
        "rmse_db": math.sqrt(stats["sum_sq"] / n) if n else None,
    }


def evaluate_rows(rows, seed=42):
    """Create one random beam mask and one random cell mask per eligible row."""
    rng = random.Random(seed)
    beam_stats = _new_stats()
    cell_stats = _new_stats()
    row_count = 0
    for row in rows:
        row_count += 1
        cells = extract_cells(row)

        beam_cells = [pci for pci, beams in cells.items() if len(beams) >= 2]
        if beam_cells:
            pci = rng.choice(beam_cells)
            beam = rng.choice(sorted(cells[pci]))
            truth, prediction = beam_prediction(cells, pci, beam)
            beam_stats["rows"] += 1
            _add(beam_stats, truth, prediction)

        if len(cells) >= 2:
            pci = rng.choice(sorted(cells))
            predictions = cell_prediction(cells, pci)
            if predictions:
                cell_stats["rows"] += 1
                for _, truth, prediction in predictions:
                    _add(cell_stats, truth, prediction)

    return {"rows": row_count, "beam": _finish(beam_stats), "cell": _finish(cell_stats)}


def _read_rows(paths, skipped, max_rows=None):
    count = 0
    for path in paths:
        for _, _, row in iter_measurements(path, skipped=skipped):
            yield row
            count += 1
            if max_rows is not None and count >= max_rows:
                return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_scene_arguments(parser)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-rows", type=int, help="Read at most this many rows (quick smoke test).")
    args = parser.parse_args()
    if args.max_rows is not None and args.max_rows < 1:
        parser.error("--max-rows must be positive")
    cell_dirs = scene_directories(parser, args)
    paths = [directory / "MR.csv" for directory in cell_dirs]
    skipped = []
    result = evaluate_rows(_read_rows(paths, skipped, args.max_rows), seed=args.seed)
    result["skipped_xyz_rows"] = len(skipped)
    result.update({"cells": [directory.name for directory in cell_dirs], "seed": args.seed})
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
