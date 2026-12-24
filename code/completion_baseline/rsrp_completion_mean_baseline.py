"""Mean RSRP completion baseline for NR/<scene>/MR.csv.

Only originally measured beam RSRP values are used as masked evaluation targets.
This is a no-training reference method, not a train/test generalization result.
"""

import argparse
import csv
import json
import math
import random
from pathlib import Path


def _number(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def extract_cells(row):
    """Return {PCI: {beam_index: RSRP}} from all seven MR cell slots."""
    cells = {}
    slots = [("NR Serving PCI", "SSB Beam {} RSRP(dBm)")]
    slots += [
        (f"Neighbor {n} PCI", f"Neighbor {n} SSB Beam {{}} RSRP(dBm)")
        for n in range(1, 7)
    ]
    for pci_column, beam_template in slots:
        pci_value = _number(row.get(pci_column))
        if pci_value is None or not pci_value.is_integer():
            continue
        beams = cells.setdefault(int(pci_value), {})
        for beam in range(8):
            value = _number(row.get(beam_template.format(beam)))
            if value is not None:
                beams.setdefault(beam, value)
    return {pci: beams for pci, beams in cells.items() if beams}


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


def scene_directories(parser, args):
    if args.data_dir:
        if args.cell or args.data_root:
            parser.error("Use --data-dir or --data-root with optional --cell")
        directories = [args.data_dir]
    else:
        root = args.data_root or (Path(__file__).resolve().parent / "NR")
        if not root.is_dir():
            parser.error(f"Missing scene root: {root}. Supply --data-dir or --data-root.")
        if args.cell:
            if len(set(args.cell)) != len(args.cell):
                parser.error("Repeated --cell would count a scene twice")
            directories = [root / name for name in args.cell]
        else:
            directories = sorted(path.parent for path in root.glob("*/MR.csv"))
    if not directories:
        parser.error("No scene with MR.csv found under the data root")
    for folder in directories:
        if not (folder / "MR.csv").is_file():
            parser.error(f"Missing MR.csv in {folder}")
    return directories


def read_reports(path):
    """Validate the schema, preserving empty beam values and all six neighbor slots."""
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        header = reader.fieldnames or []
        if ("NR Serving PCI" not in header or
                not any(f"SSB Beam {b} RSRP(dBm)" in header for b in range(8))):
            raise ValueError(f"{path}: expected NR Serving PCI and serving SSB beam RSRP columns")
        if len(set(header)) != len(header):
            raise ValueError(f"{path}: duplicate column names")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"{path}:{reader.line_num}: wrong column count")
            yield row


def _read_rows(paths, max_rows=None):
    count = 0
    for path in paths:
        for row in read_reports(path):
            yield row
            count += 1
            if max_rows is not None and count >= max_rows:
                return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, help="One scene containing MR.csv")
    parser.add_argument("--data-root", type=Path, help="Directory of NR scenes")
    parser.add_argument("--cell", action="append", help="Scene folder under --data-root. Repeat for multiple scenes.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-rows", type=int, help="Maximum total number of input reports")
    args = parser.parse_args()
    if args.max_rows is not None and args.max_rows < 1:
        parser.error("--max-rows must be positive")
    directories = scene_directories(parser, args)
    paths = [directory / "MR.csv" for directory in directories]
    try:
        result = evaluate_rows(_read_rows(paths, args.max_rows), seed=args.seed)
    except ValueError as exc:
        parser.error(str(exc))
    if not result["beam"]["targets"] and not result["cell"]["targets"]:
        parser.error("No eligible measured targets in either track")
    result.update({"cells": [directory.name for directory in directories], "seed": args.seed})
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
