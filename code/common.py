"""RadioWorld NR measurement interface and experiment exports."""
from __future__ import annotations
import argparse
import csv
import gzip
import hashlib
import math
import json
from pathlib import Path
import numpy as np



def json_bytes(value, compact=False):
    return json.dumps(value, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":") if compact else None,
                      indent=None if compact else 2).encode("utf-8")


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(json_bytes(value) + b"\n")


def save_demo(directory, task, value):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    payload = json_bytes(value, compact=True)
    (directory / f"{task}.json").write_bytes(payload)
    (directory / f"{task}.json.gz").write_bytes(gzip.compress(payload, compresslevel=9, mtime=0))


def save_csv(path, fields, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        writer.writerows(rows)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def content_id(value):
    return hashlib.sha256(json_bytes(value, compact=True)).hexdigest()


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


def number(value):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return np.nan
    return v if np.isfinite(v) else np.nan


def iter_measurements(path, *, serving_only=False, skipped=None):
    """Read the fields used by the examples, retaining original zero-based MR IDs."""
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        fields = next(reader, [])
        if len(fields) != len(set(fields)):
            raise ValueError(f"{path}: duplicate MR column names")
        geographic = "X" not in fields and "Longitude" in fields
        coords = ("Longitude", "Latitude", "Height") if geographic else "XYZ"
        if geographic:
            from pyproj import Transformer
            projection = Transformer.from_crs(4326, 32650, always_xy=True)
        required = set(coords) | {f"SSB Beam {b} RSRP(dBm)" for b in range(8)}
        if not serving_only:
            required.add("NR Serving PCI")
        missing = required.difference(fields)
        if missing:
            raise ValueError(f"{path}: missing MR columns {sorted(missing)}")
        selected = [(i, key) for i, key in enumerate(fields)
                    if key in required or key == "Serving Cell RSRP(dBm)" or (not serving_only and key.startswith("Neighbor ")
                                           and key.endswith((" PCI", " RSRP(dBm)")))]
        axes = [fields.index(a) for a in coords]
        for row_id, values in enumerate(reader):
            if len(values) != len(fields):
                raise ValueError(f"{path}: wrong column count in MR row {row_id}")
            xyz = tuple(_number(values[i]) for i in axes)
            if geographic and None not in xyz:
                xyz = (*projection.transform(xyz[0], xyz[1]), xyz[2])
            if None in xyz or not all(math.isfinite(x) for x in xyz):
                if skipped is not None:
                    skipped.append(row_id)
                continue
            # Avoid retaining 181 mostly empty columns for every report.
            yield row_id, xyz, {k: values[i] for i, k in selected if values[i]}


def read_measurements(path, *, serving_only=False):
    rows, coordinates, row_ids, skipped = [], [], [], []
    for row_id, xyz, row in iter_measurements(path, serving_only=serving_only, skipped=skipped):
        rows.append(row)
        coordinates.append(xyz)
        row_ids.append(row_id)
    if not rows:
        raise ValueError(f"{path}: no reports with finite local XYZ")
    return rows, np.asarray(coordinates), np.asarray(row_ids), skipped


def load_catalogue(data_dir):
    """Use ep.pci, since scene IDs and cell IDs need not be the same."""
    data_dir = Path(data_dir)
    paths = [data_dir / "ep.json", *sorted(data_dir.glob("*-ep.json"))]
    for name in ("neighbor", "neighbors"):
        paths.extend(sorted((data_dir / name).glob("*-ep.json")))
    catalogue, hashes = {}, {}
    for path in paths:
        if not path.is_file():
            continue
        ep = json.loads(path.read_text(encoding="utf-8-sig"))["ep"]
        pci = int(ep["pci"])
        if pci in catalogue and catalogue[pci] != ep:
            raise ValueError(f"Conflicting configurations for PCI {pci} in {path}")
        catalogue[pci] = ep
        hashes[path.relative_to(data_dir).as_posix()] = sha256(path)
    return catalogue, hashes


def load_data(data_dir):
    data_dir = Path(data_dir)
    rows, xyz, row_ids, skipped = read_measurements(data_dir / "MR.csv")
    positions, position_ids = np.unique(xyz, axis=0, return_inverse=True)
    position_ids = position_ids.reshape(-1)
    cells = [extract_cells(r) for r in rows]
    catalogue, inputs = load_catalogue(data_dir)
    inputs["MR.csv"] = sha256(data_dir / "MR.csv")
    missing = {pci for sample in cells for pci in sample} - set(catalogue)
    if missing and "Longitude" in rows[0]:
        for pci in sorted(missing):
            path = data_dir.parent / str(pci) / f"{pci}-ep.json"
            if path.is_file():
                ep = json.loads(path.read_text(encoding="utf-8-sig"))["ep"]
                if int(ep["pci"]) != pci:
                    raise ValueError(f"Incorrect PCI in {path}")
                catalogue[pci] = ep
                inputs[f"../{pci}/{path.name}"] = sha256(path)
        missing -= catalogue.keys()
    if missing:
        raise ValueError(f"Missing supplied ep configuration for observed PCI: {sorted(missing)}")
    serving_pcis = sorted({int(v) for r in rows if (v := _number(r.get("NR Serving PCI"))) is not None})
    return {"frame": "EPSG:32650" if "Longitude" in rows[0] else "local XYZ",
            "rows": rows, "xyz": xyz, "positions": positions, "position_ids": position_ids,
            "cells": cells, "catalogue": catalogue, "input_hashes": inputs,
            "source_mr_sha256": inputs["MR.csv"], "row_ids": row_ids, "skipped_xyz": skipped,
            "scene_id": data_dir.resolve().name,
            "serving_pcis": serving_pcis}


def spatial_split(xyz, seed=42, block_m=20, fraction=.2):
    """Fixed origin-anchored XY blocks; no guard buffer."""
    blocks, group = np.unique(np.floor(xyz[:, :2] / block_m).astype(np.int64), axis=0, return_inverse=True)
    if len(blocks) < 2:
        raise ValueError("At least two spatial blocks are required")
    n = min(len(blocks)-1, max(1, int(np.ceil(len(blocks)*fraction))))
    chosen = np.random.default_rng(seed).permutation(len(blocks))[:n]
    mask = np.isin(group.reshape(-1), chosen)
    reference, query = np.flatnonzero(~mask), np.flatnonzero(mask)
    if not len(reference) or not len(query):
        raise ValueError("Spatial split is empty")
    assert not set(map(tuple, xyz[reference, :2])) & set(map(tuple, xyz[query, :2]))
    return reference, query, {"algorithm": "lexicographically sorted XY blocks, numpy.default_rng permutation",
                            "seed": seed, "block_m": block_m, "query_block_fraction": fraction,
                            "total_blocks": len(blocks), "query_blocks": blocks[chosen].tolist(),
                            "guard_buffer_m": 0, "shared_xy_count": 0}


def power_metrics(truth, prediction):
    truth, prediction = np.asarray(truth), np.asarray(prediction)
    if truth.shape != prediction.shape or not truth.size or not np.isfinite(truth).all() or not np.isfinite(prediction).all():
        raise ValueError("Metric inputs must be finite nonempty arrays with equal shape")
    err = prediction-truth
    return {"targets": int(err.size), "mae_db": float(abs(err).mean()),
            "rmse_db": float(np.sqrt(np.mean(err*err))), "bias_db": float(err.mean())}


def location_metrics(truth, prediction):
    err = np.linalg.norm(prediction-truth, axis=1)
    if not len(err) or not np.isfinite(err).all():
        raise ValueError("Invalid location metric inputs")
    return {"queries": len(err), "mean_le_m": float(err.mean()),
            "rmse_le_m": float(np.sqrt(np.mean(err**2))),
            "median_le_m": float(np.median(err)), "p90_le_m": float(np.percentile(err,90))}


def flattened(cells):
    return [[int(pci), int(beam), float(r)] for pci, beams in sorted(cells.items()) for beam, r in sorted(beams.items())]


def demo_header(data, task, method, run_id, split_id, metrics, seed):
    truth_policies = {
        "completion": "Coordinates are display-only. Hidden RSRP truth is evaluation-only. The observed list contains original measurements: apply the selected hidden mask before showing inputs or running inference.",
        "localization": "Query coordinates are evaluation/display-only. Reference positions are known inputs to WKNN. Query RSRP and its validity mask are inference inputs. Query coordinates are withheld.",
    }
    return {"schema_version": 1, "task_id": task, "method": method, "run_id": run_id,
            "scene_id": data["scene_id"], "serving_pcis": data["serving_pcis"],
            "seed": seed, "source_mr_sha256": data["source_mr_sha256"], "split_id": split_id,
            "metrics": metrics, "positions": data["positions"].tolist(),
            "evaluation_only": True,
            "truth_policy": truth_policies[task]}


def parser(description, *, channel=False, radio_map=False, completion=False):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--data-dir", type=Path, required=True,
                   help="NR scene directory containing MR.csv, ep.json and neighbor/")
    if completion:
        p.add_argument("--xgb-trees", type=int, default=800, help="Trees per beam regressor")
        p.add_argument("--mask-ratios", type=float, nargs="+", default=[0.2],
                       help="Fractions of cells or beams to mask during evaluation")
        p.add_argument("--mask-mode", choices=["beam_random", "cell_random", "both"], default="both")
    if radio_map:
        p.add_argument("--map-iterations", type=int, default=20000,
                       help="RadSplatter optimization steps (use 5 for a smoke test)")
        p.add_argument("--map-points", type=int, default=6000, help="Maximum candidate scatterer points")
        p.add_argument("--map-gpu", type=int, default=0, help="CUDA index, or -1 for CPU")
    if channel or radio_map:
        p.add_argument("--map-las", type=Path, help="Aligned LAS file (default: <scene>/<scene>.las if present)")
    if channel:
        p.add_argument("--before-cell-dir", type=Path,
                       help="Round 1 for channel modeling (defaults to --data-dir)")
        p.add_argument("--after-cell-dir", type=Path,
                       help="Round 2 for scoring APS after antenna adjustment")
    p.add_argument("--output-dir", type=Path, default=Path("results"))
    p.add_argument("--demo-dir", type=Path, default=Path("demo/data"))
    p.add_argument("--seed", type=int, default=42)
    return p


def nr_tensors(data, *, for_completion):
    """Pack serving and six neighbor slots in MR order, including valid PCI zero."""
    n = len(data["rows"])
    slots = 8 if for_completion else 9
    values = np.zeros((n, 7, slots, 1), dtype=np.float32)
    mask = np.zeros((n, 7, slots), dtype=bool)
    ids = np.full((n, 7), -1, dtype=np.int64)
    positions = np.zeros((n, 7, 2), dtype=np.float32)
    directions = np.zeros((n, 7, slots, 3), dtype=np.float32)
    power = np.zeros((n, 7, 2), dtype=np.float32)
    counts = np.zeros((n, 7, 1), dtype=np.int64)
    scenarios = np.zeros_like(counts)
    sites = {}
    geographic = data["frame"] == "EPSG:32650"
    if geographic:
        from pyproj import Transformer
        transform = Transformer.from_crs(4326, 32650, always_xy=True)
    for pci, ep in data["catalogue"].items():
        if geographic:
            lon, lat = ep.get("surveyed_longitude"), ep.get("surveyed_latitude")
            if lon is None or lat is None:
                lon, lat = ep["longitude"], ep["latitude"]
            xy = transform.transform(lon, lat)
        else:
            xy = ep["x"], ep["y"]
        sites[pci] = np.asarray(xy, dtype=np.float64)
        if not np.isfinite(sites[pci]).all():
            raise ValueError(f"Invalid site coordinates for PCI {pci}")
    offset = 0 if for_completion else 1
    for i, (row, cells) in enumerate(zip(data["rows"], data["cells"])):
        serving = _number(row.get("NR Serving PCI"))
        if serving not in sites:
            raise ValueError(f"Missing serving configuration in MR row {data['row_ids'][i]}")
        seen = set()
        for j in range(7):
            pci = _number(row.get(f"Neighbor {j} PCI" if j else "NR Serving PCI"))
            if pci is None or pci in seen or pci not in sites:
                continue
            seen.add(pci)
            ids[i, j] = int(pci)
            positions[i, j] = sites[pci] - sites[serving]
            # Public ep.json does not provide the GZS per-beam direction or transmit power.
            # Keep unavailable fields zero rather than estimating them from hidden signals.
            if not for_completion and j == 0:
                total = _number(row.get("Serving Cell RSRP(dBm)"))
                if total is not None and total not in (-1, 0):
                    values[i, j, 0, 0], mask[i, j, 0] = total, True
            for b, dbm in cells.get(pci, {}).items():
                if dbm in (-1, 0) or (for_completion and dbm <= -140):
                    continue
                values[i, j, b + offset, 0] = dbm
                mask[i, j, b + offset] = True
    return values, mask, ids, directions, positions, power, counts, scenarios


def run_nr(task, run):
    """Run the public NR interface directly from a baseline script."""
    args = parser(f"RadioWorld {task}", completion=task == "completion").parse_args()
    data = load_data(args.data_dir)
    identity = content_id({"source": data["input_hashes"], "seed": args.seed,
                           "task": task, "trees": getattr(args, "xgb_trees", None),
                           "mode": getattr(args, "mask_mode", None),
                           "ratios": getattr(args, "mask_ratios", None)})
    result = run(data, args, identity)
    save_json(args.output_dir / f"summary_{task}.json", result)
    print(json.dumps(result["metrics"], indent=2, allow_nan=False))
