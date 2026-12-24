"""Generate supplementary scattered-location/compact-region RSRP map demonstrations.

This script does not modify the original spatial-block benchmark. Geometry alone
defines each holdout. IDW is fixed in advance and receives reference labels only.
Dependencies: Python >= 3.10 and NumPy >= 1.24.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import platform
import time
from pathlib import Path

import numpy as np

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import read_measurements

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def encoded(value, compact=False):
    return json.dumps(value, ensure_ascii=False, allow_nan=False,
                      indent=None if compact else 2,
                      separators=(",", ":") if compact else None).encode("utf-8")


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encoded(value) + b"\n")


def save_csv(path, header, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def load_raw(mr_path):
    rows, xyz, _, skipped = read_measurements(mr_path, serving_only=True)
    positions, row_position_ids = np.unique(xyz, axis=0, return_inverse=True)
    return rows, positions, row_position_ids.reshape(-1), skipped


def aggregate(rows, row_position_ids, selected_ids, beams):
    """Aggregate only the requested positions, in linear power before dBm."""
    selected_ids = np.asarray(selected_ids, dtype=int)
    lookup = {int(pid): i for i, pid in enumerate(selected_ids)}
    powers = np.zeros((len(selected_ids), len(beams)))
    counts = np.zeros_like(powers, dtype=int)
    for row, pid in zip(rows, row_position_ids):
        i = lookup.get(int(pid))
        if i is None:
            continue
        for j, beam in enumerate(beams):
            raw = row.get(f"SSB Beam {beam} RSRP(dBm)", "")
            try:
                value = float(raw)
            except (TypeError, ValueError):
                continue
            if math.isfinite(value):
                powers[i, j] += 10 ** (value / 10)
                counts[i, j] += 1
    if np.any(counts == 0):
        raise ValueError("Every demonstration position must have every target beam")
    return 10 * np.log10(powers / counts)


def geometry_splits(positions, seed=42, fraction=0.2):
    xy, groups = np.unique(positions[:, :2], axis=0, return_inverse=True)
    n = min(len(xy) - 1, max(1, int(math.ceil(fraction * len(xy)))))
    scattered_groups = np.sort(np.random.default_rng(seed).choice(len(xy), n, replace=False))
    # Geometry-only compact disk. Snap the coordinate-wise median to an actual
    # measured XY, using lexicographic order to break equal-distance ties.
    median_xy = np.median(xy, axis=0)
    center_index = int(np.argmin(np.linalg.norm(xy - median_xy, axis=1)))
    center_xy = xy[center_index]
    radial_distance = np.linalg.norm(xy - center_xy, axis=1)
    radius = float(np.partition(radial_distance, n - 1)[n - 1])
    segment_groups = np.flatnonzero(radial_distance <= radius)
    if radius <= 0:
        raise ValueError("Compact missing region must have positive radius")
    rules = {
        "scattered": {
            "type": "random_exact_xy_groups", "seed": seed,
            "requested_query_fraction": fraction,
            "total_xy_groups": len(xy), "query_xy_groups": len(scattered_groups),
            "description_zh": "按精确 XY 位置分组，固定随机移除 20% 位置组的测量，模拟随机位置缺测。",
            "description_en": "Remove measurements at a fixed random 20% of exact-XY position groups to simulate scattered missing locations.",
        },
        "segment": {
            "type": "compact_xy_disk", "units": "m",
            "center_xy_m": center_xy.tolist(), "radius_m": radius,
            "coordinate_median_xy_m": median_xy.tolist(),
            "center_rule": "Measured XY nearest the coordinate-wise median of eligible unique XY positions. Lexicographic order breaks ties.",
            "radius_rule": "Distance to the ceil(fraction * unique XY count)-th nearest XY. Include all boundary ties and all Z variants.",
            "boundary_inclusive": True, "requested_query_fraction": fraction,
            "total_xy_groups": len(xy), "query_xy_groups": len(segment_groups),
            "description_zh": "以最接近可用位置坐标中位数的实测位置为圆心，移除圆形区域内全部测量。半径覆盖约 20% 的水平位置组，圆周边界计入缺测区域。",
            "description_en": "Remove all measurements inside a disk centred at the measured XY nearest the coordinate-wise median. Its radius covers approximately 20% of horizontal-position groups, including the boundary.",
        },
    }
    for key, selected in [("scattered", scattered_groups), ("segment", segment_groups)]:
        held = np.isin(groups, selected)
        reference_ids, query_ids = np.flatnonzero(~held), np.flatnonzero(held)
        if not len(reference_ids) or not len(query_ids):
            raise ValueError("Empty reference or query split")
        assert not set(map(tuple, positions[reference_ids, :2])) & set(map(tuple, positions[query_ids, :2]))
        if key == "segment":
            cx, cy = center_xy
            # Independent scalar geometry check for the stored closed boundary.
            assert all(math.hypot(float(p[0] - cx), float(p[1] - cy)) <= radius + 1e-10
                       for p in positions[query_ids])
            assert all(math.hypot(float(p[0] - cx), float(p[1] - cy)) > radius - 1e-10
                       for p in positions[reference_ids])
        yield key, reference_ids, query_ids, rules[key]


def predict_idw(reference_xyz, reference_labels, query_xyz, k=8):
    """No query signal labels are accepted by the prediction function."""
    predictions, indices, distances, weights = [], [], [], []
    for query in query_xyz:
        d = np.linalg.norm(reference_xyz - query, axis=1)
        selected = np.argsort(d, kind="stable")[:min(k, len(d))]
        ds = d[selected]
        exact = ds <= 1e-12
        w = exact.astype(float) if exact.any() else 1 / np.square(ds)
        w /= w.sum()
        predictions.append(np.sum(reference_labels[selected] * w[:, None], axis=0))
        indices.append(selected)
        distances.append(ds)
        weights.append(w)
    return tuple(np.asarray(value) for value in [predictions, indices, distances, weights])


def metrics(truth, prediction):
    err = prediction - truth
    if truth.shape != prediction.shape or not np.isfinite(err).all():
        raise ValueError("Invalid metric inputs")
    return {"targets": int(err.size), "mae_db": float(np.abs(err).mean()),
            "rmse_db": float(np.sqrt(np.square(err).mean())), "bias_db": float(err.mean())}


def verify_case(folder, positions, reference_ids, reference_labels, query_ids, expected):
    """Independently reconstruct predictions with Python math, then re-read CSV."""
    max_prediction_difference = 0.0
    with (folder / "neighbors.csv").open(newline="", encoding="utf-8") as stream:
        neighbor_rows = list(csv.DictReader(stream))
    by_query = {}
    for row in neighbor_rows:
        by_query.setdefault(int(row["query_position_id"]), []).append(row)
    ref_set, query_set = set(map(int, reference_ids)), set(map(int, query_ids))
    assert not ref_set & query_set
    for query_id, expected_row in zip(query_ids, expected):
        # Python stable sort + math.dist/online sums are separate from NumPy inference.
        independently_ordered = sorted(
            [(math.dist(positions[int(query_id)], positions[int(pid)]), index, int(pid))
             for index, pid in enumerate(reference_ids)], key=lambda item: item[0])[:8]
        recorded = by_query[int(query_id)]
        assert [int(row["reference_position_id"]) for row in recorded] == [v[2] for v in independently_ordered]
        assert all(v[2] in ref_set and v[2] not in query_set for v in independently_ordered)
        ds = [v[0] for v in independently_ordered]
        exact = [d <= 1e-12 for d in ds]
        raw_weights = [float(v) for v in exact] if any(exact) else [1 / d ** 2 for d in ds]
        denom = math.fsum(raw_weights)
        independent_weights = [w / denom for w in raw_weights]
        assert abs(math.fsum(independent_weights) - 1) < 1e-12
        for row, dist, weight in zip(recorded, ds, independent_weights):
            assert abs(float(row["distance_m"]) - dist) < 1e-10
            assert abs(float(row["weight"]) - weight) < 1e-12
        for beam_index, prediction in enumerate(expected_row):
            recomputed = math.fsum(reference_labels[item[1], beam_index] * w
                                  for item, w in zip(independently_ordered, independent_weights))
            max_prediction_difference = max(max_prediction_difference, abs(float(prediction) - recomputed))
    assert max_prediction_difference < 1e-10
    with (folder / "predictions.csv").open(newline="", encoding="utf-8") as stream:
        records = list(csv.DictReader(stream))
    errors = [float(r["prediction_dbm"]) - float(r["truth_dbm"]) for r in records]
    for row, error in zip(records, errors):
        assert abs(float(row["error_db"]) - error) < 1e-12
    recomputed = {"mae_db": math.fsum(abs(v) for v in errors) / len(errors),
                  "rmse_db": math.sqrt(math.fsum(v * v for v in errors) / len(errors))}
    report = json.loads((folder / "metrics.json").read_text())
    for key, value in recomputed.items():
        assert abs(value - report[key]) < 1e-12
    independent_per_beam = {}
    for beam in report["per_beam"]:
        beam_errors = [error for row, error in zip(records, errors) if row["beam"] == beam]
        independent_per_beam[beam] = {
            "mae_db": math.fsum(abs(v) for v in beam_errors) / len(beam_errors),
            "rmse_db": math.sqrt(math.fsum(v * v for v in beam_errors) / len(beam_errors)),
        }
        for key, value in independent_per_beam[beam].items():
            assert abs(value - report["per_beam"][beam][key]) < 1e-12
    return {"passed": True, "query_positions": len(query_ids), "reference_positions": len(reference_ids),
            "shared_position_count": 0, "shared_xy_count": 0,
            "neighbor_rows_verified": len(neighbor_rows), "prediction_targets_verified": len(records),
            "max_independent_prediction_difference_db": max_prediction_difference,
            "independent_metrics_from_csv": recomputed,
            "independent_per_beam_metrics_from_csv": independent_per_beam}


def main():
    root = Path.cwd()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="NR scene directory containing MR.csv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--source-map", type=Path,
                        help="Optional original map payload for additional cross-checks")
    parser.add_argument("--output-dir", type=Path, default=root / "results/map_demo_cases")
    parser.add_argument("--demo-path", type=Path, default=root / "demo/data/map_cases.json")
    args = parser.parse_args()
    started = time.perf_counter()
    source_map = args.source_map or root / "demo/data/map.json"
    if args.source_map is not None and not source_map.is_file():
        raise FileNotFoundError(source_map)
    protected_files = [source_map, *sorted((root / "results/map").glob("**/*"))]
    protected_hashes = {path: digest(path) for path in protected_files if path.is_file()}
    source = json.loads(source_map.read_text(encoding="utf-8")) if source_map.is_file() else None
    mr_path = args.data_dir / "MR.csv"
    source_mr_sha256 = digest(mr_path)
    if source is not None and source_mr_sha256 != source["source_mr_sha256"]:
        raise ValueError("MR differs from the source-map data")
    source_run_id = source["run_id"] if source else "map-cases-" + source_mr_sha256[:16]
    rows, positions, row_position_ids, skipped = load_raw(mr_path)
    if source is not None:
        assert np.array_equal(positions, np.asarray(source["positions"]))
    present = np.zeros((len(positions), 8), dtype=bool)
    for row, pid in zip(rows, row_position_ids):
        for beam in range(8):
            try:
                present[pid, beam] |= math.isfinite(float(row.get(f"SSB Beam {beam} RSRP(dBm)", "")))
            except (ValueError, TypeError):
                pass
    beams = np.flatnonzero(present.any(axis=0)).tolist()
    if not beams:
        raise ValueError("No valid serving-beam measurements")
    eligible = np.flatnonzero(present[:, beams].all(axis=1))
    excluded = np.flatnonzero(~present[:, beams].all(axis=1))
    if source is not None:
        assert beams == source["valid_beams"]
        assert np.array_equal(eligible, source["eligible_position_ids"])
    names = {"scattered": {"zh": "随机位置缺测", "en": "Scattered missing locations"},
             "segment": {"zh": "连续区域缺测", "en": "Missing region"}}
    payload = {"schema_version": 1, "task_id": "map_demo_cases", "source_run_id": source_run_id,
               "source_mr_sha256": source_mr_sha256, "positions": positions.tolist(),
               "scene_id": args.data_dir.resolve().name, "seed": args.seed,
               "eligible_position_ids": eligible.tolist(), "excluded_incomplete_position_ids": excluded.tolist(),
               "valid_beams": beams, "default_case": "scattered", "evaluation_only": True,
               "method": "IDW: k=8, inverse-square 3D distance, dBm weighted average",
               "purpose": "Supplementary illustrative holdouts, not a replacement for the original spatial-block benchmark.",
               "case_protocol": "scattered-and-compact-xy-disk-v1",
               "generator_sha256": digest(__file__),
               "cases": {}}
    verifications = {}
    for key, reference_indices, query_indices, rule in geometry_splits(positions[eligible], seed=args.seed):
        reference_ids, query_ids = eligible[reference_indices], eligible[query_indices]
        reference_labels = aggregate(rows, row_position_ids, reference_ids, beams)
        prediction, nearest_indices, distances, weights = predict_idw(
            positions[reference_ids], reference_labels, positions[query_ids], k=8)
        # Held-out signal labels are parsed only after this case's prediction.
        truth = aggregate(rows, row_position_ids, query_ids, beams)
        case_metrics = {**metrics(truth, prediction), "reference_positions": len(reference_ids),
                        "query_positions": len(query_ids), "valid_beams": beams,
                        "per_beam": {str(b): metrics(truth[:, j], prediction[:, j]) for j, b in enumerate(beams)}}
        split = {"selection_rule": rule, "reference_position_ids": reference_ids.tolist(),
                 "query_position_ids": query_ids.tolist(), "grouping": "exact XY, including all Z variants",
                 "signal_values_used_for_split": False, "guard_buffer_m": 0,
                 "eligible_position_ids": eligible.tolist(), "excluded_incomplete_position_ids": excluded.tolist(),
                 "eligibility_rule": "Each globally observed beam has at least one valid measurement at this position. Only validity, never signal magnitude, is used.",
                 "query_signal_values_used_for_prediction": False,
                 "aggregation": "mean linear power across identical XYZ, then dBm",
                 "fixed_method": {"method": "IDW", "k": 8, "distance_power": 2}}
        split_id = hashlib.sha256(encoded(split, compact=True)).hexdigest()
        folder = args.output_dir / key
        save_json(folder / "split.json", {"split_id": split_id, **split})
        save_json(folder / "metrics.json", case_metrics)
        save_csv(folder / "predictions.csv", ["position_id", "beam", "truth_dbm", "prediction_dbm", "error_db"],
                 [[int(pid), b, float(t[j]), float(p[j]), float(p[j] - t[j])]
                  for pid, t, p in zip(query_ids, truth, prediction) for j, b in enumerate(beams)])
        save_csv(folder / "reference_labels.csv", ["position_id", *[f"beam_{b}_dbm" for b in beams]],
                 [[int(pid), *values] for pid, values in zip(reference_ids, reference_labels)])
        save_csv(folder / "neighbors.csv", ["query_position_id", "rank", "reference_position_id", "distance_m", "weight"],
                 [[int(pid), rank + 1, int(reference_ids[index]), float(dist), float(weight)]
                  for pid, indices, ds, ws in zip(query_ids, nearest_indices, distances, weights)
                  for rank, (index, dist, weight) in enumerate(zip(indices, ds, ws))])
        verifications[key] = verify_case(folder, positions, reference_ids, reference_labels, query_ids, prediction)
        payload["cases"][key] = {
            "name": names[key], "selection_rule": rule, "split_id": split_id, "metrics": case_metrics,
            "references": [{"position_id": int(pid), "rsrp": values.tolist()}
                           for pid, values in zip(reference_ids, reference_labels)],
            "samples": [{"position_id": int(pid), "truth": t.tolist(), "prediction": p.tolist(),
                         "neighbor_position_ids": reference_ids[ids].tolist(),
                         "neighbor_distances_m": ds.tolist(), "neighbor_weights": ws.tolist()}
                        for pid, t, p, ids, ds, ws in zip(query_ids, truth, prediction, nearest_indices, distances, weights)],
        }
        print(f"{key}: {len(reference_ids)} reference / {len(query_ids)} query, "
              f"MAE={case_metrics['mae_db']:.6f} dB, RMSE={case_metrics['rmse_db']:.6f} dB")
    # Independent coverage check against the existing verified map's position labels.
    label_difference = None
    if source is not None:
        raw_labels = aggregate(rows, row_position_ids, eligible, beams)
        previous_labels = np.full((len(positions),len(beams)), np.nan)
        for r in source["references"]:
            previous_labels[r["position_id"]] = r["rsrp"]
        for r in source["samples"]:
            previous_labels[r["position_id"]] = r["truth"]
        label_difference = float(np.max(np.abs(raw_labels - previous_labels[eligible])))
        assert np.isfinite(previous_labels[eligible]).all() and label_difference < 1e-12
    raw = encoded(payload, compact=True)
    args.demo_path.parent.mkdir(parents=True, exist_ok=True)
    args.demo_path.write_bytes(raw)
    args.demo_path.with_suffix(args.demo_path.suffix + ".gz").write_bytes(gzip.compress(raw, compresslevel=9, mtime=0))
    assert all(digest(path) == before for path, before in protected_hashes.items())
    save_json(args.output_dir / "verification.json", {
        "passed": True, "cases": verifications, "raw_rows": len(rows) + len(skipped),
        "skipped_xyz_rows": len(skipped), "skipped_xyz_row_ids": skipped, "unique_xyz": len(positions),
        "unique_xy": len(np.unique(positions[:, :2], axis=0)),
        "eligible_positions": len(eligible), "excluded_incomplete_positions": len(excluded),
        "original_map_crosscheck_performed": source is not None,
        "original_map_label_max_difference_db": label_difference,
        "original_benchmark_unchanged": True if protected_hashes else None,
        "original_files_hash_checked": len(protected_hashes),
        "payload_sha256": hashlib.sha256(raw).hexdigest(),
    })
    save_json(args.output_dir / "run.json", {
        "source_run_id": source_run_id, "source_mr_sha256": source_mr_sha256,
        "source_map_sha256": digest(source_map) if source_map.is_file() else None,
        "script_sha256": digest(__file__),
        "python_version": platform.python_version(), "numpy_version": np.__version__,
        "platform": platform.system(), "device": "CPU", "elapsed_seconds": time.perf_counter() - started,
        "case_metrics": {key: item["metrics"] for key, item in payload["cases"].items()},
        "reproduction": "python code/map_demo_cases/map_cases.py --data-dir /path/to/scene --seed 42",
        "seed": args.seed,
        "protocol": "Scattered and compact-XY-disk illustrative holdouts. No method selection or hyperparameter tuning on their targets.",
        "case_protocol": payload["case_protocol"],
        "selection_rules": {key: item["selection_rule"] for key, item in payload["cases"].items()},
    })
    print(f"Independent verification passed. Payload: {len(raw):,} bytes.")


if __name__ == "__main__":
    main()
