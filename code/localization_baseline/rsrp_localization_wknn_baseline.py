"""WKNN reference baseline for NR/<scene>/MR.csv localization.

Uses beam RSRP and every available ep field, excluding a_matrix and 3D data.
The small spatial-group holdout is illustrative, not an official data split.
Requires NumPy and scikit-learn. Geographic input also needs pyproj.
"""

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import NearestNeighbors

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from completion_baseline.rsrp_completion_mean_baseline import (
    _number, extract_cells as _extract_cells, read_reports, scene_directories,
)


def build_config_features(catalogue):
    """Encode all ep fields with catalogue-based numeric scaling."""
    fields = sorted({field for ep in catalogue.values() for field in ep})
    numeric_stats = {}
    for field in fields:
        if field in {"pci", "cell_id"} or field.endswith("azimuth_deg"):
            continue
        values = [float(ep[field]) for ep in catalogue.values()
                  if isinstance(ep.get(field), (int, float)) and not isinstance(ep[field], bool)]
        if values:
            numeric_stats[field] = (float(np.mean(values)), float(np.std(values)) or 1.0)

    encoded = {}
    for pci, ep in catalogue.items():
        features = {}
        for field in fields:
            value = ep.get(field)
            if value is None:
                features[f"{field}:missing"] = 1.0
            elif field.endswith("azimuth_deg"):
                angle = math.radians(float(value))
                features[f"{field}:sin"] = math.sin(angle)
                features[f"{field}:cos"] = math.cos(angle)
            elif field in numeric_stats:
                mean, std = numeric_stats[field]
                features[f"{field}:value"] = (float(value) - mean) / std
                features[f"{field}:present"] = 1.0
            else:
                features[f"{field}:category={value}"] = 1.0
        encoded[pci] = features
    return encoded


def fingerprint_features(row, config_features, ep_weight=0.25):
    """Create PCI-aligned radio and observed-cell configuration features."""
    features = {}
    for pci, beams in _extract_cells(row).items():
        if pci not in config_features:
            raise ValueError(f"No ep configuration for observed PCI {pci}")
        prefix = f"cell:{pci}:"
        for beam, rsrp in beams.items():
            features[f"{prefix}beam:{beam}:rsrp"] = (rsrp + 100.0) / 20.0
            features[f"{prefix}beam:{beam}:seen"] = 1.0
        for name, value in config_features[pci].items():
            features[f"{prefix}ep:{name}"] = ep_weight * value
    return features


def weighted_position(distances, positions):
    """Inverse-distance WKNN, averaging exact matches if distance is zero."""
    distances = np.asarray(distances, dtype=float)
    positions = np.asarray(positions, dtype=float)
    if len(distances) == 0 or len(distances) != len(positions):
        raise ValueError("Distances and positions must have the same nonzero length")
    exact = distances <= 1e-12
    if np.any(exact):
        return np.mean(positions[exact], axis=0)
    weights = 1.0 / distances
    return np.average(positions, axis=0, weights=weights)


def _sample_labeled_rows(path, limit, rng):
    """Sample finite, labeled fingerprints uniformly without materializing all reports."""
    selected, eligible, frame = [], 0, None
    for row in read_reports(path):
        if frame is None:
            if {"X", "Y"}.issubset(row):
                frame = "local XY"
            elif {"Longitude", "Latitude"}.issubset(row):
                frame = "EPSG:32650"
            else:
                raise ValueError(f"{path}: expected local X/Y or geographic Longitude/Latitude")
        cols = ("X", "Y") if frame == "local XY" else ("Longitude", "Latitude")
        x, y = (_number(row[c]) for c in cols)
        if x is None or y is None or not _extract_cells(row):
            continue
        if frame == "EPSG:32650" and (abs(x) > 180 or abs(y) > 90):
            continue
        eligible += 1
        sample = row, (x, y)
        if len(selected) < limit:
            selected.append(sample)
        else:
            index = rng.randrange(eligible)
            if index < limit:
                selected[index] = sample
    if len(selected) < 2:
        raise ValueError(f"{path}: need at least two labeled reports with observed beam powers")
    rows, xy = zip(*selected)
    positions = np.asarray(xy, dtype=float)
    if frame == "EPSG:32650":
        from pyproj import Transformer
        project = Transformer.from_crs(4326, 32650, always_xy=True)
        positions = np.column_stack(project.transform(*positions.T))
        if not np.isfinite(positions).all():
            raise ValueError(f"Invalid projected positions in {path}")
    return rows, positions, eligible, frame


def _load_catalogue(directory, observed, frame):
    """Local PCIs are unique only within a scene."""
    paths = [directory / "ep.json", *sorted(directory.glob("*-ep.json"))]
    for name in ("neighbor", "neighbors"):
        paths.extend(sorted((directory / name).glob("*-ep.json")))
    catalogue = {}

    def read(path):
        ep = json.loads(path.read_text(encoding="utf-8-sig"))["ep"]
        pci = int(ep["pci"])
        if pci in catalogue and catalogue[pci] != ep:
            raise ValueError(f"{path}: conflicting configurations for PCI {pci}")
        catalogue[pci] = ep

    for path in paths:
        if path.is_file():
            read(path)
    # Older geographic campus exports stored serving configurations in sibling folders.
    if frame == "EPSG:32650":
        for pci in sorted(observed - catalogue.keys()):
            path = directory.parent / str(pci) / f"{pci}-ep.json"
            if path.is_file():
                read(path)
    missing = observed - catalogue.keys()
    if missing:
        raise ValueError(f"{directory}: missing configurations for PCI {sorted(missing)}")
    return catalogue


def metrics(errors):
    return {"mean_le_m": float(errors.mean()), "median_le_m": float(np.median(errors)),
            "p90_le_m": float(np.percentile(errors, 90)),
            "rmse_loc_m": float(np.sqrt(np.mean(errors ** 2)))}


def evaluate_scene(directory, args):
    rows, positions, eligible, frame = _sample_labeled_rows(
        directory / "MR.csv", args.per_cell, random.Random(args.seed))
    blocks, groups = np.unique(np.floor(positions / 20), axis=0, return_inverse=True)
    if len(blocks) < 2:
        raise ValueError(f"{directory}: need at least two occupied 20 m blocks")
    ref, query = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=args.seed)
                      .split(positions, groups=groups.reshape(-1)))
    observed = {pci for row in rows for pci in _extract_cells(row)}
    catalogue = _load_catalogue(directory, observed, frame)
    config = build_config_features(catalogue)
    features = [fingerprint_features(row, config, args.ep_weight) for row in rows]
    vectorizer = DictVectorizer(sparse=True)
    reference = vectorizer.fit_transform(features[i] for i in ref)
    queries = vectorizer.transform(features[i] for i in query)
    k = min(args.k, len(ref))
    knn = NearestNeighbors(n_neighbors=k, metric="euclidean", algorithm="brute").fit(reference)
    distances, indices = knn.kneighbors(queries)
    predicted = np.array([weighted_position(d, positions[ref[idx]]) for d, idx in zip(distances, indices)])
    errors = np.linalg.norm(predicted - positions[query], axis=1)
    return errors, {"eligible": eligible, "sampled": len(rows), "k": k,
                    "reference_rows": len(ref), "query_rows": len(query), "coordinate_system": frame,
                    "feature_dimensions": reference.shape[1],
                    "ep_fields_used": sorted({key for ep in catalogue.values() for key in ep}),
                    **metrics(errors)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, help="One scene containing MR.csv")
    parser.add_argument("--data-root", type=Path, help="Directory of NR scenes")
    parser.add_argument("--cell", action="append", help="Scene folder under --data-root. Repeat for multiple scenes.")
    parser.add_argument("--per-cell", type=int, default=200)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ep-weight", type=float, default=0.25)
    args = parser.parse_args()
    if args.per_cell < 2 or args.k < 1 or not math.isfinite(args.ep_weight) or args.ep_weight < 0:
        parser.error("Need --per-cell >= 2, --k >= 1 and a finite nonnegative --ep-weight")
    scenes, errors = {}, []
    for directory in scene_directories(parser, args):
        try:
            e, scenes[directory.name] = evaluate_scene(directory, args)
        except (ValueError, KeyError) as exc:
            parser.error(str(exc))
        errors.append(e)
    result = {"method": "WKNN", "seed": args.seed, "ep_weight": args.ep_weight, "k": args.k,
              "reference_rows": sum(s["reference_rows"] for s in scenes.values()),
              "query_rows": sum(map(len, errors)), "cells": scenes, **metrics(np.concatenate(errors))}
    if len(scenes) == 1:
        result.update(next(iter(scenes.values())))
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
