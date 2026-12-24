"""WKNN reference baseline for NR/<scene>/MR.csv localization.

Uses beam RSRP and every available ep field, excluding a_matrix and 3D data.
The small spatial-group holdout is illustrative, not an official data split.
Coordinates are local XY in metres.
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


# The shared MR parser lives in code/.
if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import add_scene_arguments, extract_cells as _extract_cells, iter_measurements, load_catalogue, scene_directories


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
    """Uniform reservoir sample, keeping memory bounded per cell."""
    selected = []
    eligible = 0
    skipped = []
    for _, _, row in iter_measurements(path, skipped=skipped):
        eligible += 1
        if len(selected) < limit:
            selected.append(row)
        else:
            index = rng.randrange(eligible)
            if index < limit:
                selected[index] = row
    return selected, eligible, len(skipped)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_scene_arguments(parser)
    parser.add_argument("--per-cell", type=int, default=200,
                        help="Uniformly sampled labeled rows per selected cell (default: 200).")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ep-weight", type=float, default=0.25)
    args = parser.parse_args()
    if args.per_cell < 1 or args.k < 1 or args.ep_weight < 0:
        parser.error("--per-cell and --k must be positive; --ep-weight must be nonnegative")
    directories = scene_directories(parser, args)
    catalogue = {}
    rng = random.Random(args.seed)
    rows = []
    counts = {}
    for directory in directories:
        path = directory / "MR.csv"
        configs, _ = load_catalogue(directory)
        for pci, ep in configs.items():
            if pci in catalogue and catalogue[pci] != ep:
                parser.error(f"Conflicting PCI {pci} configurations. Run each scene separately.")
            catalogue[pci] = ep
        sample, eligible, skipped = _sample_labeled_rows(path, args.per_cell, rng)
        rows.extend(sample)
        counts[directory.name] = {"eligible": eligible, "sampled": len(sample), "skipped_xyz_rows": skipped}
    if len(rows) < 2:
        parser.error("At least two labeled MR rows are required")

    positions = np.asarray([(float(row["X"]), float(row["Y"])) for row in rows])
    # A small spatial-group holdout prevents identical coordinates crossing sides.
    groups = [f"{int(x // 20)}:{int(y // 20)}" for x, y in positions]
    if len(set(groups)) < 2:
        parser.error("Need at least two distinct 20 m spatial groups")
    reference_idx, query_idx = next(GroupShuffleSplit(
        n_splits=1, test_size=0.2, random_state=args.seed
    ).split(positions, groups=groups))

    config_features = build_config_features(catalogue)
    fingerprints = [fingerprint_features(row, config_features, args.ep_weight) for row in rows]
    vectors = DictVectorizer(sparse=True).fit_transform(fingerprints)
    k = min(args.k, len(reference_idx))
    neighbor_model = NearestNeighbors(n_neighbors=k, metric="euclidean", algorithm="brute")
    neighbor_model.fit(vectors[reference_idx])
    distances, indices = neighbor_model.kneighbors(vectors[query_idx])
    predictions = np.asarray([
        weighted_position(distance, positions[reference_idx][index])
        for distance, index in zip(distances, indices)
    ])
    errors = np.linalg.norm(predictions - positions[query_idx], axis=1)
    result = {
        "method": "WKNN (RSRP + all ep fields except a_matrix)",
        "ep_fields_used": sorted({field for ep in catalogue.values() for field in ep}),
        "feature_dimensions": vectors.shape[1],
        "coordinate_system": "local XY, metres",
        "k": k, "seed": args.seed, "ep_weight": args.ep_weight,
        "reference_rows": len(reference_idx), "query_rows": len(query_idx),
        "mean_le_m": float(np.mean(errors)),
        "rmse_loc_m": float(np.sqrt(np.mean(errors ** 2))),
        "median_le_m": float(np.median(errors)),
        "cells": counts,
        "note": "Illustrative 20 m spatial-group holdout on sampled rows; not an official split.",
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
