"""Prepare one NR cell for RadSplatter. All indices on disk start at one."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


BEAM_COLS = [f"SSB Beam {b} RSRP(dBm)" for b in range(8)]
N_EVAL_BEAMS = 7


def lonlat_to_utm50n(lon, lat):
    from pyproj import Transformer
    return Transformer.from_crs(4326, 32650, always_xy=True).transform(lon, lat)


def bs_xyz(ep, local=False, height_mode="absolute"):
    if local:
        # In the anonymized NR release ep.z is the base of the antenna mast.
        xyz = [ep["x"], ep["y"], float(ep["z"]) + float(ep["antenna_height_m"])]
    else:
        lon, lat = ep.get("surveyed_longitude"), ep.get("surveyed_latitude")
        if lon is None or lat is None:
            lon, lat = ep["longitude"], ep["latitude"]
        x, y = lonlat_to_utm50n(float(lon), float(lat))
        height = ep.get("surveyed_antenna_height_m")
        if height is None:
            height = float(ep["ground_elevation_m"]) + float(ep["antenna_height_m"])
        elif height_mode == "relative":
            height = float(ep["ground_elevation_m"]) + float(height)
        xyz = [x, y, height]
    result = np.asarray(xyz, dtype=np.float64)
    if not np.isfinite(result).all():
        raise ValueError("Invalid base station coordinates or antenna height")
    return result


def aggregate(xyz, beams, resolution):
    # Per-beam arithmetic means in dBm preserve the original aggregation protocol.
    _, inv = np.unique(np.rint(xyz / resolution), axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    counts = np.bincount(inv)
    positions = np.column_stack([np.bincount(inv, weights=v) / counts for v in xyz.T])
    labels = np.full((len(counts), beams.shape[1]), np.nan)
    for i, values in enumerate(beams.T):
        ok = np.isfinite(values)
        hits = np.bincount(inv[ok], minlength=len(counts))
        sums = np.bincount(inv[ok], weights=values[ok], minlength=len(counts))
        np.divide(sums, hits, out=labels[:, i], where=hits > 0)
    return positions, labels


def spatial_split(xyz, block_m, train_ratio, val_ratio, seed):
    blocks, ids = np.unique(np.floor(xyz[:, :2] / block_m), axis=0, return_inverse=True)
    if len(blocks) < 3:
        raise ValueError("Need three or more occupied XY blocks. Reduce --block_m for a small scene.")
    ids = ids.reshape(-1)
    order = np.random.default_rng(seed).permutation(len(blocks))
    n_dev = min(len(order) - 1, max(2, round(len(order) * train_ratio)))
    n_val = min(n_dev - 1, max(1, round(n_dev * val_ratio)))
    groups = (order[n_val:n_dev], order[:n_val], order[n_dev:])
    return [np.flatnonzero(np.isin(ids, selection)) for selection in groups]


def farthest_point_sample(pts, n, seed):
    pts = np.unique(pts, axis=0)
    if len(pts) <= n:
        return pts
    selected = np.empty(n, dtype=np.int64)
    distances = np.full(len(pts), np.inf)
    index = np.random.default_rng(seed).integers(len(pts))
    for i in range(n):
        selected[i] = index
        delta = pts - pts[index]
        np.minimum(distances, np.einsum("ij,ij->i", delta, delta), out=distances)
        index = distances.argmax()
    return pts[selected]


def load_las_xyz(path, limit, seed):
    import laspy
    with laspy.open(path) as reader:
        size = int(reader.header.point_count)
        selected = np.sort(np.random.default_rng(seed).choice(size, min(size, limit), replace=False))
        start, chunks = 0, []
        for chunk in reader.chunk_iterator(500000):
            stop = start + len(chunk)
            indices = selected[selected.searchsorted(start):selected.searchsorted(stop)] - start
            if len(indices):
                chunks.append(np.column_stack([chunk.x[indices], chunk.y[indices], chunk.z[indices]]))
            start = stop
    if not chunks:
        raise ValueError(f"Empty point cloud: {path}")
    points = np.vstack(chunks).astype(np.float64)
    return points[np.isfinite(points).all(axis=1)]


def load_reports(directory, resolution, height_mode):
    config = directory / "ep.json"
    if not config.is_file():
        candidates = list(directory.glob("*-ep.json"))
        if len(candidates) != 1:
            raise ValueError(f"{directory}: expected ep.json or one serving *-ep.json")
        config = candidates[0]
    ep = json.loads(config.read_text(encoding="utf-8-sig"))["ep"]
    source = directory / "MR.csv"
    header = pd.read_csv(source, nrows=0, encoding="utf-8-sig").columns
    local = {"X", "Y", "Z"}.issubset(header)
    axes = list("XYZ") if local else ["Longitude", "Latitude", "Height"]
    ids = ["NR Serving PCI"]
    if "cell_id" in header and "cell_id" in ep:
        ids.append("cell_id")
    columns = axes + ids + BEAM_COLS
    frame = pd.read_csv(source, usecols=columns, encoding="utf-8-sig", low_memory=False)
    frame = frame.apply(pd.to_numeric, errors="coerce")
    for field in ids:
        key = "pci" if field == "NR Serving PCI" else field
        if not frame[field].eq(int(ep[key])).all():
            raise ValueError(f"{field} in {source} does not match {config}")
    xyz = frame[axes].to_numpy(dtype=np.float64)
    if not local:
        xyz[:, 0], xyz[:, 1] = lonlat_to_utm50n(xyz[:, 0], xyz[:, 1])
    beams = frame[BEAM_COLS].to_numpy(dtype=np.float64)
    keep = np.isfinite(xyz).all(axis=1) & np.isfinite(beams[:, :N_EVAL_BEAMS]).any(axis=1)
    if not keep.any():
        raise ValueError("No finite positions with measured serving beams 0–6")
    coords, labels = aggregate(xyz[keep], beams[keep], resolution)
    bs = bs_xyz(ep, local, height_mode)
    return coords - bs, labels, bs, {
        "pci": int(ep["pci"]), "n_raw_rows": len(frame), "n_retained_rows": int(keep.sum()),
        "crs": "local XYZ" if local else "EPSG:32650", "bs_xyz_m": bs.tolist(),
        "height_mode": "z + antenna_height_m" if local else height_mode,
    }


def prepare(cell_dir, out_dir, *, seed=42, n_points=6000, las=None, surveyed_height="absolute",
            coord_round=0.5, block_m=20, train_ratio=0.8, val_ratio=0.125):
    """Build one spatially split scene for both the CLI and the RadioWorld runner."""
    if not (0 < train_ratio < 1 and 0 < val_ratio < 1):
        raise ValueError("train_ratio and val_ratio must be in (0, 1)")
    if n_points < 4 or not all(np.isfinite(x) and x > 0 for x in [block_m, coord_round]):
        raise ValueError("Need at least four points and positive finite spatial scales")
    xyz, labels, bs, meta = load_reports(cell_dir, coord_round, surveyed_height)
    xyz = xyz.astype(np.float32)
    train, val, test = spatial_split(xyz, block_m, train_ratio, val_ratio, seed)
    las_path = las or cell_dir / (cell_dir.name + ".las")
    if las is not None or las_path.is_file():
        candidates = load_las_xyz(las_path, max(20000, n_points), seed) - bs
        source = "las"
    else:
        print("No LAS found. Using only training positions as geometry.")
        candidates = xyz[train]
        source = "training_positions"
    points = farthest_point_sample(candidates, n_points, seed)
    if len(points) < 4:
        raise ValueError("Need four distinct training points or a LAS point cloud")
    world_size = max(50.0, float(max(np.abs(xyz[train]).max(), np.abs(points).max())) * 1.05)
    out = out_dir
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "location.npy", xyz)
    np.save(out / "RSRP_data.npy", labels.astype(np.float32))
    for name, idx in zip(("train", "val", "test"), (train, val, test)):
        np.savetxt(out / f"{name}_index.txt", idx + 1, fmt="%05d")
        meta["n_" + name] = len(idx)
        meta[name + "_targets"] = int(np.isfinite(labels[idx, :N_EVAL_BEAMS]).sum())
    np.savetxt(out / "points.txt", points, fmt="%.8f")
    meta.update(format_version=2, n_samples=len(xyz), n_points=len(points), points_source=source,
                world_size=world_size, seed=seed, block_m=block_m, coord_round=coord_round,
                n_beams_data=8, n_beams_eval=N_EVAL_BEAMS, beam_grid=[2, 4], rsrp_shape=list(labels.shape))
    text = json.dumps(meta, indent=2, allow_nan=False)
    (out / "meta.json").write_text(text + "\n", encoding="utf-8")
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell_dir", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, default=Path("data/675"))
    parser.add_argument("--train_ratio", type=float, default=0.8, help="Fraction reserved for train + validation")
    parser.add_argument("--val_ratio", type=float, default=0.125, help="Validation fraction within development blocks")
    parser.add_argument("--block_m", type=float, default=20)
    parser.add_argument("--coord_round", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_points", type=int, default=6000)
    parser.add_argument("--las", type=Path, help="LAS in the same frame as the input scene")
    parser.add_argument("--surveyed_height", choices=("absolute", "relative"), default="absolute")
    args = parser.parse_args()
    try:
        meta = prepare(**vars(args))
    except (ValueError, FileNotFoundError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps(meta, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
