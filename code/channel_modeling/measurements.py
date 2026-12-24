"""Serving-cell beam measurements and antenna responses for WNOMP."""
from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from common import number, sha256

GRID_M = 10
FLOOR_DBM = -140.0
BEAMS = [f"SSB Beam {b} RSRP(dBm)" for b in range(7)]


@dataclass
class Round:
    pci: int
    cell_id: int | None
    frame: str
    origin: np.ndarray
    angles: np.ndarray
    response: np.ndarray
    grids: dict[tuple[int, int], np.ndarray]
    hashes: dict[str, str]


def grid_powers(path, pci, cell_id, geographic):
    """Bin valid measurements by XY and average each beam separately in mW."""
    if geographic:
        from pyproj import Transformer
        project = Transformer.from_crs(4326, 32650, always_xy=True).transform
    axes = ["Longitude", "Latitude"] if geographic else ["X", "Y", "Z"]
    totals, counts = {}, {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader, [])
        required = [*axes, "NR Serving PCI", *BEAMS]
        if cell_id is not None:
            required.append("cell_id")
        missing = set(required) - set(header)
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        x, y = [header.index(a) for a in axes[:2]]
        z = None if geographic else header.index("Z")
        serving = header.index("NR Serving PCI")
        cid = header.index("cell_id") if cell_id is not None else None
        columns = [header.index(key) for key in BEAMS]
        for row in reader:
            if len(row) != len(header):
                raise ValueError(f"{path}:{reader.line_num}: wrong column count")
            if number(row[serving]) != pci or (cid is not None and number(row[cid]) != cell_id):
                raise ValueError(f"{path}:{reader.line_num}: serving cell differs from configuration")
            if z is not None and not math.isfinite(number(row[z])):
                continue
            east, north = number(row[x]), number(row[y])
            if geographic:
                east, north = project(east, north)
            if not (math.isfinite(east) and math.isfinite(north)):
                continue
            key = math.floor(east / GRID_M), math.floor(north / GRID_M)
            for b, col in enumerate(columns):
                dbm = number(row[col])
                if not math.isfinite(dbm) or dbm < FLOOR_DBM:
                    continue
                if key not in totals:
                    totals[key] = np.zeros(len(BEAMS))
                    counts[key] = np.zeros(len(BEAMS), dtype=int)
                totals[key][b] += 10 ** (dbm / 10)
                counts[key][b] += 1
    if not totals:
        raise ValueError(f"{path}: no usable beam measurements")
    return {key: np.divide(totals[key], counts[key], out=np.full(len(BEAMS), np.nan),
                           where=counts[key] > 0) for key in sorted(totals)}


def load_round(directory: Path) -> Round:
    config = directory / "ep.json"
    if not config.is_file():
        candidates = list(directory.glob("*-ep.json"))
        if len(candidates) != 1:
            raise ValueError(f"{directory}: expected ep.json or one serving *-ep.json")
        config = candidates[0]
    doc = json.loads(config.read_text(encoding="utf-8-sig"))
    ep = doc["ep"]
    try:
        response = np.array([doc["a_matrix"][str(b)] for b in range(len(BEAMS))], dtype=float)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{config}: channel modeling requires a_matrix for beams 0–6") from exc
    if (response.shape != (len(BEAMS), 91, 72) or not np.isfinite(response).all()
            or (response < 0).any() or not response.any()):
        raise ValueError(f"{config}: expected a nonnegative, nonzero 7 × 91 × 72 antenna response")

    mr = directory / "MR.csv"
    with mr.open(encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream), [])
    geographic = not {"X", "Y"}.issubset(header)
    prefix = "surveyed_" if geographic else ""
    axes = ("longitude", "latitude", "antenna_height_m") if geographic else ("x", "y", "z")
    origin = np.array([number(ep.get(prefix + name)) for name in axes])
    angles = np.array([number(ep.get(prefix + name)) for name in ("azimuth_deg", "downtilt_deg")])
    pci = int(ep["pci"])
    cell_id = int(ep["cell_id"]) if "cell_id" in ep else None
    if geographic and cell_id is None:
        raise ValueError(f"{config}: missing cell_id for geographic measurements")
    grids = grid_powers(mr, pci, cell_id, geographic)
    return Round(pci, cell_id, "EPSG:32650" if geographic else "local XYZ", origin, angles,
                 response, grids, {"MR.csv": sha256(mr), config.name: sha256(config)})


def load_pair(before_dir, after_dir=None):
    before = load_round(before_dir)
    if after_dir is None:
        return before, None
    after = load_round(after_dir)
    if before.hashes["MR.csv"] == after.hashes["MR.csv"]:
        raise ValueError("Round 2 requires a separate drive test")
    if (before.pci, before.cell_id, before.frame) != (after.pci, after.cell_id, after.frame):
        raise ValueError("Cell identity or coordinate frame differs between rounds")
    if not np.isfinite([before.origin, after.origin]).all() or not np.allclose(
            before.origin, after.origin, rtol=0, atol=1e-7):
        raise ValueError("Both rounds require the same finite antenna origin")
    if not np.isfinite([before.angles, after.angles]).all():
        raise ValueError("Both rounds require antenna azimuth and downtilt")
    if not before.grids.keys() & after.grids.keys():
        raise ValueError("No matching 10 m grids across rounds")
    return before, after


def input_hashes(before, after):
    hashes = {"round1": before.hashes}
    if after is not None:
        hashes["round2"] = after.hashes
    return hashes
