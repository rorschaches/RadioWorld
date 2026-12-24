"""Estimate a per-grid APS from Round 1 and optionally score post-adjustment RSRP."""
from __future__ import annotations

import argparse
from pathlib import Path

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.optimize import nnls

from channel_modeling.measurements import BEAMS, FLOOR_DBM, GRID_M, input_hashes, load_pair
from common import content_id, power_metrics, save_csv, save_json

# Adapted from the WNOMP baseline in the RadioWorld channel modeling package.
# See CODE_LICENSE.txt. Scaling powers by 100 dB improves NNLS conditioning.
POWER_SCALE = 1e10
PRIOR_WEIGHT = 1e-5


def fit_aps(response, powers):
    """Weighted non-negative OMP. Return active angular bins and unscaled mW."""
    valid = np.isfinite(powers)
    design = response[valid].reshape(valid.sum(), -1)
    y = powers[valid] * POWER_SCALE
    norms = np.linalg.norm(design, axis=0)
    bins = np.flatnonzero(norms > 0)
    if not len(bins):
        raise ValueError("No usable angular directions for the measured beams")
    normalized = design[:, bins] / norms[bins]
    prior = norms[bins] / np.linalg.norm(norms[bins])
    selected = np.zeros(len(bins), dtype=bool)
    residual = y
    for _ in range(min(len(y), len(bins))):
        correlation = np.einsum("ij,i->j", normalized, residual)
        if correlation[~selected].max() <= 0:
            break
        score = correlation / np.linalg.norm(correlation) + PRIOR_WEIGHT * prior
        score[selected] = -np.inf
        selected[score.argmax()] = True
        support = design[:, bins[selected]]
        weights, _ = nnls(support, y, maxiter=1000)
        residual = y - support @ weights
    if not selected.any():
        raise ValueError("WNOMP could not recover any positive angular power")
    active = weights > 0
    return bins[selected][active], weights[active] / POWER_SCALE


def aligned_response(response, first_angles, second_angles):
    """Express Round 2 in the Round 1 angular frame using the benchmark bin shifts."""
    az, tilt = (np.rint(first_angles / [5, 2]) - np.rint(second_angles / [5, 2])).astype(int)
    alpha = (np.arange(72) + az) % 72
    beta = (np.arange(91) + tilt) % 91
    return response[:, beta[:, None], alpha[None, :]].reshape(len(BEAMS), -1)


def run(before, after, output_dir):
    # Fit every Round 1 grid independently of Round 2 coverage and signal levels.
    spectra = {grid: fit_aps(before.response, powers) for grid, powers in before.grids.items()}
    metrics = {"pci": before.pci, "cell_id": before.cell_id, "frame": before.frame,
               "grid_size_m": GRID_M, "before_grids": len(spectra), "targets": 0,
               "evaluation": "APS only"}
    records = []
    if after is not None:
        response = aligned_response(after.response, before.angles, after.angles)
        matched = sorted(spectra.keys() & after.grids.keys())
        for grid in matched:
            bins, weights = spectra[grid]
            predicted = 10 * np.log10(np.maximum(response[:, bins] @ weights, 10 ** (FLOOR_DBM / 10)))
            measured = after.grids[grid]
            for beam in np.flatnonzero(np.isfinite(measured)):
                truth = 10 * np.log10(measured[beam])
                records.append((*grid, beam, truth, predicted[beam], predicted[beam] - truth))
        metrics.update(evaluation="Round 2 RSRP", after_grids=len(after.grids),
                       matched_grids=len(matched), before_angles_deg=before.angles.tolist(),
                       after_angles_deg=after.angles.tolist())
        metrics.update(power_metrics([r[3] for r in records], [r[4] for r in records]))

    out = output_dir / "channel_modeling"
    save_csv(out / "aps.csv", ["grid_x", "grid_y", "beta_index", "alpha_index", "power_mw"],
             ((*grid, *divmod(int(index), 72), weight)
              for grid, (bins, weights) in spectra.items() for index, weight in zip(bins, weights)))
    save_csv(out / "predictions.csv",
             ["grid_x", "grid_y", "beam", "truth_dbm", "prediction_dbm", "error_db"], records)
    save_json(out / "metrics.json", metrics)
    inputs = input_hashes(before, after)
    save_json(out / "inputs.json", inputs)
    return {"task_id": "channel_modeling", "method": "WNOMP",
            "split_id": content_id(inputs), "metrics": metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before-cell-dir", "--data-dir", type=Path, required=True,
                        help="Round 1 cell directory with MR.csv and an antenna matrix")
    parser.add_argument("--after-cell-dir", type=Path, help="Round 2 after reconfiguration")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    before, after = load_pair(args.before_cell_dir, args.after_cell_dir)
    print(run(before, after, args.output_dir)["metrics"])


if __name__ == "__main__":
    main()
