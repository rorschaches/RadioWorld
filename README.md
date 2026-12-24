<h2 align="left">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/radioworld-white.png">
    <img src="assets/radioworld.png" align="left" width="80" alt="RadioWorld logo">
  </picture>
  &nbsp;RadioWorld Dataset<br>
  &nbsp;<sup><a href="http://radioworld.net.cn/">radioworld.net.cn</a></sup>
</h2>

RadioWorld combines **10,719,006** measurements of reference signal received power (RSRP) from LTE and 5G NR networks, a 3D map covering **31.64 km²** in Shenzhen, and calibrated configurations for **1,668 cells**.

<p align="center">
  <img src="assets/acquisition.png" width="100%" alt="Aerial imagery, LiDAR scans, radio measurements and antenna records aligned in a common 3D scene.">
  <br>
  <em>We align georeferenced radio measurements with the 3D scene and the corresponding cell configurations.</em>
</p>

<details>
<summary><strong>How we collect and align the data</strong></summary>

- **Physical environment** — We combine DJI drone imagery with LiDAR scans collected using simultaneous localization and mapping (SLAM) to reconstruct 3D point clouds.
- **Radio measurements** — Drive-test phones and radio scanners record signals from commercial LTE and 5G NR networks. The NR data include RSRP for multiple beams of the serving cell.
- **Network configurations** — We compare operator records with drone imagery and field observations to identify discrepancies in antenna locations, heights and orientations.

The measurement count includes scanner readings without coordinates. Spatial analyses use only records with valid positions. The published `MR.csv` files omit timestamps.

</details>

## Data access and use

Download scenes from the [RadioWorld website](http://radioworld.net.cn/). Review the terms before downloading and keep measurements and per-record results private.

[Data Compliance Statement](legal/statement.md) · [Data Use Agreement](legal/license.md)

## Experiments

The paper compares models trained on field measurements with models trained on ray-tracing simulations. Both groups are evaluated on the same held-out field measurements.

The table lists the methods available in this repository. Select a task for code and instructions in English and Chinese.

<p align="center">
  <a href="code/completion_baseline/"><img src="assets/completion-multibeam.png" width="48%" alt="RSRP completion with a hidden beam or cell"></a>
  <a href="code/localization_baseline/"><img src="assets/localization-multibeam.png" width="48%" alt="User localization from multi-cell RSRP fingerprints"></a><br>
  <a href="code/map_baseline/"><img src="assets/map-multibeam.png" width="48%" alt="Radio map construction from sparse beam measurements"></a>
  <a href="code/channel_modeling/"><img src="assets/channel-multibeam.png" width="48%" alt="Localized statistical channel modeling from beam powers and antenna responses"></a>
</p>

| Task | Method | Metrics |
| :--- | :--- | :--- |
| [RSRP completion](code/completion_baseline/) | [XGBoost](code/completion_baseline/baseline_xgb_gzs.py) | MAE, RMSE (dB) |
| [User localization](code/localization_baseline/) | [Weighted k-NN](code/localization_baseline/baseline_knn_loc.py) (k = 5) | Mean, median, P90 error (m) |
| [Radio map construction](code/map_baseline/) | **RadSplatter** | MAE, RMSE (dB) |
| [Localized statistical channel modeling](code/channel_modeling/) | WNOMP | Round 2 RSRP MAE, RMSE (dB) |

The paper evaluates WNOMP and RF-LSCM for channel modeling. Because the RF-LSCM project restricts public release of its source code, **we currently share only the WNOMP implementation for this task**.

XGBoost estimates hidden RSRP values from visible cell and beam measurements. The [completion guide](code/completion_baseline/) includes the 20%–80% cell masking sweep. Weighted k-NN uses 10% of eligible reports for the reference set and evaluates the remaining 90%. The [localization guide](code/localization_baseline/) explains how the reference set is sampled.

## Quick start

Use **Python 3.10+** and run the commands from the repository root. We recommend a CUDA-enabled PyTorch build for RadSplatter. To run on a CPU, add `--map-gpu -1` to the training command.

<details>
<summary><strong>Virtual environment setup</strong> (optional)</summary>

**Linux or macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

</details>

Install the dependencies using the command below. The [tested versions](code/requirements-tested.txt) are also available.

```bash
python -m pip install -r code/requirements.txt
```

### Prepare a scene

Replace `NR/002` with the path to an anonymized NR scene. Keep the measurement report and cell configurations together.

```text
NR/002/
├── MR.csv             # Local XYZ in metres and beam RSRP in dBm
├── ep.json            # Serving cell and antenna response (a_matrix)
├── 002.las             # Optional aligned point cloud for RadSplatter
└── neighbor/
    └── <pci>-ep.json  # One configuration per observed neighbor
```

The scripts match cells by `ep.pci` within each scene. WNOMP also needs the serving cell's `a_matrix`. RadSplatter automatically reads `<scene>.las` when available. Without a point cloud it initializes geometry from training locations only. No task requires a mesh.

### Run and verify

The quick check uses 10 trees per XGBoost regressor and five RadSplatter steps. Remove `--xgb-trees 10 --map-iterations 5` to use the defaults of 800 trees and 20,000 steps. Results from a single scene and short runs are intended for checking the code. The paper uses a separate multi-cell dataset and experimental split.

With **one round** of measurements, the first three tasks report prediction errors. WNOMP estimates an angular power spectrum (APS) for each 10 m grid square with valid measurements.

```bash
python code/run_all.py --data-dir NR/002 --seed 42 --xgb-trees 10 --map-iterations 5
python code/verify_results.py --data-dir NR/002
```

To evaluate channel modeling, supply **two rounds** of drive tests from the same cell before and after antenna adjustment. WNOMP fits the APS using Round 1 and predicts Round 2 RSRP at matching locations. The other tasks still use `NR/002`. See the [paired data format](code/channel_modeling/README.md#inputs).

```bash
python code/run_all.py --data-dir NR/002 --before-cell-dir NR/551 --after-cell-dir NR_post_tuning/551 --seed 42 --xgb-trees 10 --map-iterations 5
python code/verify_results.py --data-dir NR/002 --before-cell-dir NR/551 --after-cell-dir NR_post_tuning/551
```

### Read the results

Start with `results/summary.json` for all four tasks. After verification, check `results/verification.json` for `"passed": true`. The input audit in `results/data_audit.json` lists local records skipped because of missing or non-finite coordinates.

Each task saves its outputs under `results/` in `completion/`, `localization/`, `map/` or `channel_modeling/`. The verification script also reads the completion and localization exports in `demo/data/`. Keep both directories until verification finishes. Verification reloads the XGBoost regressors and the selected RadSplatter checkpoint. It also repeats the k-NN search after changing query coordinates to check that location labels stay out of the fingerprints.

## Citation

**A First Real-Field Large-Scale High-Precision Multi-Modal Dataset for Wireless World Modeling**

If you use RadioWorld, please cite the manuscript and report the dataset version and scenes used.

### BibTeX

```bibtex
@misc{liu2026radioworld,
  title  = {A First Real-Field Large-Scale High-Precision Multi-Modal Dataset for Wireless World Modeling},
  year   = {2026},
  note   = {{RadioWorld} manuscript},
  url    = {http://radioworld.net.cn/}
}
```
