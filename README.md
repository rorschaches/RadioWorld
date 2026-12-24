<h2 align="left">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/radioworld-white.png">
    <img src="assets/radioworld.png" align="left" width="80" alt="RadioWorld logo">
  </picture>
  &nbsp;RadioWorld Dataset<br>
  &nbsp;<sup><a href="http://radioworld.net.cn/">radioworld.net.cn</a></sup>
</h2>

RadioWorld pairs **10,719,006** LTE and 5G NR measurements of reference signal received power (RSRP) with a **31.64 km²** 3D map of Shenzhen and configurations for **1,668 cells**.

<p align="center">
  <img src="assets/acquisition.png" width="100%" alt="Aerial imagery, LiDAR scans, radio measurements and antenna records aligned in a common 3D scene.">
  <br>
  <em>Each measurement links a location and time to a 3D scene and network configuration.</em>
</p>

<details>
<summary><strong>How we collect and align the data</strong></summary>

- **Physical environment** — We combine DJI drone imagery with LiDAR scans collected using simultaneous localization and mapping (SLAM) to reconstruct 3D point clouds.
- **Radio measurements** — Drive-test phones and radio scanners record signals from commercial LTE and 5G NR networks. The NR data include RSRP for multiple beams of the serving cell.
- **Network configurations** — We compare operator records with drone imagery and field observations to identify discrepancies in antenna locations, heights and orientations.

Registering these sources in a common spatial and temporal frame supports cross-modal fusion and wireless world modeling.

</details>

The paper evaluates models trained on field measurements and models trained on ray-tracing simulations against the same held-out measurements.

### Data access and use

Additional scenes are available through the RadioWorld website. Review the terms before downloading. Keep measurements and per-record results private.

[Data Compliance Statement](legal/statement.md) · [Data Use Agreement](legal/license.md)

## Quick start

Use **Python 3.10+** on a CPU. Run all commands from the repository root.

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

Install NumPy, SciPy, scikit-learn and pyproj.

```bash
python -m pip install -r code/requirements.txt
```

### Prepare a scene

Replace `NR/002` with your local scene directory.

```text
NR/002/
├── MR.csv             # XYZ and RSRP
├── ep.json            # Serving cell and antenna response (a_matrix)
└── neighbor/
    └── <pci>-ep.json  # Neighbor cell
```

The scripts use local coordinates in metres and match cells by `ep.pci`. Channel modeling also uses the serving cell's `a_matrix`. None of the four CPU baselines requires a point cloud or mesh.

### Run and verify

Run all four tasks on one scene. Channel modeling estimates a sparse angular power spectrum (APS) for each 10 m grid square. Scoring the APS requires a second drive test after antenna adjustment.

```bash
python code/run_all.py --data-dir NR/002 --seed 42
python code/verify_results.py --data-dir NR/002
```

To evaluate all four tasks, supply both rounds for channel modeling. The other tasks still use `NR/002`. The [channel modeling guide](code/channel_modeling/) describes the paired data format.

```bash
python code/run_all.py --data-dir NR/002 --before-cell-dir NR/551 --after-cell-dir NR_post_tuning/551 --seed 42
python code/verify_results.py --data-dir NR/002 --before-cell-dir NR/551 --after-cell-dir NR_post_tuning/551
```

### Read the results

```text
results/
├── summary.json              # Results for all four tasks
├── verification.json         # Output checks
├── data_audit.json           # Input checks
├── completion/
├── localization/
├── map/
└── channel_modeling/
    ├── aps.csv               # Round 1 angular spectra
    ├── predictions.csv       # Matched Round 2 beams, when available
    └── metrics.json          # Grid counts and post-adjustment errors
```

The input audit records which rows lack finite XYZ coordinates in the local scene.

## Experiments

Each of the four tasks in the paper has a CPU baseline and a guide in English and Chinese.

<p align="center">
  <a href="code/completion_baseline/"><img src="assets/completion-multibeam.png" width="48%" alt="RSRP completion with a hidden beam or cell"></a>
  <a href="code/localization_baseline/"><img src="assets/localization-multibeam.png" width="48%" alt="User localization from multi-cell RSRP fingerprints"></a><br>
  <a href="code/map_baseline/"><img src="assets/map-multibeam.png" width="48%" alt="Radio map construction from sparse beam measurements"></a>
  <a href="code/channel_modeling/"><img src="assets/channel-multibeam.png" width="48%" alt="Localized statistical channel modeling from beam powers and antenna responses"></a>
</p>

| Task | CPU baseline | Metrics |
| :--- | :--- | :--- |
| [RSRP completion](code/completion_baseline/) | Mean visible RSRP | MAE, RMSE (dB) |
| [User localization](code/localization_baseline/) | Weighted k-NN (k = 5) | Mean, median, P90 (m) |
| [Radio map construction](code/map_baseline/) | IDW (k = 8) | MAE, RMSE (dB) |
| [Localized statistical channel modeling](code/channel_modeling/) | WNOMP | Round 2 RSRP MAE, RMSE (dB) |

Radio map construction estimates RSRP at unseen locations. Channel modeling estimates how power varies with direction at each location, then predicts RSRP at the same locations after antenna adjustment.

The paper also evaluates XGBoost for completion, RadSplatter for radio map construction and RF-LSCM for channel modeling.

## Citation

**A First Real-Field Large-Scale High-Precision Multi-Modal Dataset for Wireless World Modeling**

If you use RadioWorld, please cite the manuscript and report the dataset version and scenes used.

### BibTeX

```bibtex
@unpublished{liu2026radioworld,
  title  = {A First Real-Field Large-Scale High-Precision Multi-Modal Dataset for Wireless World Modeling},
  author = {},
  year   = {2026},
  note   = {{RadioWorld} manuscript},
  url    = {http://radioworld.net.cn/}
}
```
