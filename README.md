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

Install NumPy, SciPy and scikit-learn.

```bash
python -m pip install -r code/requirements.txt
```

### Prepare a scene

Replace `NR/002` with your local scene directory.

```text
NR/002/
├── MR.csv             # XYZ and RSRP
├── ep.json            # Serving cell
└── neighbor/
    └── <pci>-ep.json  # Neighbor cell
```

The scripts use local coordinates in metres and match cells by `ep.pci`. No point cloud or mesh is required.

### Run and verify

Run the three baselines on the same scene, then verify their predictions and metrics.

```bash
python code/run_all.py --data-dir NR/002 --seed 42
python code/verify_results.py --data-dir NR/002
```

### Read the results

```text
results/
├── summary.json       # Task metrics
├── verification.json  # Output checks
└── data_audit.json    # Input checks
```

The scripts skip rows with missing or non-finite coordinates. The input audit records their original row IDs.

<details>
<summary><strong>Run the optional map demo</strong></summary>

The demo needs only `MR.csv` and NumPy 1.24 or later. It compares scattered gaps with a single contiguous gap and writes the results to `results/map_demo_cases/`.

```bash
python code/map_demo_cases/map_cases.py --data-dir NR/002 --seed 42
```

</details>

## Experiments

This repository implements three benchmarks from the RadioWorld paper. Each task includes code and a guide in English and Chinese.

<p align="center">
  <a href="assets/completion-multibeam.png"><img src="assets/completion-multibeam.png" width="32%" alt="RSRP completion with a hidden beam or cell"></a>
  <a href="assets/localization-multibeam.png"><img src="assets/localization-multibeam.png" width="32%" alt="User localization from multi-cell RSRP fingerprints"></a>
  <a href="assets/map-multibeam.png"><img src="assets/map-multibeam.png" width="32%" alt="Radio map reconstruction from sparse beam measurements"></a>
</p>

| Task | Method | Metrics |
| :--- | :--- | :--- |
| [RSRP completion](code/completion_baseline/) | Mean visible RSRP | MAE, RMSE (dB) |
| [User localization](code/localization_baseline/) | Weighted k-NN (k = 5) | Mean, median, P90 (m) |
| [Radio map reconstruction](code/map_baseline/) | IDW (k = 8) | MAE, RMSE (dB) |
| [Map demo](code/map_demo_cases/) | IDW by gap type | MAE, RMSE by case (dB) |

Both map experiments use inverse distance weighting (IDW). The demo reports errors separately for scattered and contiguous gaps.

## Citation

**A First Real-Field Large-Scale High-Precision Multi-Modal Dataset for Wireless World Modeling**

If you use RadioWorld, please cite the manuscript and report the dataset version and scenes used.

### BibTeX

```bibtex
@unpublished{liu2026radioworld,
  title  = {A First Real-Field Large-Scale High-Precision Multi-Modal Dataset for Wireless World Modeling},
  author = {Liu, Xiaobo and Li, Xinhao and Li, Lei and Qin, Xinyu and
            Peng, Bingsheng and Wang, Yiheng and Pu, Wenqiang and Xue, Ye and
            Zhu, Guangxu and Shen, Chao and Wei, Zizhuang and You, Weikang and
            Chang, Tsung-Hui and Luo, Zhi-Quan},
  year   = {2026},
  note   = {{RadioWorld} manuscript},
  url    = {http://radioworld.net.cn/}
}
```
