<h2 align="left">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/radioworld-white.png">
    <img src="assets/radioworld.png" align="left" width="80" alt="RadioWorld logo">
  </picture>
  &nbsp;RadioWorld Dataset<br>
  &nbsp;<sup><a href="http://radioworld.net.cn/">radioworld.net.cn</a></sup>
</h2>

RadioWorld combines **10M+** measurements of reference signal received power (RSRP) from LTE and 5G NR networks, a 3D map covering **31.64 km²** in Shenzhen, and calibrated configurations for **1,668 cells**.

<p align="center">
  <img src="assets/acquisition.png" width="100%" alt="Aerial imagery, LiDAR scans, radio measurements and antenna records aligned in a common 3D scene.">
  <br>
  <em>Aerial imagery, LiDAR scans, field measurements and cell configurations share a common spatial reference.</em>
</p>

<details>
<summary><strong>Data collection</strong></summary>

- **3D environment** — Aerial photogrammetry and LiDAR capture buildings, roads and terrain around The Chinese University of Hong Kong, Shenzhen.
- **Radio measurements** — Drive-test phones and scanners recorded signals from commercial LTE and 5G NR networks. NR measurements include beam-level RSRP.
- **Cell configurations** — We checked antenna positions, heights and orientations against aerial imagery and field observations.

The measurement count includes scanner readings without coordinates. Spatial analyses use records with valid positions. The released measurement reports omit timestamps.

</details>

## Data access

Download scenes from the [RadioWorld website](http://radioworld.net.cn/). Please review the [Data Use Agreement](legal/license.md) and [Data Compliance Statement](legal/statement.md) before downloading. Keep measurements and per-record results private.

## Benchmark tasks

The four benchmarks compare training on field measurements with training on ray-tracing simulations. Both approaches use the same held-out field measurements for evaluation.

<p align="center">
  <a href="code/completion_baseline/"><img src="assets/completion-multibeam.png" width="48%" alt="RSRP completion with a hidden beam or cell"></a>
  <a href="code/localization_baseline/"><img src="assets/localization-multibeam.png" width="48%" alt="User localization from multi-cell RSRP fingerprints"></a><br>
  <a href="code/map_baseline/"><img src="assets/map-multibeam.png" width="48%" alt="Radio map construction from sparse beam measurements"></a>
  <a href="code/channel_modeling/"><img src="assets/channel-multibeam.png" width="48%" alt="Localized statistical channel modeling from beam powers and antenna responses"></a>
</p>

| Task | Method | Metrics |
| :--- | :--- | :--- |
| [RSRP completion](code/completion_baseline/) | XGBoost | MAE, RMSE (dB) |
| [User localization](code/localization_baseline/) | Weighted k-NN | Mean, median and P90 error (m) |
| [Radio map construction](code/map_baseline/) | RadSplatter | MAE, RMSE (dB) |
| [Localized statistical channel modeling](code/channel_modeling/) | WNOMP | Round 2 RSRP MAE, RMSE (dB) |

The paper evaluates WNOMP and RF-LSCM for channel modeling. This repository includes only WNOMP for this task because the RF-LSCM project restricts public release of its code.

## Quick start

Follow the [setup and evaluation guide](code/README.md) to run all four tasks on an NR scene. Each task page includes instructions in English and Chinese.

## Citation

If you use RadioWorld, please cite the following manuscript and report the dataset version and scenes used.

**A First Real-Field Large-Scale High-Precision Multi-Modal Dataset for Wireless World Modeling**

<details>
<summary><strong>BibTeX</strong></summary>

```bibtex
@misc{liu2026radioworld,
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

</details>
