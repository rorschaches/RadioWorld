# Radio Map Construction / 无线电地图构建

[English](#english) · [安装与数据格式 / Setup and data](../../README.md#quick-start)

## 中文

使用已知位置的 RSRP 和查询位置的坐标，通过反距离加权插值预测各波束的信号强度。

### 环境与数据

按仓库首页说明安装依赖。从仓库根目录运行以下命令，将 `NR/002` 换为含有 `MR.csv`、`ep.json` 和 `neighbor/` 的场景目录。

```bash
python code/map_baseline/radiomap.py --data-dir NR/002 --output-dir example_results --seed 42
```

### 评测方法

本示例采用反距离加权插值（IDW）。对每个波束，将同一 XYZ 位置的重复测量从 dBm 转为线性功率，求均值后转回 dBm。只保留对场景内每个有效主服波束都有观测的位置。

按 20 m × 20 m 的 XY 空间块划分数据，使用种子 42 留出约 20% 的块作为测试集。对每个查询位置，选取三维空间中最近的 8 个参考位置，参考位置不足 8 个时全部使用。按距离平方的倒数加权，在 dBm 域逐波束预测。测试位置的实测 RSRP 仅用于评分。

### 输出与指标

`example_results/map/` 保存参考位置编号及波束功率、查询预测、数据划分、固定参数和评测指标。按有效位置与波束组合计算平均绝对误差（MAE）和均方根误差（RMSE），单位为 dB。

## English

Predict per-beam RSRP at query locations from nearby reference measurements using inverse-distance weighting.

### Setup and data

Run from the repository root after installing the dependencies. Replace `NR/002` with the scene directory containing `MR.csv`, `ep.json` and `neighbor/`.

```bash
python code/map_baseline/radiomap.py --data-dir NR/002 --output-dir example_results --seed 42
```

### Evaluation

For each beam, average repeated measurements at identical XYZ positions in linear power and convert the result back to dBm. Keep positions with at least one reading for every serving beam observed in the scene.

Use seed 42 to hold out about 20% of the 20 m × 20 m XY blocks. For each query, inverse distance weighting (IDW) selects the eight nearest reference positions in three dimensions, or all positions if fewer are available. It averages each beam's dBm values using inverse-square-distance weights. Held-out RSRP values enter only the scoring step.

Report MAE and root mean squared error (RMSE) in dB across eligible position–beam pairs. Saved outputs under `example_results/map/` include the fixed-method record, reference data, predictions, splits and metrics.
