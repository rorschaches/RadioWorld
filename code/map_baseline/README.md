# Radio Map Reconstruction / 无线电地图重建

[English](#english) · [安装与数据格式 / Setup and data](../../README.md#quick-start)

## 中文

使用已知位置的 RSRP 和查询位置的坐标，通过反距离加权插值预测各波束的信号强度。

### 环境与数据

按仓库首页说明安装依赖。从仓库根目录运行以下命令，将 `NR/002` 换为含有 `MR.csv`、`ep.json` 和 `neighbor/` 的场景目录。

```bash
python code/map_baseline/radiomap.py --data-dir NR/002 --output-dir example_results --demo-dir example_demo --seed 42
```

### 评测方法

采用反距离加权插值（Inverse Distance Weighting，IDW）。同一 XYZ 位置的重复波束测量先从 dBm 转为线性功率，求均值后转回 dBm。地图评测只保留每个有效主服波束都至少有一次观测的位置。以三维空间中最近的 8 个参考位置为邻域，使用距离平方反比作为权重，在 dBm 域计算各波束预测。

示例按 20 m 的 XY 空间块留出 20% 的块作为测试集，种子为 42。IDW 的近邻数和距离权重在本场景评测前固定，没有使用本场景进行方法选择或参数搜索。测试 RSRP 不参与预测。平均绝对误差（Mean Absolute Error，MAE）在预测完成后计算。

### 输出与网页示例

`example_results/map/` 保存固定方法记录、参考位置、查询预测、划分和指标。按有效位置与波束组合计算 MAE 和均方根误差（RMSE），单位为 dB。

以上评测方法和命令对应空间分块评测。网页的交互示例另提供随机位置缺测和紧凑圆形区域缺测两种设置，分别重新计算预测。其划分、代码和指标见地图缺测示例，不与本节结果混用。

## English

Predict per-beam RSRP at query locations from nearby reference measurements using inverse-distance weighting.

### Setup and data

Run from the repository root after installing the dependencies. Replace `NR/002` with the scene directory containing `MR.csv`, `ep.json` and `neighbor/`.

```bash
python code/map_baseline/radiomap.py --data-dir NR/002 --output-dir example_results --demo-dir example_demo --seed 42
```

### Evaluation

Inverse-distance weighting (IDW) averages repeated measurements at identical XYZ positions in linear power before converting them back to dBm. For each query, it selects eight nearest reference positions in three dimensions and uses inverse-square-distance weights to average their dBm labels beam by beam.

A 20 m XY block split holds out 20% of blocks with seed 42. IDW and its parameters are fixed before evaluating this scene. No method selection or parameter search uses this scene. The mean absolute error (MAE) is calculated after prediction. Keep positions with at least one observation for each active serving beam. Use the held-out RSRP values only for scoring.

Report MAE and root mean squared error (RMSE) in dB across eligible position–beam pairs. Saved outputs under `example_results/map/` include the fixed-method record, reference data, predictions, splits and metrics.

The protocol and command above describe the spatial-block benchmark. The interactive viewer provides separate scattered-location and compact circular-region holdout examples, each with recomputed predictions. Their splits, code, and metrics are documented in the map demo guide and should be reported separately from this benchmark.
