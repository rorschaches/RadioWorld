# User Localization / 用户定位

[English](#english) · [安装与数据格式 / Setup and data](../../README.md#quick-start)

## 中文

根据多小区、多波束 RSRP 和小区配置，用加权 K 近邻法估计终端的二维位置。

### 环境与数据

按仓库首页说明安装依赖。从仓库根目录运行以下命令，将 `NR/002` 换为含有 `MR.csv`、`ep.json` 和 `neighbor/` 的场景目录。

```bash
python code/localization_baseline/localization.py --data-dir NR/002 --output-dir example_results --demo-dir example_demo --seed 42
```

### 评测方法

采用加权 K 近邻（Weighted K-Nearest Neighbours，WKNN）。参考库包含已知位置的 MR，以有效多小区、多波束 RSRP 及关联小区配置编码为特征。在特征空间选择 5 个近邻，以距离倒数加权其二维坐标。存在零距离指纹时，仅在零距离近邻间平均。查询位置不进入特征或近邻搜索。

示例按局部 XY 的 20 m 空间块划分参考集与查询集，固定种子 42。同一位置不跨集合。编码词表只在参考集拟合。保留的查询位置用于最终误差计算和图形对照。此处为空间留出示例，未设置空间缓冲带，也不代表跨场景性能。

### 输出与网页示例

`example_results/localization/` 保存二维预测、真实位置、所选近邻及权重、数据划分和评估指标。定位误差以米为单位，报告均值、中位数和第 90 百分位数（P90）。

网页直接显示预测位置、真实位置和误差连线，可切换查询记录。两种位置采用统一展示高度，该高度不参与二维定位或误差计算。

## English

Estimate the user’s XY coordinates from multi-cell, multi-beam RSRP fingerprints and cell configurations.

### Setup and data

Run from the repository root after installing the dependencies. Replace `NR/002` with the scene directory containing `MR.csv`, `ep.json` and `neighbor/`.

```bash
python code/localization_baseline/localization.py --data-dir NR/002 --output-dir example_results --demo-dir example_demo --seed 42
```

### Evaluation

Weighted K-nearest neighbours (WKNN) encodes valid RSRP measurements and the supplied cell configuration. It selects five neighbours in feature space and averages their known XY coordinates with inverse-distance weights. Exact fingerprint matches are averaged among the zero-distance neighbours only. Query coordinates are excluded from features and neighbour search.

The example holds out 20 m local-XY spatial blocks using seed 42. Repeated positions remain in one subset. The feature vocabulary is fitted on reference records only. Query labels are used for evaluation and visualization. The split has no spatial buffer and does not assess cross-scene generalization.

Report the mean, median and 90th percentile (P90) of localization errors in metres. Predictions, neighbours, weights, split and metrics are saved under `example_results/localization/`.
