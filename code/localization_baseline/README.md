# User Localization / 用户定位

[English](#english) · [安装与数据格式 / Setup and data](../../README.md#quick-start)

[任务定义与独立脚本 / Task definition and standalone script](TASK.md)

## 中文

根据多小区、多波束 RSRP 和小区配置，用加权 K 近邻法估计终端的二维位置。

### 环境与数据

按仓库首页说明安装依赖。从仓库根目录运行以下命令，将 `NR/002` 换为含有 `MR.csv`、`ep.json` 和 `neighbor/` 的场景目录。

```bash
python code/localization_baseline/localization.py --data-dir NR/002 --output-dir example_results --demo-dir example_demo --seed 42
```

下方独立脚本支持局部 XY 和校园经纬度数据，默认每个场景最多抽取 200 条有效指纹。可指定 `--data-root NR --cell 002 --cell 050`，每个场景分别划分、匹配工参和定位。上方导出程序使用场景中全部拥有完整 XYZ 和有效指纹的记录。

```bash
python code/localization_baseline/rsrp_localization_wknn_baseline.py --data-dir NR/002 --per-cell 200 --k 5 --seed 42
```

### 评测方法

采用加权 k 近邻（WKNN）。参考库包含已知位置的测量记录，以多小区、多波束 RSRP 及关联小区配置编码为特征。在特征空间选择最近的至多 5 个邻居，以距离倒数加权其二维坐标。存在零距离指纹时，仅在零距离近邻间平均。查询位置不进入特征或近邻搜索。

示例按 20 m × 20 m 的 XY 空间块划分数据，随机种子为 42。约 20% 的块用于查询，其余用于建立参考库。同一位置不跨集合。特征词表只在参考集拟合。论文中的定位实验使用 10% 的样本训练、90% 的样本评测，两种划分下的结果不能直接比较。

### 输出与指标

`example_results/localization/` 保存二维预测、真实位置、所选近邻及权重、数据划分和评估指标。定位误差以米为单位，报告均值、中位数和第 90 百分位数（P90）。

`example_demo/` 保存逐条查询记录的 JSON 文件及其 gzip 压缩副本。

## English

Estimate the user’s XY coordinates from multi-cell, multi-beam RSRP fingerprints and cell configurations.

### Setup and data

Run from the repository root after installing the dependencies. Replace `NR/002` with the scene directory containing `MR.csv`, `ep.json` and `neighbor/`.

```bash
python code/localization_baseline/localization.py --data-dir NR/002 --output-dir example_results --demo-dir example_demo --seed 42
```

The standalone script below accepts local XY and geographic campus data. It samples up to 200 eligible fingerprints per scene by default. Use `--data-root NR --cell 002 --cell 050` to evaluate two scenes independently. The export runner above uses every fingerprint with measured signals and complete local XYZ.

```bash
python code/localization_baseline/rsrp_localization_wknn_baseline.py --data-dir NR/002 --per-cell 200 --k 5 --seed 42
```

### Evaluation

Weighted K-nearest neighbours (WKNN) encodes valid RSRP measurements and the supplied cell configuration. It selects up to five neighbours in feature space and averages their known XY coordinates with inverse-distance weights. Exact fingerprint matches are averaged among the zero-distance neighbours only. Query coordinates are excluded from features and neighbour search.

The example reserves about 20% of the 20 m × 20 m XY blocks for queries using seed 42. All records at one location stay together. Only reference records determine the feature vocabulary. The paper uses 10% of samples for training and 90% for evaluation, so the two protocols yield different reference sets.

Report the mean, median and 90th percentile (P90) of localization errors in metres. The script saves predictions, neighbours, weights, split and metrics under `example_results/localization/`. It also writes per-query data to `example_demo/localization.json` and a gzip-compressed copy.
