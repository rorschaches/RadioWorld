# RSRP Completion / RSRP 补全

[English](#english) · [安装与数据格式 / Setup and data](../../README.md#quick-start)

[任务定义与独立脚本 / Task definition and standalone script](TASK.md)

## 中文

隐藏一个已测波束或一个小区，用其余可见的 RSRP 估计缺失值。

### 环境与数据

按仓库首页说明安装依赖。从仓库根目录运行以下命令，将 `NR/002` 换为含有 `MR.csv`、`ep.json` 和 `neighbor/` 的场景目录。

```bash
python code/completion_baseline/completion.py --data-dir NR/002 --output-dir example_results --demo-dir example_demo --seed 42
```

如果只想查看补全指标，可用下方独立脚本。它只读取 `MR.csv`，会保留缺少坐标但有有效信号的记录。上方导出程序和四任务入口要求完整 XYZ，因此两种入口的记录数可能不同。

```bash
python code/completion_baseline/rsrp_completion_mean_baseline.py --data-dir NR/002 --seed 42
```

### 评测方法

分别评估波束级和小区级补全。波束级隐藏目标小区中的一个有效波束，并用该小区其余可见波束的 dBm 算术均值预测。小区级隐藏一个目标小区的全部有效波束，并用其他小区全部可见波束的 dBm 均值预测每个目标。该方法无需训练。

随机种子 42 用于复现掩码。两类掩码独立生成，原始空值不参与评分。波束级评测要求记录中至少有一个小区包含两个有效波束，小区级评测要求至少有两个小区包含有效观测。

### 输出与指标

`example_results/completion/` 保存掩码、逐目标预测和评测指标。波束级和小区级分别统计平均绝对误差（MAE）与均方根误差（RMSE），单位为 dB。`example_demo/` 保存逐条记录的 JSON 文件及其 gzip 压缩副本。

## English

Estimate a hidden beam or cell from the remaining RSRP measurements in the same report.

### Setup and data

Run from the repository root after installing the dependencies. Replace `NR/002` with the scene directory containing `MR.csv`, `ep.json` and `neighbor/`.

```bash
python code/completion_baseline/completion.py --data-dir NR/002 --output-dir example_results --demo-dir example_demo --seed 42
```

For a metrics-only run, use the standalone script below. It reads just `MR.csv` and retains valid signals even when positions are missing. The export and four-task runners require complete XYZ, so the record counts may differ.

```bash
python code/completion_baseline/rsrp_completion_mean_baseline.py --data-dir NR/002 --seed 42
```

### Evaluation

The beam track selects a cell with at least two observed beams, hides one beam and averages the remaining dBm values in that cell. The cell track requires observations from at least two cells. It hides one cell and predicts each of its measured beams using the mean dBm value across all visible beams in the other cells.

The two tracks generate masks independently. Seed 42 reproduces the example masks. The method requires no training and scores only originally observed values.

For each track, report the mean absolute error (MAE) and root mean squared error (RMSE) in dB over eligible measurements. Per-target predictions, masks and metrics are saved under `example_results/completion/`.

The script also writes per-record data to `example_demo/completion.json` and a gzip-compressed copy.
