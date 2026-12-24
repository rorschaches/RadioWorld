# RSRP Completion / RSRP 补全

[English](#english) · [安装与数据格式 / Setup and data](../../README.md#quick-start)

## 中文

隐藏一个已测波束或一个小区，用其余可见的 RSRP 估计缺失值。

### 环境与数据

按仓库首页说明安装依赖。从仓库根目录运行以下命令，将 `NR/002` 换为含有 `MR.csv`、`ep.json` 和 `neighbor/` 的场景目录。

```bash
python code/completion_baseline/completion.py --data-dir NR/002 --output-dir example_results --demo-dir example_demo --seed 42
```

### 评测方法

分别评估波束级和小区级补全。波束级隐藏目标小区中的一个有效波束，并用该小区其余可见波束的 dBm 算术均值预测。小区级隐藏一个目标小区的全部有效波束，并用其他小区全部可见波束的 dBm 均值预测每个目标。该方法无需训练。

固定种子 42 用于复现示例掩码。这只是本示例的设置，不是任务对所有实验的统一要求。原始空值不参与评分。同一条 MR 的两类掩码独立生成。此处对全部满足条件的记录计算结果，不将其解释为训练模型的独立测试表现。

### 输出与网页示例

`example_results/completion/` 保存逐目标预测、掩码和评测指标，包括平均绝对误差（Mean Absolute Error，MAE）与均方根误差（Root Mean Squared Error，RMSE）。`example_demo/` 保存用于交互展示的 JavaScript 对象表示法（JavaScript Object Notation，JSON）数据及其 gzip 压缩版本。网页直接显示随附的预计算结果，无需在浏览器中训练。

波束级和小区级补全分别统计 MAE 与 RMSE，单位为 dB。网页直接对照所选小区的预测与实测真值，可切换补全类型、记录和小区。小区选择仅改变展示内容，预测仍使用符合任务设置的全部可见观测。

## English

Estimate a hidden beam or cell from the remaining RSRP measurements in the same report.

### Setup and data

Run from the repository root after installing the dependencies. Replace `NR/002` with the scene directory containing `MR.csv`, `ep.json` and `neighbor/`.

```bash
python code/completion_baseline/completion.py --data-dir NR/002 --output-dir example_results --demo-dir example_demo --seed 42
```

### Evaluation

The beam track hides one valid beam and uses the mean dBm value of the remaining visible beams in that cell. The cell track hides every valid beam in one target cell and uses the mean of all visible beam values from the other cells. No training is required. Seed 42 reproduces the example masks. It is not a universal task requirement. Native missing values are excluded from evaluation.

For each track, report the mean absolute error (MAE) and root mean squared error (RMSE) in dB over eligible measurements. Per-target predictions, masks and metrics are saved under `example_results/completion/`.

The viewer displays precomputed predictions alongside measured ground truth for the selected cell, with controls for the completion setting, record, and cell. Cell selection changes only the view, while predictions continue to use all visible observations permitted by the task setting.
