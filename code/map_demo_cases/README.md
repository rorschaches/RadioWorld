# Map Demo Cases / 地图缺测示例

[English](#english) · [安装与数据格式 / Setup and data](../../README.md#quick-start)

## 中文

### 数据与用途

本示例使用测量报告（Measurement Report，MR），展示参考信号接收功率（Reference Signal Received Power，RSRP）在两种测量缺失分布下的重建结果。通过移除部分已测位置的信号模拟随机位置缺测与连续区域缺测。场景显示所选波束的预测信号，右侧按小区和波束排列结果，并显示当前位置、当前波束的预测、实测真值与绝对误差。被移除的测量只用于评测，不作为预测输入。原本缺失的测量另行标记。

同一 XYZ 位置的重复测量按波束转为线性功率，求均值后转回 dBm。每个有效主服波束都至少有一次观测的位置才参与地图评测。

任务页的主要示例指标使用 20 m 空间分块评测。这里的两种展示另行保存划分和结果，不与分块指标混报。

### 两种模拟缺测规则

以精确 `(X, Y)` 分组，同一水平位置的全部高度取值进入同一集合。

- **随机位置缺测：**使用 NumPy `default_rng(42)`，不放回地选取 20% 的位置组，数量向上取整。其余位置作为参考集。
- **连续区域缺测：**先计算可用水平位置的 X、Y 坐标中位数，再取距离该中位数坐标最近的实测位置为圆心。圆的半径取到第 $\lceil 0.2N \rceil$ 个最近水平位置的距离，其中 $N$ 是可用水平位置组数。移除圆内和圆周边界上的全部测量，同一 XY 的全部高度取值一并移除。

两种规则仅使用坐标，均未设置额外空间缓冲带。圆心和半径不依据 RSRP 数值或预测误差选择。参考位置与查询位置不重叠。

### 插值方法与评测

两个示例采用反距离加权（Inverse Distance Weighting，IDW）。每个查询位置选取三维欧氏距离最近的 8 个参考位置，以距离平方反比归一化权重，对各波束的 dBm 值求加权平均。方法和参数在评测前固定，没有使用查询真值调参。查询信号在预测完成后聚合，只用于评分和图形对照。

平均绝对误差（Mean Absolute Error，MAE）和均方根误差（Root Mean Squared Error，RMSE）按全部查询位置与有效波束组合计算。

两种设置的查询位置不同。误差差异用于观察测量位置分布的影响，不是不同算法的性能比较。

### 运行与输出

使用 Python 3.10 或更高版本。在仓库根目录运行以下命令。如果已经安装了完整基线环境，可以跳过 NumPy 安装步骤。

```bash
python -m pip install -r code/map_demo_cases/requirements.txt
python code/map_demo_cases/map_cases.py --data-dir NR/002 --seed 42
```

将 `NR/002` 替换为本地场景数据目录。脚本仅需其中的 `MR.csv`，不读取点云、三维模型或小区配置。

输入摘要在运行时计算并保存。如果目录中有 `demo/data/map.json`，脚本还会检查其测量摘要、全局位置索引和聚合标签。可用 `--source-map /path/to/map.json` 显式指定核对文件。没有该文件时，脚本会直接读取场景测量。

- `demo/data/map_cases.json` 和 `.json.gz` 保存浏览器数据。
- `results/map_demo_cases/{scattered,segment}/` 保存 `split.json`、`metrics.json`、`reference_labels.csv`、`predictions.csv` 和 `neighbors.csv`。
- `results/map_demo_cases/verification.json` 与 `run.json` 保存独立复核、输入与代码摘要、环境和运行时间。

`position_id` 指向全部唯一 XYZ 的字典序索引。`rsrp`、`truth` 和 `prediction` 的数组元素按 `valid_beams` 排列。`selection_rule` 记录区域形状、圆心、半径与边界规则。`case_protocol` 和 `generator_sha256` 标识示例协议与生成代码。切换设置时，参考测量、查询预测和指标一并切换。当前位置与波束的绝对误差为预测 RSRP 与实测真值之差的绝对值。示例底部显示全部查询位置与有效波束的汇总指标。

独立复核使用 Python 距离计算和求和，逐一重算全部近邻、权重与预测，并从预测文件重算总体和逐波束指标。复核结果保存在 `results/map_demo_cases/verification.json`。

## English

### Data and purpose

This example uses measurement reports (MRs) to show reference signal received power (RSRP) map reconstruction under two missing-measurement patterns. Scattered missing locations and Missing region simulate absent measurements by removing signals from selected measured positions. The scene displays predicted signal for the selected beam. The panel arranges results by cell and beam and shows the prediction, measured ground truth, and absolute error for the current position–beam pair. Removed measurements are used only for evaluation and never as prediction inputs. Originally missing measurements are marked separately.

At each unique XYZ position, average repeated observations of each beam in linear power and convert the result back to dBm. Keep positions with at least one observation for every active serving beam.

The task page's primary example uses a 20 m spatial-block evaluation. These two additional demonstrations have separate splits and results, which must be reported separately.

### Simulated missing-measurement rules

Records are grouped by exact `(X, Y)`, keeping all height variants of a horizontal position in one subset.

- **Scattered missing locations:** NumPy `default_rng(42)` selects 20% of position groups without replacement, rounding upward. Remaining positions form the reference set.
- **Missing region:** compute the coordinate-wise median of eligible XY positions, then select the nearest measured XY as the centre. Set the radius to the distance of the $\lceil 0.2N \rceil$-th nearest horizontal position, where $N$ is the number of eligible XY groups. Remove every measurement inside or on the disk, including all height variants of each XY.

Both rules use coordinates only, with no additional spatial guard buffer. Neither the centre nor the radius is selected using RSRP values or prediction errors. Reference and query positions are disjoint.

### Interpolation and evaluation

Both cases use inverse-distance weighting (IDW). Each query selects eight reference positions with the smallest three-dimensional Euclidean distances. Normalized inverse-square-distance weights average their dBm values beam by beam. Method and parameters are fixed before evaluation. Query signal labels are aggregated only after prediction for scoring and visual comparison.

Mean absolute error (MAE) and root mean squared error (RMSE) are calculated across every query-position and active-beam pair.

The query positions differ between cases. The errors illustrate the influence of measurement placement rather than comparing algorithms.

### Reproduction and outputs

Use Python 3.10 or later and NumPy 1.24 or later. The demo reads only `MR.csv`. Run the commands from the repository root, replacing `NR/002` with the directory containing that file. Skip the installation step if you already set up the shared environment.

```bash
python -m pip install -r code/map_demo_cases/requirements.txt
python code/map_demo_cases/map_cases.py --data-dir NR/002 --seed 42
```

The input checksum is computed and saved at runtime. When `demo/data/map.json` is available, the script also checks its source checksum, global position indexing, and aggregated labels. Use `--source-map /path/to/map.json` to select an explicit comparison file. The standalone script works without this optional file.

Browser data are saved to `demo/data/map_cases.json` and its `.json.gz` copy. Each case directory under `results/map_demo_cases/` contains the exact split, metrics, reference labels, per-target predictions, and nearest references with weights. `verification.json` and `run.json` record independent verification, checksums, dependencies, and timing.

Global `position_id` indexes all unique XYZ positions in lexicographic order. Signal arrays follow `valid_beams`. `selection_rule` records the geometry, centre, radius and boundary rule. `case_protocol` and `generator_sha256` identify the example protocol and generator. Switching cases switches reference measurements, predictions, and statistics together. The current position–beam absolute error is the absolute difference between its predicted and measured RSRP. Aggregate metrics across all query positions and active beams appear below the example.

A separate Python distance-and-summation implementation recomputes every neighbour, weight, and prediction. Overall and per-beam metrics are independently recalculated from prediction files. See `results/map_demo_cases/verification.json` for the checks from your run.
