# Localized Statistical Channel Modeling / 在地化统计信道建模

[English](#english) · [安装与数据格式 / Setup and data](../../README.md#quick-start)

![WNOMP estimates an angular power spectrum from multi-beam RSRP and the antenna response.](../../assets/channel-multibeam.png)

## 中文

天线朝向或波束码本改变后，同一位置接收到的信号会怎样变化？本任务根据第一轮多波束 RSRP 和天线响应，估计各位置的角功率谱（APS），再用调整后的天线响应预测第二轮 RSRP。

论文比较了加权非负正交匹配追踪（WNOMP）和 RF-LSCM。受 RF-LSCM 项目的开源限制，**本仓库目前仅公开信道建模任务的 WNOMP 相关代码**。

### 运行

按[快速开始](../../README.md#quick-start)安装依赖后，在仓库根目录运行。每次处理一个主服小区，无需点云。使用单轮数据即可估计 APS。

```bash
python code/channel_modeling/wnomp.py --data-dir NR/002
```

有同一小区天线调整前后的两轮路测时，指定两个目录即可评测。以下用校园场景 551 举例，替换为本地实际路径。

```bash
python code/channel_modeling/wnomp.py --before-cell-dir NR/551 --after-cell-dir NR_post_tuning/551
```

### 数据与评测

每轮目录包含 `MR.csv` 和主服小区的 `ep.json` 或 `<pci>-ep.json`。测量表使用 `NR Serving PCI` 和 `SSB Beam 0 RSRP(dBm)` 至 `SSB Beam 6 RSRP(dBm)`。配置中的 `a_matrix` 按波束编号 0–6 存放七个 91 × 72 的线性功率响应矩阵。

- 局部坐标数据使用米制 `X, Y, Z`。两轮评测要求共用坐标原点、小区编号和天线位置，配置字段为 `ep.pci`、`x, y, z`、`azimuth_deg`、`downtilt_deg`。
- 校园两轮数据使用 `Longitude, Latitude`，投影至 EPSG:32650。核对两轮 PCI、`cell_id` 与实勘站址。配置读取 `surveyed_longitude`、`surveyed_latitude`、`surveyed_antenna_height_m`、`surveyed_azimuth_deg` 和 `surveyed_downtilt_deg`。

在每个 10 m × 10 m 栅格内，各波束的有效功率在线性域分别取均值。跳过空值、非有限值和低于 −140 dBm 的读数。WNOMP 仅用第一轮观测拟合稀疏非负 APS。每个栅格选取的角度单元数不超过该栅格的有效波束数。

固定 APS 后，将两轮方位角和下倾角分别按 5° 和 2° 取最近的角度格点，按索引差循环平移第二轮天线矩阵。仅在两轮重合栅格上，用第二轮有效波束读数计算 RSRP 的平均绝对误差（MAE）和均方根误差（RMSE），单位为 dB。数据集没有实测 APS 标签，因此用天线调整后的 RSRP 预测误差间接评价 APS。

### 结果

默认写入 `results/channel_modeling/`。可用 `--output-dir` 指定结果根目录。

- `aps.csv` 保存第一轮各栅格的非零角功率。栅格索引为平面坐标除以 10 后向下取整，角度索引对应天线矩阵的行和列。
- `predictions.csv` 保存第二轮逐波束实测值、预测值和误差。只有第一轮时该文件仅有表头。
- `metrics.json` 保存栅格数、评分样本数和可用的误差指标。单轮运行仅报告建模规模。
- `inputs.json` 记录各轮输入文件的 SHA-256 摘要。

## English

How does a change in antenna orientation or codebook affect received power at a given location? Estimate the angular power spectrum (APS) from Round 1 beam powers and the antenna response. Apply the new antenna response to the estimated APS to predict Round 2 RSRP.

The paper compares weighted non-negative orthogonal matching pursuit (WNOMP) and RF-LSCM. Because the RF-LSCM project restricts public release of its source code, **only WNOMP is currently available here for channel modeling**.

### Run

After installing the dependencies, run from the repository root. WNOMP processes one serving cell at a time and requires no point cloud. Use a single round to estimate the APS.

```bash
python code/channel_modeling/wnomp.py --data-dir NR/002
```

To evaluate the model, provide two drive tests from the same cell. Replace the example paths with your local directories.

```bash
python code/channel_modeling/wnomp.py --before-cell-dir NR/551 --after-cell-dir NR_post_tuning/551
```

### Inputs

Each round requires `MR.csv` and either `ep.json` or one serving `<pci>-ep.json`. Match `NR Serving PCI` to `ep.pci`. Use `SSB Beam 0 RSRP(dBm)` through `SSB Beam 6 RSRP(dBm)`. Each key from `"0"` to `"6"` in `a_matrix` supplies a 91 × 72 linear power response.

- Local scenes use XYZ in metres. Paired scenes must share the same local origin, cell identifiers and antenna position. Supply `x, y, z`, `azimuth_deg` and `downtilt_deg` in `ep`.
- Campus drive tests use `Longitude, Latitude` projected to EPSG:32650. Both rounds must have the same PCI, `cell_id` and surveyed antenna origin. The reader uses `surveyed_longitude`, `surveyed_latitude`, `surveyed_antenna_height_m`, `surveyed_azimuth_deg` and `surveyed_downtilt_deg`.

### Evaluation and outputs

Average each beam in linear power within 10 m squares. Discard missing and non-finite readings and readings below −140 dBm. WNOMP fits a sparse nonnegative spectrum to valid Round 1 beams only. Each step selects a direction and refits all selected weights by nonnegative least squares. The number of directions cannot exceed the number of valid beams in that square.

Keep that spectrum fixed. Align the Round 2 response to the Round 1 frame using circular shifts on the nearest 5° azimuth and 2° tilt bins. Score only measured Round 2 beams in matching squares. MAE and RMSE in dB measure post-adjustment RSRP prediction error. The dataset has no direct APS labels.

The default output directory is `results/channel_modeling/`. Set `--output-dir` to change the results root.

| File | Contents |
| --- | --- |
| `aps.csv` | Nonzero Round 1 powers in mW. Grid indices are floor(X/10), floor(Y/10). Beta and alpha index the response rows and columns. |
| `predictions.csv` | Round 2 measurements, predictions and signed errors. Header only for a single round. |
| `metrics.json` | Grid and target counts. Paired runs also include MAE, RMSE and bias. |
| `inputs.json` | Input file hashes for each round. |

[Code license](CODE_LICENSE.txt) · [Data use agreement](../../legal/license.md) · [Citation](../../README.md#citation)
