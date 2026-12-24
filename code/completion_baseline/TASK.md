# RSRP Completion / 信号补全

[中文](#中文版) · [English](#english-version) · [Python](baseline_xgb_gzs.py)

# 中文版

## 任务介绍

### 任务概览

蜂窝网络中的测量报告（Measurement Report，MR）记录终端在同一测量时刻接收到的服务小区和邻区信号信息，其中可以包含多个小区、多个同步信号块波束（Synchronization Signal Block Beam，SSB Beam）的参考信号接收功率（Reference Signal Received Power，RSRP）。受测量配置、上报门限和无线环境等因素影响，一条 MR 通常只包含部分小区或部分波束的有效观测，无法直接反映完整的多小区、多波束信号状态。

较完整的波束级 RSRP 信息可为网络覆盖分析、无线环境建模、异常诊断和网络优化等研究提供基础。因此，本任务关注以下问题：

<p align="center">能否利用一条 MR 中已经观测到的多小区、多波束信号及相应的小区配置，预测其中未观测到的波束/小区 RSRP？
</p>

与根据终端坐标进行空间插值的任务不同，本任务主要研究同一条 MR 内不同小区和波束之间的关联。标准任务不使用终端坐标，模型需要处理小区数和有效波束数均可能变化的无线观测。

![信号补全任务示意图](../../assets/completion-multibeam.png)

*图 ｜信号补全任务示意图。模型根据一条 MR 中可见的多小区、多波束观测和相关配置，完成波束级或小区级 RSRP 补全。*

### 任务说明

给定一条 MR 中可见的多小区、多波束 RSRP 以及相应的小区配置，模型需要预测指定目标波束的 RSRP。本任务包含两个子任务：

- **波束级补全（Beam-level Completion）**：隐藏某个小区中的部分有效波束 RSRP，模型根据该小区其余可见波束、其他小区的观测和相关配置，预测被隐藏波束的 RSRP。
- **小区级补全（Cell-level Completion）**：隐藏某个目标小区中用于评测的全部波束 RSRP，模型根据其他可见小区的观测和目标小区配置，预测该目标小区的波束级 RSRP。

波束级补全主要考察同一小区内不同波束之间的关联，小区级补全主要考察模型利用其他小区信息进行跨小区推断的能力。

原始 MR 中本身为空的字段通常表示该波束未上报或不可用，并不一定具有可靠的真实 RSRP。因此，训练和评测目标应从原始数据中已有有效测量值的波束中选取，再通过掩码构造‘待补全’目标。

### 任务定义

对于第 $i$ 条 MR，令 $\mathcal{C}_i$ 表示该 MR 中涉及的相关小区集合；对任一小区 $c\in\mathcal{C}_i$，令 $\mathcal{B}_{c}$ 表示该小区的波束集合。使用 $\mathcal{T}_i\subseteq\{(c,b):c\in\mathcal{C}_i,b\in\mathcal{B}_{c}\}$ 表示被隐藏并需要预测的目标小区—波束对；使用 $\mathcal{O}_i=\{(c,b,r_i(c,b)):c\in\mathcal{C}_i,\ b\in\mathcal{B}_{c},\ (c,b)\notin\mathcal{T}_i,\ r_i(c,b)\text{ 已观测}\}$ 表示提供给模型的可见波束观测集合；使用 $\mathcal{P}_i$ 表示这些小区的配置。模型需要学习预测函数

$$
\mathcal{F}:(\mathcal{O}_i,\mathcal{P}_i,[\mathcal{E}_i])
\mapsto
\{\hat r_i(c,b):(c,b)\in\mathcal{T}_i\},
$$

使预测值 $\hat r_i(c,b)$ 尽可能接近对应的实测 RSRP。其中，下标 $i$ 仅表示 MR 样本；圆括号中的 $(c,b)$ 表示“小区 $c$ 的波束 $b$”。$\mathcal{E}_i$ 表示数据集允许使用的可选环境信息，例如与场景对应的三维点云；方括号表示该信息不是完成基本任务的必要条件。

## 输入和运行方式

公开 NR 场景需要 `MR.csv`、主服工参 `ep.json` 和邻区工参 `neighbor/<pci>-ep.json`。也支持包含经纬度、高度、`<pci>-ep.json` 和 `neighbors/` 的校园数据。经纬度投影到 EPSG:32650。按场景内的 PCI 关联工参，保留 PCI 0。命令中的路径相对于工作目录。

```bash
python -m pip install -r code/requirements.txt
python code/completion_baseline/baseline_xgb_gzs.py --data-dir NR/002 --xgb-trees 10
python code/completion_baseline/baseline_xgb_gzs.py --data-dir NR/002 --mask-mode cell_random --mask-ratios 0.2 0.3 0.4 0.5 0.6 0.7 0.8
```

## XGBoost 方法和评测

1. 每条记录最多含 1 个主服和 6 个邻区，各有 8 个 SSB 波束槽位。排除非有限值、−1、0 和不高于 −140 dBm 的读数。使用有效 XYZ 进行空间划分。终端坐标不进入回归特征。
2. 同一个 20 m × 20 m 平面块内的记录只进入一个集合。随机留出约 20% 的块测试，剩余块用于训练。各块内记录数可能差异较大。论文使用校园多小区实验，单场景样例采用独立划分。
3. `beam_random` 随机遮蔽实测波束，`cell_random` 遮蔽选中小区的全部有效波束。`both` 分别训练两组模型。训练遮蔽率为 20%，每条样本重复采样两次。遮蔽数量向下取整，在条件允许时至少遮蔽一个目标，并保留至少一个可观测项。
4. 按波束索引拟合 XGBoost 回归器，默认每个模型 800 棵树、最大深度 6、学习率 0.03。输入包含目标槽位、可见信号、有效掩码、逐小区统计量与相对站址。公开工参缺少的逐波束方向、功率和场景属性以零留空。
5. 仅对测试集内被遮蔽的实测波束计算 MAE 和 RMSE，单位为 dB。每个有效目标等权。偏差取预测值减实测值。查看 `results/completion/metrics.json` 和各子目录中的 `predictions_*.csv`、`beam_*.ubj`。

## 原始 GZS 格式

测量 PKL 提供 `cell_data`。每个小区依次为小区编号、整小区 RSRP 和波束读数。模型默认使用整小区槽位和最多 7 个波束槽位。划分 PKL 提供互不相交的 `train_indices` 和 `test_indices`。训练时从训练记录中另取约 10% 作为验证集，按验证 MAE 选模型。测试时使用同一配置和 `--phase test`。只读取可信的 PKL 文件。

```bash
python code/completion_baseline/baseline_xgb_gzs.py --mr_file data/reports.pkl --pci_info_file data/cell_info.json --direction_file data/direction_vectors.json --split_path data/split.pkl --phase train --mask_mode cell_random
python code/completion_baseline/baseline_xgb_gzs.py --mr_file data/reports.pkl --pci_info_file data/cell_info.json --direction_file data/direction_vectors.json --split_path data/split.pkl --phase test --mask_mode cell_random
```

# English Version

## Task Introduction

### Task Overview

In cellular networks, a measurement report (MR) records serving-cell and neighbouring-cell signal information received by a user equipment at the same measurement time. It may include reference signal received power (RSRP) values from multiple cells and multiple synchronization signal block beams (SSB beams). Owing to measurement configurations, reporting thresholds, and radio conditions, an MR usually contains valid observations for only part of the complete multi-cell, multi-beam signal state.

More complete beam-level RSRP information provides a basis for coverage analysis, radio-environment modelling, anomaly diagnosis, and network-optimisation research. This task therefore asks:

<p align="center">Can the RSRP of unobserved beams or cells be predicted from the observed multi-cell, multi-beam signals and corresponding cell configurations in a single MR?</p>

Unlike tasks that perform spatial interpolation from UE coordinates, this task studies the relationships among cells and beams within the same MR. The standard task does not use UE coordinates, and models must handle radio observations with varying numbers of cells and valid beams.

![Signal completion task overview](../../assets/completion-multibeam.png)

*Figure｜Signal completion task overview. The model uses visible multi-cell, multi-beam observations and related configurations in one MR to perform beam-level or cell-level RSRP completion.*

### Task Description

Given the visible multi-cell, multi-beam RSRP in an MR and the corresponding cell configurations, the model predicts the RSRP of specified target beams. The task contains two subtasks:

- **Beam-level Completion:** Some valid beam RSRP values in a cell are hidden. Using the remaining visible beams of that cell, observations from other cells, and related configurations, the model predicts the hidden beam RSRP values.
- **Cell-level Completion:** All beam RSRP values used for evaluation in a target cell are hidden. Using observations from other visible cells and the target-cell configuration, the model predicts the beam-level RSRP of the target cell.

Beam-level completion mainly evaluates relationships among beams in the same cell. Cell-level completion mainly evaluates the ability to infer across cells using information from other cells.

Fields that are blank in the original MR generally indicate that a beam was unreported or unavailable and do not necessarily provide reliable ground-truth RSRP. Training and evaluation targets should therefore be selected from beams with valid measured RSRP in the raw data and then masked to construct completion targets.

### Task Definition

For the $i$-th MR, let $\mathcal{C}_i$ denote the set of relevant cells in that MR. For each cell $c\in\mathcal{C}_i$, let $\mathcal{B}_{c}$ denote the beam set of that cell. Let $\mathcal{T}_i\subseteq\{(c,b):c\in\mathcal{C}_i,b\in\mathcal{B}_{c}\}$ denote the hidden cell--beam pairs to be predicted, and let $\mathcal{O}_i=\{(c,b,r_i(c,b)):c\in\mathcal{C}_i,\ b\in\mathcal{B}_{c},\ (c,b)\notin\mathcal{T}_i,\ r_i(c,b)\text{ is observed}\}$ denote the visible beam-observation set provided to the model. Let $\mathcal{P}_i$ denote the configurations of these cells. The model learns the prediction function
$$
\mathcal{F}:(\mathcal{O}_i,\mathcal{P}_i,[\mathcal{E}_i])
\mapsto
\{\hat r_i(c,b):(c,b)\in\mathcal{T}_i\},
$$

so that the prediction $\hat r_i(c,b)$ is as close as possible to the corresponding measured RSRP. The subscript $i$ identifies only the MR sample, while $(c,b)$ identifies beam $b$ of cell $c$; this prevents cell and beam indices from being conflated with the sample index. $\mathcal{E}_i$ represents optional environment information permitted by the dataset, such as the 3D point cloud corresponding to the scene; square brackets indicate that this information is not required for the basic task.

## Inputs and execution

Supply `MR.csv`, `ep.json` and `neighbor/<pci>-ep.json` for a public scene. Campus scenes can use longitude, latitude, height, `<pci>-ep.json` and `neighbors/`. The script projects geographic coordinates to EPSG:32650 and matches configurations by scene-local PCI, including zero.

```bash
python -m pip install -r code/requirements.txt
python code/completion_baseline/baseline_xgb_gzs.py --data-dir NR/002 --xgb-trees 10
python code/completion_baseline/baseline_xgb_gzs.py --data-dir NR/002 --mask-mode cell_random --mask-ratios 0.2 0.3 0.4 0.5 0.6 0.7 0.8
```

## XGBoost and evaluation

1. Each report has up to seven cells with eight SSB slots per cell. Exclude non-finite values, −1, 0 and readings at or below −140 dBm. Use finite receiver coordinates for splitting only.
2. Hold out approximately 20% of occupied 20 m XY blocks for testing. Report counts depend on block occupancy. The paper evaluates multiple campus cells and uses a separate split.
3. Use `beam_random` for measured beam entries or `cell_random` for all measured beams in selected cells. The default `both` trains a separate set for each task. Generate two training masks per report at 20%. Round counts down, hiding at least one unit whenever possible while leaving one visible.
4. Fit one XGBoost regressor per beam index with 800 trees, depth 6 and learning rate 0.03 by default. Features include target slots, visible powers, masks, per-cell statistics and relative site positions. Unavailable direction, transmit power and scenario metadata use zero placeholders.
5. Compute MAE and RMSE in dB across all hidden measured beam targets. Bias equals prediction minus measurement. See `results/completion/metrics.json`, `predictions_*.csv` and `beam_*.ubj`.

## GZS inputs

The original GZS interface takes a trusted pickle with `cell_data`. Each cell stores an ID, cell-wide RSRP and beam powers. By default the native format uses the cell-wide slot and up to seven beam slots. Provide disjoint `train_indices` and `test_indices` in the split file. Training holds back about 10% of development rows for checkpoint selection by validation MAE. Use the GZS commands above with identical options for training and testing.

[RadioWorld](https://github.com/rorschaches/RadioWorld) · [Data use](https://github.com/rorschaches/RadioWorld/blob/main/legal/license.md)
