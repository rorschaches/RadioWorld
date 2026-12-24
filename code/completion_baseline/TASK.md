# RSRP Completion / 信号补全

[中文](#中文版) · [English](#english-version) · [Python](rsrp_completion_mean_baseline.py)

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

## 输入文件

将 `NR/002` 替换为实际场景路径。场景目录名和 PCI 可不同，PCI 只在各自的场景内关联。六个邻区槽位逐一读取，即使前面的槽位为空也会读取后面的测量。

| 字段 | 含义 | 数据文件 |
|---|---|---|
| `NR Serving PCI` | 当前 MR 的服务小区 PCI | `MR.csv` |
| `SSB Beam 0--7 RSRP(dBm)` | 服务小区各 SSB 波束的 RSRP | `MR.csv` |
| `Neighbor k PCI` | 第 $k$ 个邻区记录对应的 PCI | `MR.csv` |
| `Neighbor k SSB Beam 0--7 RSRP(dBm)` | 第 $k$ 个邻区各 SSB 波束的 RSRP | `MR.csv` |

均值法只读取 `MR.csv`，不需要工参、点云或位置标签。缺少坐标但具有有效 RSRP 的记录仍可用于此独立脚本。仓库的四任务联跑脚本会先剔除缺少完整 XYZ 的记录，样本数可能不同。

## 训练、验证与测试

### 数据划分

研究者可根据实验目标划分训练集、验证集和测试集，并从具有有效实测 RSRP 的波束中构造补全目标。建议固定随机种子并保存掩码清单，以保证实验可重复。

路测数据中可能存在连续采集、相同位置重复测量或无线观测高度相似的样本。若简单地逐行随机划分，这些相近样本可能同时进入训练集和测试集，从而高估模型的泛化能力。因此，建议按场景、采集轨迹或连续数据片段进行分组划分，并确保同一条原始 MR 及其不同掩码版本只出现在一个数据子集中。波束级补全和小区级补全应分别构造掩码，原始数据中没有有效测量值的波束不应作为定量评测目标。

### 评估度量

主指标建议采用**平均 MAE 和 RMSE**，并分别报告两个数值。对 $N$ 个有效目标波束，令 $y_i$ 为第 $i$ 个目标波束的实测 RSRP，$\hat y_i$ 为其预测值，$e_i=y_i-\hat y_i$ 为预测误差。计算：

$$
\operatorname{MAE}=
\frac{1}{N}\sum_{i=1}^{N}|e_i|,
\qquad
\operatorname{RMSE}=
\sqrt{\frac{1}{N}\sum_{i=1}^{N}e_i^2}.
$$

两个主指标均越低越好，单位均为 dB。波束级补全和小区级补全应分别计算上述指标。

建议可考虑以下辅助指标，均基于同一组有效目标波束和上述误差 $e_i$ 计算。

| 指标 | 计算方式 | 含义 |
|---|---|---|
| MSE | $\frac{1}{N}\sum_{i=1}^{N}e_i^2$ | 平方误差的平均值，单位为 dB² |
| Bias | $\frac{1}{N}\sum_{i=1}^{N}e_i$ | 有符号平均误差；正值表示整体预测偏低，负值表示整体预测偏高 |
| Hit@$d$ | $\frac{1}{N}\sum_{i=1}^{N}\mathbb{1}(\|e_i\|\le d)$，其中 $d\in\{3,5,8\}$ dB | 绝对误差不超过指定阈值的预测比例 |
| P90 / P95 AE | $\operatorname{Percentile}_{90/95}(\{\|e_i\|\}_{i=1}^{N})$ | 绝对误差的高分位数，用于观察较差预测的误差水平 |

各指标还可按照掩码比例、可见波束数量、可见小区数量或场景分别统计，以分析模型在不同缺失条件下的表现。

### 参考方法

提供一个无需训练的[均值补全基线](./rsrp_completion_mean_baseline.py)，直接读取当前数据包的 `NR/<scene>/MR.csv`。每条 MR 分别从主服小区和 `Neighbor 1`～`Neighbor 6` 的波束级 RSRP 中提取有效测量值，并通过对应的 PCI 识别小区；空值不参与均值计算，也不作为评测真值。两项子任务独立构造掩码：

- **波束级补全**：在至少有两个有效波束的小区中，随机隐藏一个已测波束，用该小区其余可见波束的 RSRP 算术均值预测它。
- **小区级补全**：在至少有两个可见小区的 MR 中，随机选取一个目标小区，隐藏它全部已测波束；用其余小区所有可见波束的 RSRP 算术均值预测目标小区的每个波束。

从仓库根目录运行。只需 Python 标准库。可将 `--data-dir NR/002` 换成 `--data-root NR --cell 002`，重复指定 `--cell` 可选多个场景。

```bash
python code/completion_baseline/rsrp_completion_mean_baseline.py --data-dir NR/002 --seed 42
```

[RadioWorld](http://radioworld.net.cn/) · [使用许可 / Data use](https://github.com/rorschaches/RadioWorld/blob/main/legal/license.md) · [引用 / Citation](https://github.com/rorschaches/RadioWorld#citation) · [问题反馈 / Issues](https://github.com/rorschaches/RadioWorld/issues)

---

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

## Input files

Replace `NR/002` with a local scene directory. Match cell IDs by PCI within each scene. All six neighbor slots are checked, including entries after an empty slot.

| Field | Description | Data file |
|---|---|---|
| `NR Serving PCI` | PCI of the serving cell in the current MR | `MR.csv` |
| `SSB Beam 0--7 RSRP(dBm)` | RSRP of each SSB beam in the serving cell | `MR.csv` |
| `Neighbor k PCI` | PCI of the $k$-th neighbouring-cell record | `MR.csv` |
| `Neighbor k SSB Beam 0--7 RSRP(dBm)` | RSRP of each SSB beam in the $k$-th neighbouring-cell record | `MR.csv` |

The standalone mean estimator reads only `MR.csv` and can use measured powers without coordinates. The joint four-task runner excludes records without finite XYZ, so its sample counts can differ.

## Training, Validation, and Testing

### Data Splits

Researchers may split the data into training, validation, and test sets according to their experimental objectives, and construct completion targets from beams with valid measured RSRP. Fixed random seeds and saved mask manifests are recommended to ensure reproducibility.

Drive-test data may contain consecutive samples, repeated measurements at the same location, or highly similar radio observations. A simple row-wise random split can place such similar samples in both training and test sets and overestimate generalisation. Grouped splits by scenario, collection trajectory, or consecutive data segment are therefore recommended. The same original MR and its differently masked versions must appear in only one data subset. Beam-level and cell-level masks should be constructed separately, and beams without valid measurements in the raw data must not be used as quantitative evaluation targets.

### Evaluation Metrics

The recommended primary metrics are **MAE and RMSE**, both of which must be reported. For $N$ valid target beams, let $y_i$ be the measured RSRP of target beam $i$, $\hat y_i$ its prediction, and $e_i=y_i-\hat y_i$ the prediction error. Compute:

$$
\operatorname{MAE}=
\frac{1}{N}\sum_{i=1}^{N}|e_i|,
\qquad
\operatorname{RMSE}=
\sqrt{\frac{1}{N}\sum_{i=1}^{N}e_i^2}.
$$

Lower values are better for both primary metrics, which are measured in dB. Beam-level and cell-level completion must be evaluated separately.

The following secondary metrics may also be considered; all are computed over the same valid target beams and errors $e_i$.

| Metric | Calculation | Interpretation |
|---|---|---|
| MSE | $\frac{1}{N}\sum_{i=1}^{N}e_i^2$ | Mean squared error, measured in dB² |
| Bias | $\frac{1}{N}\sum_{i=1}^{N}e_i$ | Signed mean error; positive values indicate overall underprediction and negative values indicate overall overprediction |
| Hit@$d$ | $\frac{1}{N}\sum_{i=1}^{N}\mathbb{1}(\|e_i\|\le d)$, where $d\in\{3,5,8\}$ dB | Proportion of predictions whose absolute error does not exceed the stated threshold |
| P90 / P95 AE | $\operatorname{Percentile}_{90/95}(\{\|e_i\|\}_{i=1}^{N})$ | High percentiles of absolute error, used to characterise poorer predictions |

Metrics may additionally be reported by mask ratio, number of visible beams, number of visible cells, or scenario to analyse performance under different missing-data conditions.

### Reference Methods

A no-training [mean-imputation baseline](./rsrp_completion_mean_baseline.py) reads the current package's `NR/<scene>/MR.csv` files. For each MR row, it extracts valid beam-level RSRP measurements from the serving cell and `Neighbor 1`–`Neighbor 6`, identifying cells by their PCI. Original blank fields are neither used in the mean nor treated as ground truth. Masks are generated independently for the two subtasks:

- **Beam-level completion:** Select a cell with at least two measured beams, hide one randomly selected measured beam, and predict it with the arithmetic mean of the cell's remaining visible beam RSRP values.
- **Cell-level completion:** Select one target cell in a row containing at least two measured cells, hide all of its measured beams, and predict each target beam with the arithmetic mean of all visible beam RSRP values from the other cells.

Run from the repository root. Only the Python standard library is required. For multiple scenes use `--data-root NR` with repeated `--cell` options.

```bash
python code/completion_baseline/rsrp_completion_mean_baseline.py --data-dir NR/002 --seed 42
```

[RadioWorld](http://radioworld.net.cn/) · [使用许可 / Data use](https://github.com/rorschaches/RadioWorld/blob/main/legal/license.md) · [引用 / Citation](https://github.com/rorschaches/RadioWorld#citation) · [问题反馈 / Issues](https://github.com/rorschaches/RadioWorld/issues)
