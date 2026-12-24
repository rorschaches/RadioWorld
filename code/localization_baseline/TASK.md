# RSRP Localization / 基于 RSRP 的终端定位

[中文](#中文版) · [English](#english-version) · [Python](rsrp_localization_wknn_baseline.py)

# 中文版

## 任务介绍

### 任务概览

蜂窝网络中的测量报告（Measurement Report，MR）记录终端在同一测量时刻接收到的服务小区和邻区信号，其中包含多个小区、多个同步信号块波束（Synchronization Signal Block Beam，SSB Beam）的参考信号接收功率（Reference Signal Received Power，RSRP）。不同位置的多小区、多波束信号组合通常有所差异，因此，即使不直接获取终端的卫星定位结果，也有可能从网络侧测量推断终端位置。

本任务关注以下问题：

<p align="center">能否利用一条 MR 中的多小区、多波束 RSRP 及相应的小区配置，估计该次测量对应的终端位置？</p>

该能力可为位置服务、网络覆盖分析和移动性管理提供研究基础。三维环境点云可以作为可选输入，帮助模型利用建筑、道路、地形等环境结构，但不使用点云的方法同样可以完成本任务。

![RSRP 定位任务示意图](../../assets/localization-multibeam.png)

*图｜RSRP 定位任务示意图。模型使用 MR 中的多小区、多波束测量和小区配置，并可选择融合场景三维环境，输出终端的二维位置。*

### 任务说明

给定一条 MR 中有效的多小区、多波束 RSRP，以及 `ep.json` 中可关联的小区和站点配置，模型需要预测该次测量时终端的二维位置。开发数据提供部分 MR 对应的位置标签，用于训练和验证；评测时，待预测样本的位置标签对模型不可见。

本任务以 **RSRP 与小区配置**为标准输入。三维点云是可选输入；使用点云的结果应注明为 `RSRP + 3D`，未使用点云的结果注明为 `RSRP`，以便比较不同输入条件下的方法。终端局部 X、Y 或经纬度 是预测目标，不得作为该条 MR 的模型输入。

### 任务定义

对于第 $i$ 条 MR，令 $\mathcal{C}_i$ 为该次测量涉及的小区集合，$\mathcal{B}_c$ 为小区 $c$ 的有效波束集合，并定义无线观测

$$
\mathcal{O}_i=\{(c,b,r_i(c,b)):c\in\mathcal{C}_i,\ b\in\mathcal{B}_c,\ r_i(c,b)\text{ 已观测}\}.
$$

其中，$r_i(c,b)$ 是小区 $c$ 的波束 $b$ 在第 $i$ 条 MR 中的 RSRP。令 $\mathcal{P}_i$ 表示相关小区配置，$\mathcal{E}_i$ 表示允许使用的可选场景三维环境数据。模型学习映射

$$
\mathcal{F}:(\mathcal{O}_i,\mathcal{P}_i,[\mathcal{E}_i])\mapsto(\hat x_i,\hat y_i),
$$

使预测位置 $(\hat x_i,\hat y_i)$ 尽可能接近真实位置 $(x_i,y_i)$。位置应在数据集指定的统一平面坐标系中表示，单位为米；如原始标签以经纬度保存，应先按数据说明转换到该坐标系，再计算距离误差。方括号表示三维环境不是基本任务的必要输入。

## 输入文件

将 `NR/002` 替换为实际场景路径。场景目录名和 PCI 可不同，PCI 只在各自的场景内关联。六个邻区槽位逐一读取，即使前面的槽位为空也会读取后面的测量。

| 字段 | 用途 | 数据文件 |
|---|---|---|
| `NR Serving PCI` | 当前 MR 的服务小区标识 | `MR.csv` |
| `SSB Beam 0--7 RSRP(dBm)` | 服务小区各 SSB 波束的 RSRP | `MR.csv` |
| `Neighbor k PCI` | 第 $k$ 个邻区记录的 PCI | `MR.csv` |
| `Neighbor k SSB Beam 0--7 RSRP(dBm)` | 第 $k$ 个邻区各 SSB 波束的 RSRP | `MR.csv` |
| `X`, `Y` 或 `Longitude`, `Latitude` | 已知参考位置和留出的评测标签 | `MR.csv` |
| `ep.pci` 及其余工参 | 主服及邻区配置 | `ep.json` 与 `neighbor/<pci>-ep.json`，或校园格式 `<pci>-ep.json` 与 `neighbors/` |

脚本单独处理每个场景。局部坐标取米制 X、Y，校园经纬度转换到 EPSG:32650。查询位置仅用于分组和评测，特征中不含终端坐标、点云、RSRQ、SINR 或天线响应矩阵。

## 训练、验证与测试

### 数据划分

研究者可根据实验目标划分训练集、验证集和测试集，但只有具有可靠位置标签的 MR 才可用于监督训练或定量评价。建议按 场景、采集轨迹、连续采集片段或空间区域进行分组划分，并保存划分清单与随机种子。

路测样本通常在时间和空间上连续。若简单逐行随机划分，邻近位置或高度相似的无线观测可能同时出现在训练集和测试集，导致定位精度被高估。训练和测试之间应检查重复记录、同一轨迹近邻样本及位置标签泄漏。跨场景测试应单独报告，以反映模型向新环境迁移的能力。

### 评估度量

主指标建议采用**平均定位误差和定位误差 RMSE**，并分别报告两个数值。对于 $N$ 条有效测试 MR，令 $\mathbf{p}_i=(x_i,y_i)$ 为真实位置，$\hat{\mathbf{p}}_i=(\hat x_i,\hat y_i)$ 为预测位置，$d_i=\|\mathbf{p}_i-\hat{\mathbf{p}}_i\|_2$ 为二维欧氏距离。计算：

$$
\operatorname{MeanLE}=\frac{1}{N}\sum_{i=1}^{N}d_i,
\qquad
\operatorname{RMSE}_{\mathrm{loc}}=\sqrt{\frac{1}{N}\sum_{i=1}^{N}d_i^2}.
$$

两个指标均越低越好，单位均为米。不得直接将经纬度数值差代入上述公式；应先使用统一、明确的坐标转换。

建议同时报告以下辅助指标：

| 指标 | 计算方式 | 含义 |
|---|---|---|
| Median LE | $\operatorname{Median}(\{d_i\}_{i=1}^{N})$ | 典型样本的定位误差 |
| P90 / P95 LE | $\operatorname{Percentile}_{90/95}(\{d_i\}_{i=1}^{N})$ | 较差样本的误差水平 |
| Hit@$d$ | $\frac{1}{N}\sum_{i=1}^{N}\mathbb{1}(d_i\le d)$ | 定位误差不超过阈值 $d$ 的样本比例；阈值应按场景尺度明确指定 |

各指标可按 场景、室内外、可见小区数量、RSRP 强弱和 `RSRP` / `RSRP + 3D` 输入设置分别统计。若存在不同空间尺度的场景，建议同时给出逐场景结果，避免样本最多的场景掩盖其他场景的误差。

### 参考方法

[WKNN 定位基线](rsrp_localization_wknn_baseline.py) 默认在每个场景中均匀抽取最多 200 条具备有效位置和波束观测的记录。按 20 m 空间块留出约 20% 的块作查询。工参数值在本场景配置表内标准化，方位角使用正弦和余弦，工参权重默认为 0.25。仅用参考集拟合特征词表。按欧氏距离选择至多 5 个参考指纹，对已知二维坐标做距离倒数加权，零距离时只平均完全匹配项。输出平均误差、中位数、P90 和 RMSE，单位为米。

请从仓库根目录运行，先安装 `code/requirements.txt` 中的依赖。可将 `--data-dir NR/002` 换成 `--data-root NR --cell 002`，重复指定 `--cell` 可选多个场景。

```bash
python code/localization_baseline/rsrp_localization_wknn_baseline.py --data-dir NR/002 --per-cell 200 --k 5 --seed 42
```

[RadioWorld](http://radioworld.net.cn/) · [使用许可 / Data use](https://github.com/rorschaches/RadioWorld/blob/main/legal/license.md) · [引用 / Citation](https://github.com/rorschaches/RadioWorld#citation) · [问题反馈 / Issues](https://github.com/rorschaches/RadioWorld/issues)

---

# English Version

## Task Introduction

### Task Overview

A cellular measurement report (MR) records serving-cell and neighbouring-cell signals received by a user equipment at the same measurement time. It may include reference signal received power (RSRP) from multiple cells and multiple synchronization signal block beams (SSB beams). Their joint signal pattern varies with the UE location and may therefore support localization from network-side measurements without using the UE's position as an input.

This task asks:

<p align="center">Can a UE's location be estimated from the multi-cell, multi-beam RSRP in one MR and the corresponding cell configurations?</p>

Such methods can support research on location-based services, coverage analysis, and mobility management. Scene-level 3D point clouds are optional inputs that may help account for buildings, roads, terrain, and other environmental structures. Methods without point clouds remain valid for the basic task.

![RSRP localization task overview](../../assets/localization-multibeam.png)

*Figure｜RSRP localization task overview. The model uses multi-cell, multi-beam measurements and cell configurations, optionally incorporates the scene's 3D environment, and outputs a two-dimensional UE position.*

### Task Description

Given the valid multi-cell, multi-beam RSRP in an MR and the associated site and cell configurations in `ep.json`, the model predicts the UE's two-dimensional position at the measurement time. Location labels are available for eligible development samples but hidden from the model for evaluation samples.

**RSRP and cell configurations** are the standard inputs. The 3D point cloud is optional. Results should be identified as `RSRP` or `RSRP + 3D` according to the inputs used. A UE's local X and Y or geographic coordinates are prediction targets and must not be used as inputs for that MR.

### Task Definition

For MR sample $i$, let $\mathcal{C}_i$ denote the relevant cells and $\mathcal{B}_c$ the valid beams of cell $c$. Define the radio observations as

$$
\mathcal{O}_i=\{(c,b,r_i(c,b)):c\in\mathcal{C}_i,\ b\in\mathcal{B}_c,\ r_i(c,b)\text{ is observed}\},
$$

where $r_i(c,b)$ is the RSRP of beam $b$ in cell $c$. Let $\mathcal{P}_i$ denote the cell configurations and $\mathcal{E}_i$ optional scene-level 3D environment data permitted by the dataset. The model learns

$$
\mathcal{F}:(\mathcal{O}_i,\mathcal{P}_i,[\mathcal{E}_i])\mapsto(\hat x_i,\hat y_i),
$$

so that the predicted position $(\hat x_i,\hat y_i)$ is close to the ground-truth position $(x_i,y_i)$. Positions must be represented in the dataset's specified common planar coordinate system in metres. If source labels are stored as longitude and latitude, they must first be transformed to this system before distance-based evaluation. Square brackets indicate that the 3D environment is optional.

## Input files

Replace `NR/002` with a local scene directory. Match cell IDs by PCI within each scene. All six neighbor slots are checked, including entries after an empty slot.

| Field | Role | Data file |
|---|---|---|
| `NR Serving PCI` | Serving-cell identifier in the current MR | `MR.csv` |
| `SSB Beam 0--7 RSRP(dBm)` | Serving-cell SSB-beam RSRP | `MR.csv` |
| `Neighbor k PCI` | PCI of the $k$-th neighbouring-cell record | `MR.csv` |
| `Neighbor k SSB Beam 0--7 RSRP(dBm)` | SSB-beam RSRP of the $k$-th neighbouring-cell record | `MR.csv` |
| `X`, `Y` or `Longitude`, `Latitude` | Reference positions and held-out labels | `MR.csv` |
| `ep.pci` and cell parameters | Serving and neighbor configurations | `ep.json` with `neighbor/<pci>-ep.json`, or `<pci>-ep.json` with `neighbors/` |

The script evaluates each scene independently. Local X and Y are in metres. Campus longitude and latitude are projected to EPSG:32650. Query coordinates only determine the split and evaluation error. The fingerprint excludes UE coordinates, point clouds, antenna matrices, RSRQ and SINR.

## Training, Validation, and Testing

### Data Splits

Researchers may split the data according to their objectives, but only MRs with reliable position labels may be used for supervised training or quantitative evaluation. Grouped splits by scenario, collection trajectory, consecutive acquisition segment, or spatial region are recommended; split manifests and random seeds should be retained.

Drive-test samples are often correlated in time and space. A simple row-wise random split may place nearby locations or highly similar radio fingerprints in both training and test sets, overstating localization generalization. Check for duplicated records, near-neighbour samples from the same route, and label leakage. Report cross-scenario evaluation separately when applicable.

### Evaluation Metrics

The recommended primary metrics are **mean localization error and localization RMSE**, both reported separately. For $N$ valid test MRs, let $\mathbf{p}_i=(x_i,y_i)$ be the true position, $\hat{\mathbf{p}}_i=(\hat x_i,\hat y_i)$ the prediction, and $d_i=\|\mathbf{p}_i-\hat{\mathbf{p}}_i\|_2$. Compute

$$
\operatorname{MeanLE}=\frac{1}{N}\sum_{i=1}^{N}d_i,
\qquad
\operatorname{RMSE}_{\mathrm{loc}}=\sqrt{\frac{1}{N}\sum_{i=1}^{N}d_i^2}.
$$

Both metrics are measured in metres and lower is better. Longitude and latitude differences must not be inserted directly into these formulas; use the documented common coordinate conversion first.

Recommended secondary metrics are:

| Metric | Calculation | Interpretation |
|---|---|---|
| Median LE | $\operatorname{Median}(\{d_i\}_{i=1}^{N})$ | Typical localization error |
| P90 / P95 LE | $\operatorname{Percentile}_{90/95}(\{d_i\}_{i=1}^{N})$ | Error on more difficult samples |
| Hit@$d$ | $\frac{1}{N}\sum_{i=1}^{N}\mathbb{1}(d_i\le d)$ | Fraction of predictions within a stated distance threshold $d$ |

Metrics may be stratified by scenario, indoor/outdoor condition, visible-cell count, RSRP range, and `RSRP` versus `RSRP + 3D` input setting. Per-scenario results should accompany any pooled result when scene sizes differ substantially.

### Reference Methods

The [WKNN script](rsrp_localization_wknn_baseline.py) samples up to 200 labeled fingerprints per scene. It holds out about 20% of the 20 m spatial blocks for queries. Configuration fields use scene-level scaling, sine and cosine for azimuths and a default weight of 0.25. Only reference fingerprints determine the feature vocabulary. It averages up to five reference coordinates using inverse Euclidean distances. Exact matches receive all the weight when present. The output reports mean, median, P90 and RMSE in metres.

Run from the repository root after installing `code/requirements.txt`. For multiple scenes use `--data-root NR` with repeated `--cell` options.

```bash
python code/localization_baseline/rsrp_localization_wknn_baseline.py --data-dir NR/002 --per-cell 200 --k 5 --seed 42
```

[RadioWorld](http://radioworld.net.cn/) · [使用许可 / Data use](https://github.com/rorschaches/RadioWorld/blob/main/legal/license.md) · [引用 / Citation](https://github.com/rorschaches/RadioWorld#citation) · [问题反馈 / Issues](https://github.com/rorschaches/RadioWorld/issues)
