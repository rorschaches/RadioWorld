# RSRP Localization / 基于 RSRP 的终端定位

[中文](#中文版) · [English](#english-version) · [Python](baseline_knn_loc.py)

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

## 输入和运行方式

提供一个包含 `MR.csv`、`ep.json` 和 `neighbor/<pci>-ep.json` 的 NR 场景。也支持校园格式的 `Longitude, Latitude, Height`、`<pci>-ep.json` 和 `neighbors/`。经纬度投影至 EPSG:32650。公开场景读取器按 PCI 关联工参，保留编号 0。

```bash
python -m pip install -r code/requirements.txt
python code/localization_baseline/baseline_knn_loc.py --data-dir NR/002 --seed 42
```

## 加权 k 近邻

1. 使用有效 XYZ 和至少一个有效功率读数的记录。按随机种子 42 打乱记录，约 10% 建立参考库，其余约 90% 作为查询。划分单位是 MR，同一位置的不同记录可能分属两个集合。
2. 公开 NR 入口沿用原脚本默认的 `rsrp` 特征。每个小区有一个整小区 RSRP 槽位和 8 个 SSB 槽位，按主服及 6 个邻区槽位排列。仅主服有整小区 RSRP 列。缺失功率以 −160 dBm 填入，并拼接有效性掩码。默认特征不包含工参、点云或终端坐标。
3. 仅在参考库上拟合标准化器。按欧氏距离查找至多 5 个邻居，按 $1/(d+10^{-6})$ 归一化加权其已知 XY 坐标。
4. 用二维欧氏距离评测，报告均值、中位数、P90、P67、P95 和 RMSE，单位为米。`results/localization/` 保存划分、邻居及权重、预测与指标。

## 原始 GZS 格式

测量 PKL 包含 `cell_data` 和 `locations`，位置标签相对于主服站点计算。可选特征为 `rsrp`、`rsrp_pos` 和 `all`。如需使用已保存的 `train_indices` 和 `test_indices`，指定 `--split_path`。更换输入或参考库后用 `--force_retrain` 重建索引。请只读取可信的 PKL 文件。

```bash
python code/localization_baseline/baseline_knn_loc.py --mr_file data/reports_loc.pkl --pci_info_file data/cell_info.json --direction_file data/direction_vectors.json --split_path data/split_loc.pkl --feature_type rsrp --n_neighbors 5
```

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

## Inputs and execution

Supply `MR.csv`, `ep.json` and `neighbor/<pci>-ep.json`. Campus scenes with longitude, latitude, height, `<pci>-ep.json` and `neighbors/` are also supported. Geographic coordinates are projected to EPSG:32650. The shared loader matches configurations by scene-local PCI, including zero.

```bash
python -m pip install -r code/requirements.txt
python code/localization_baseline/baseline_knn_loc.py --data-dir NR/002 --seed 42
```

## Weighted k-nearest neighbours

1. Keep reports with finite XYZ and at least one measured signal. Shuffle the reports with seed 42, retaining about 10% as references and evaluating the remaining 90%. Repeated observations of a physical location can occur in both sets.
2. The NR interface follows the original `rsrp` feature mode. It reserves one cell-wide slot and eight SSB slots for each of the seven cells. Only the serving cell has an aggregate RSRP column. Fill missing powers with −160 dBm and append the validity mask. The default fingerprint excludes cell configuration fields, point clouds and receiver coordinates.
3. Fit the standardizer only on reference fingerprints. Find up to five nearest neighbours in Euclidean distance and average their XY coordinates using normalized weights proportional to $1/(d+10^{-6})$.
4. Report mean, median, P90, P67, P95 and RMSE of horizontal error in metres. The `results/localization/` directory contains split IDs, neighbours, weights, predictions and metrics.

## GZS inputs

The native GZS interface accepts trusted pickle files with `cell_data` and `locations`. The targets are relative to the serving site. Select `rsrp`, `rsrp_pos` or `all`. Supply saved `train_indices` and `test_indices` with `--split_path` or omit it for a seeded random split. Use `--force_retrain` to rebuild a cached index after changing its training inputs. See the GZS command above.

[RadioWorld](https://github.com/rorschaches/RadioWorld) · [Data use](https://github.com/rorschaches/RadioWorld/blob/main/legal/license.md)
