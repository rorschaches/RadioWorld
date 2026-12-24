# Radio Map Reconstruction / 无线电地图重建

[中文](#中文版) · [English](#english-version) · [RadSplatter](RadSplatter/README.md)

# 中文版

## 任务介绍

### 任务概览

无线电地图描述服务小区参考信号接收功率（RSRP）随空间位置的变化，是覆盖评估与网络规划的基础。路测只能覆盖有限轨迹，无法在服务区内逐点测量。

本任务使用 **RadSplatter**，根据同一主服小区内的稀疏路测、基站配置和可选三维点云，预测未观测位置的多波束 RSRP。终端位置包含水平坐标和高度。

![无线电地图重建任务示意图](../../assets/map-multibeam.png)

*已知位置的稀疏测量用于估计查询位置上各波束的信号强度。*

### 任务说明

- 输入包括已测点和查询点的三维坐标、训练位置的有效 RSRP、基站工参及可选点云。
- 输出为每个查询位置的 8 个波束槽位，单位为 dBm。模型只在 0–6 号波束上学习和评测，第 7 号槽位没有监督。
- 验证集和测试集各自占用独立的空间块。

### 任务定义

对主小区 $c$，可见观测为 $\mathcal{O}=\{(\mathbf{p}_{i},\mathbf{y}_{i})\}_{i=1}^{N}$，其中 $\mathbf{p}_{i}\in\mathbb{R}^{3}$ 为 **UE 三维观测位置**（水平坐标 + 高度），$\mathbf{y}_{i}\in\mathbb{R}^{8}$ 为主小区的 8 槽位 RSRP 向量（dBm），缺测值按掩码排除。基站工参为 $\mathcal{B}$，环境点云为 $\mathcal{E}$。查询集 $\mathcal{Q}$ 由同小区内被隐藏标签的三维 UE 位置组成，且与 $\mathcal{O}$ 不相交。模型学习

$$
f_{\theta}:(\mathcal{O},\,\mathbf{q}_{j},\,\mathcal{B},\,\mathcal{E})\mapsto\hat{\mathbf{y}}_{j},
$$

使预测 $\hat{\mathbf{y}}_{j}$ 接近查询三维位置 $\mathbf{q}_{j}\in\mathbb{R}^{3}$ 上的实测多波束 RSRP。

## 数据与划分

在本地提供一个小区的 `MR.csv`、主服工参和可选 LAS 点云。目录编号可以与 `ep.pci` 不同。匿名 NR 场景使用局部米制 `X, Y, Z` 和 `ep.json`。校园场景使用 `Longitude, Latitude, Height` 与 `<pci>-ep.json`，水平坐标投影至 EPSG:32650。天线和点云必须与测量处于同一坐标系。

模型保留 8 个输出槽位。训练与评分只使用 0–6 号波束中实际测得的值，原生缺失值保留为 NaN。默认把相近的三维位置按 0.5 m 量化，逐波束计算有效 dBm 读数的算术均值。

以 20 m × 20 m 平面块为单位，约 70% 用于训练、10% 用于验证、20% 用于测试。按块数划分，样本比例可不同。训练集确定功率归一化参数。仅用验证集 MAE 选择模型，单独运行测试命令评估留出的标签。未提供点云时仅从训练位置构建几何先验，报告结果时应标明。

### 评估度量

在有隐藏实测标签的查询上，对所有有效（位置，波束）对计算主指标 **MAE** 与 **RMSE**（单位 dB，越低越好）。令 $N$ 为有效目标数，$y_{k}$ 与 $\hat{y}_{k}$ 为第 $k$ 个波束分量的真值与预测：

$$
\operatorname{MAE}=\frac{1}{N}\sum_{k=1}^{N}|y_{k}-\hat{y}_{k}|,
\qquad
\operatorname{RMSE}=\sqrt{\frac{1}{N}\sum_{k=1}^{N}(y_{k}-\hat{y}_{k})^{2}}.
$$

可选辅助指标：Bias、Hit@$\{3,5,8\}$ dB、P90 / P95 绝对误差。原始数据中为空的波束不计入评测。

### 参考方法

[RadSplatter](https://arxiv.org/abs/2502.12686v1) 从点云或训练位置选取候选散射体，通过三维高斯溅射预测波束功率。

[安装、数据准备、训练与测试](RadSplatter/README.md)

[RadioWorld](http://radioworld.net.cn/) · [使用许可 / Data use](https://github.com/rorschaches/RadioWorld/blob/main/legal/license.md) · [引用 / Citation](https://github.com/rorschaches/RadioWorld#citation) · [问题反馈 / Issues](https://github.com/rorschaches/RadioWorld/issues)

使用 RadSplatter 时请同时引用[方法论文](https://arxiv.org/abs/2502.12686v1)。

---

# English Version

## Task Introduction

### Task Overview

A radio map describes how serving-cell RSRP varies over space and supports coverage assessment and network planning. Drive tests cover only limited trajectories and cannot sample every location.

**RadSplatter** estimates multi-beam RSRP at unobserved 3D receiver locations within a single serving cell. It uses sparse drive tests, the base-station configuration and an optional aligned point cloud.

![Radio map reconstruction overview](../../assets/map-multibeam.png)

*Sparse measurements at known positions support per-beam predictions at query positions.*

### Task Description

- Inputs include the 3D coordinates of training and query positions, training RSRP, the serving configuration and an optional point cloud.
- Each prediction contains eight output slots in dBm. Only measured values in slots 0–6 contribute to training and scoring. Slot 7 receives no supervision.
- Validation and test positions occupy separate spatial blocks.

### Task Definition

For serving cell $c$, let $\mathcal{O}=\{(\mathbf{p}_{i},\mathbf{y}_{i})\}_{i=1}^{N}$ be visible observations, where $\mathbf{p}_{i}\in\mathbb{R}^{3}$ is the **3D UE observation position** (horizontal coordinates + height) and $\mathbf{y}_{i}\in\mathbb{R}^{8}$ is the vector of eight serving-cell RSRP slots (dBm) with missing values masked. Let $\mathcal{B}$ be base-station parameters and $\mathcal{E}$ the point cloud. Query set $\mathcal{Q}$ contains same-cell 3D UE positions with hidden labels and is disjoint from $\mathcal{O}$. Learn

$$
f_{\theta}:(\mathcal{O},\,\mathbf{q}_{j},\,\mathcal{B},\,\mathcal{E})\mapsto\hat{\mathbf{y}}_{j}
$$

so that $\hat{\mathbf{y}}_{j}$ approaches the measured multi-beam RSRP at the 3D query position $\mathbf{q}_{j}\in\mathbb{R}^{3}$.

## Data and split

Supply one serving cell with `MR.csv`, a serving configuration and an optional LAS file. The directory name may differ from `ep.pci`. Local NR scenes use XYZ in metres and `ep.json`. Campus scenes use `Longitude, Latitude, Height` and `<pci>-ep.json`. Project geographic coordinates to EPSG:32650 and keep the antenna, cloud and receivers in the same coordinate frame.

The model has eight output slots. Only measured values for beams 0–6 enter the supervised loss and metrics. Missing entries remain NaN. The default preparation groups positions on a 0.5 m grid and averages observed dBm readings independently for each beam.

Hold out 20 m XY blocks, assigning about 70% of blocks to training, 10% to validation and 20% to testing. Use training statistics to normalize powers. Select the checkpoint by validation MAE. Run the test command separately for the held-out measurements. Report whether the geometric prior came from LAS or training positions.

### Evaluation Metrics

On queries with hidden measured labels, compute primary metrics **MAE** and **RMSE** (dB; lower is better) over valid (location, beam) pairs. Let $N$ be the number of valid targets, and $y_{k}$, $\hat{y}_{k}$ the measured and predicted values of the $k$-th beam component:

$$
\operatorname{MAE}=\frac{1}{N}\sum_{k=1}^{N}|y_{k}-\hat{y}_{k}|,
\qquad
\operatorname{RMSE}=\sqrt{\frac{1}{N}\sum_{k=1}^{N}(y_{k}-\hat{y}_{k})^{2}}.
$$

Optional: Bias, Hit@$\{3,5,8\}$ dB, P90 / P95 absolute error. Beams that are empty in the raw data are excluded from evaluation.

### Reference Methods

[RadSplatter](https://arxiv.org/abs/2502.12686v1) selects candidate scatterers from the point cloud or training positions and predicts beam powers by 3D Gaussian splatting.

[Setup, preparation, training and testing](RadSplatter/README.md)

[RadioWorld](http://radioworld.net.cn/) · [使用许可 / Data use](https://github.com/rorschaches/RadioWorld/blob/main/legal/license.md) · [引用 / Citation](https://github.com/rorschaches/RadioWorld#citation) · [问题反馈 / Issues](https://github.com/rorschaches/RadioWorld/issues)

Please cite the [RadSplatter paper](https://arxiv.org/abs/2502.12686v1) when using this method.

```bibtex
@article{wang2025radsplatter,
  title={{RadSplatter}: Extending 3D Gaussian Splatting to Radio Frequencies for Wireless Radiomap Extrapolation},
  author={Wang, Yiheng and Xue, Ye and Zhang, Shutao and Chang, Tsung-Hui},
  journal={arXiv preprint arXiv:2502.12686},
  year={2025},
  url={https://arxiv.org/abs/2502.12686v1}
}
```
