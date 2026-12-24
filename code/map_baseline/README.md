# Radio map construction / 无线电地图构建

[English](#english) · [安装与数据 / Setup](../../README.md#quick-start) · [任务定义 / Task definition](RadioMap_Reconstruction任务说明.md) · [RadSplatter](RadSplatter/README.md)

## 中文

**RadSplatter** 使用同一主服小区的稀疏多波束测量、基站工参和可选点云，预测未观测位置的 RSRP。训练和推理都需要查询场景的几何信息。

### 运行

从仓库根目录执行。将 `NR/002` 换为包含 `MR.csv`、`ep.json` 及可选 `002.las` 的场景目录。以下命令用 5 步训练检查流程。去掉 `--map-iterations 5` 即按默认配置训练 20000 步。可用 `--map-gpu -1` 切换到 CPU。

```bash
python code/map_baseline/radiomap.py --data-dir NR/002 --seed 42 --map-iterations 5
```

脚本自动读取与场景同名的 LAS 文件，也可通过 `--map-las` 指定坐标系一致的点云。没有点云时，仅从训练集位置采样。默认最多使用 6000 个候选点和 2000 个散射体。需要分步运行或使用经纬度数据时，请参阅 [RadSplatter 独立脚本](RadSplatter/README.md)。

### 划分与评测

1. 将三维位置按 0.5 m 量化，同一网格中每个波束分别对实测 dBm 值取算术平均。保留 8 个槽位，只对 0–6 号波束的有效值训练和评分。
2. 以基站天线为原点，划分 20 m × 20 m 的平面块。约 80% 的块用于开发，20% 用于测试。开发块中约八分之一用于验证。归一化只使用训练集功率。
3. 按验证集 MAE 选取权重，重新加载后计算测试集 MAE 和 RMSE，单位为 dB。每个有效的位置与波束组合计一次。

`results/map/` 下的 `metrics.json` 保存总体与各波束误差，`predictions.csv` 保存实测值与预测值，`split.json` 保存空间划分，`validation_selection.json` 记录选模依据。位置编号从 0 开始，对应 `data/location.npy` 的行号。预处理生成的索引文本从 1 开始。请保留 `data/` 和 `model/` 以便复核。

## English

**RadSplatter** estimates multi-beam RSRP at unobserved 3D locations from sparse serving-cell measurements, a base-station configuration and optional point-cloud geometry.

### Run

From the repository root, replace `NR/002` with a scene containing `MR.csv`, `ep.json` and optionally `002.las`. The following command runs five steps as a quick check. Remove `--map-iterations 5` for the default 20,000 steps. Add `--map-gpu -1` to use a CPU.

```bash
python code/map_baseline/radiomap.py --data-dir NR/002 --seed 42 --map-iterations 5
```

The script reads `<scene>.las` automatically or accepts an aligned cloud via `--map-las`. If no cloud is available, it samples only training locations. It uses up to 6,000 candidate points and 2,000 scatterers by default. See the [standalone scripts](RadSplatter/README.md) for geographic data and separate preparation, training and testing commands.

### Split and evaluation

1. Quantize XYZ at 0.5 m and average finite dBm readings per beam in each bin. Keep eight output slots. Only measured values in slots 0–6 contribute to training and scoring.
2. Form 20 m XY blocks relative to the serving antenna. Use approximately 80% of blocks for development and 20% for testing. Reserve one eighth of development blocks for validation. Fit power normalization on training labels alone.
3. Select the checkpoint with the lowest validation MAE. Reload it and compute MAE and RMSE in dB across all measured test location–beam pairs.

Under `results/map/`, see `metrics.json` for overall and per-beam errors, `predictions.csv` for observations and predictions, `split.json` for the partitions and `validation_selection.json` for checkpoint selection. Position IDs are zero-based rows of `data/location.npy`. The preprocessing index files are one-based. Keep `data/` and `model/` for verification.

[RadSplatter paper](https://arxiv.org/abs/2502.12686v1) · [MIT license](RadSplatter/LICENSE)
