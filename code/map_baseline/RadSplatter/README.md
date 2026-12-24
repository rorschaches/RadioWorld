# RadSplatter

[Paper](https://arxiv.org/abs/2502.12686v1) · [MIT license](LICENSE) · [任务说明 / Task](../RadioMap_Reconstruction任务说明.md) · [中文](#中文) · [English](#english)

![RadioWorld multi-beam radio map reconstruction](../../../assets/map-multibeam.png)

## 中文

这个 NR 适配版通过稀疏路测、基站工参及可选点云重建主服小区的多波束 RSRP。使用 Python 3.10 或更新版本。建议使用支持 CUDA 的 PyTorch 环境，`--gpu -1` 可在 CPU 上运行。请在本目录运行命令，把 `../NR/675` 换成本地实际的场景目录，仓库不附原始数据。

```bash
python -m pip install -r requirements.txt
python prepare_cuhksz_cell.py --cell_dir ../NR/675 --out_dir ./data/675
python train_radsplatter.py --gpu 0
python train_radsplatter.py --gpu 0 --mode test
```

### 两种输入格式

- 匿名 NR 场景包含 `MR.csv`、`ep.json` 和可选的 `<场景编号>.las`。局部坐标 `X, Y, Z` 单位为米。天线高度为 `ep.z + ep.antenna_height_m`。
- 校园数据包含 `MR.csv`、`<pci>-ep.json` 和可选的 `<pci>.las`。经纬度投影至 EPSG:32650，终端高度使用 `Height`。默认把 `surveyed_antenna_height_m` 作为实勘绝对高程。如果源数据记录的是离地挂高，请指定 `--surveyed_height relative`。缺少实勘高度时使用地面高程加工程挂高。
- 两种格式均需 `NR Serving PCI`、`SSB Beam 0 RSRP(dBm)` 至 `SSB Beam 7 RSRP(dBm)`。矩阵保留 8 列，训练监督和评测仅使用 0–6 号波束的有效读数。
- LAS 应与输入场景共用坐标原点。可以用 `--las` 指定文件，缺少默认 LAS 时仅对训练集位置做最远点采样。

### 训练与结果

预处理写出 `location.npy`、`RSRP_data.npy`、`points.txt`、`meta.json` 和从 1 开始的 `train_index.txt`、`val_index.txt`、`test_index.txt`。旧版用均值填过缺失值，须重新预处理和训练。默认按 20 m 空间块留出约 20% 作测试，从剩余的块中取约 12.5% 作验证。训练位置及功率决定归一化参数。用验证 MAE 选择最优权重，测试时按照有效位置与波束对的总数计算 MAE 和 RMSE。

默认训练 20000 步。用 `--iterations 5` 可快速检查流程。更换数据时，在训练和测试命令中同时设置 `--datadir` 和独立的 `--expname`。默认输出位于 `logs/radsplatter_675/`。训练写入 `ckpts_radsplatter/best.pth`、`last.pth` 和 `validation_metrics.json`。测试只读取最优权重并写入 `test_metrics.json`。设 `train.load_ckpt: true` 可从最近保存的训练步继续。

## English

This NR adaptation estimates serving-cell beam RSRP from sparse measurements, base-station parameters and optional point-cloud geometry. Use Python 3.10+ and a compatible PyTorch build. Run from this directory. Replace `../NR/675` with a local directory. To use the CPU, pass `--gpu -1` to training and testing.

```bash
python -m pip install -r requirements.txt
python prepare_cuhksz_cell.py --cell_dir ../NR/675 --out_dir ./data/675
python train_radsplatter.py --gpu 0
python train_radsplatter.py --gpu 0 --mode test
```

### Data

- Local NR scenes use `MR.csv`, `ep.json` and an optional `<scene>.las`. XYZ is in metres. Antenna elevation is `ep.z + ep.antenna_height_m`.
- Campus scenes use `MR.csv`, `<pci>-ep.json` and an optional `<pci>.las`. Project longitude and latitude to EPSG:32650. Use `Height` for receiver elevation. Surveyed antenna elevation is absolute by default. Set `--surveyed_height relative` for above-ground heights. Without a surveyed height, use ground elevation plus engineering height.
- Supply `NR Serving PCI` and `SSB Beam 0 RSRP(dBm)` through `SSB Beam 7 RSRP(dBm)`. The model keeps eight outputs on a 2 × 4 grid. Only finite measurements in slots 0–6 contribute to supervision and scoring.
- Supply aligned LAS geometry with `--las` if the file has a different name. Otherwise, when no LAS is available, the script samples only training locations.

### Training and evaluation

Rebuild the arrays and train again if you previously used mean-filled data. Preparation writes `location.npy`, `RSRP_data.npy`, `points.txt`, `meta.json` and one-based train, validation and test index files. Hold out approximately 20% of 20 m XY blocks for testing and 12.5% of the remaining blocks for validation. Normalize RSRP using training measurements only. Rank checkpoints by validation MAE and score measured test location–beam pairs by MAE and RMSE in dB.

The default is 20000 optimizer steps. Set `--iterations 5` for a short check. Set `--datadir` and a distinct `--expname` in both commands when changing scenes. The default directory is `logs/radsplatter_675/`. Training writes `ckpts_radsplatter/best.pth`, `last.pth` and `validation_metrics.json`. Set `train.load_ckpt: true` to resume from the last saved step. Testing loads the best checkpoint and writes `test_metrics.json`.

## Citation

```bibtex
@article{wang2025radsplatter,
  title={{RadSplatter}: Extending 3D Gaussian Splatting to Radio Frequencies for Wireless Radiomap Extrapolation},
  author={Wang, Yiheng and Xue, Ye and Zhang, Shutao and Chang, Tsung-Hui},
  journal={arXiv preprint arXiv:2502.12686},
  year={2025},
  url={https://arxiv.org/abs/2502.12686v1}
}
```
