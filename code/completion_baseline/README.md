# RSRP completion / RSRP 补全

[English](#english) · [任务定义 / Protocol](TASK.md) · [baseline_xgb_gzs.py](baseline_xgb_gzs.py) · [安装 / Setup](../../README.md#quick-start)

## 中文

**XGBoost** 为每个有训练目标的波束索引拟合一个回归模型。模型利用同一条 MR 的可见 RSRP、有效性掩码、小区统计量及基站相对位置，预测被遮蔽的实测值。

从仓库根目录运行。下方命令用 10 棵树检查波束级和小区级两种补全流程。

```bash
python code/completion_baseline/baseline_xgb_gzs.py --data-dir NR/002 --xgb-trees 10
```

按论文中的遮蔽比例评估小区级补全时，运行下方命令。默认每个回归模型训练 800 棵树。

```bash
python code/completion_baseline/baseline_xgb_gzs.py --data-dir NR/002 --mask-mode cell_random --mask-ratios 0.2 0.3 0.4 0.5 0.6 0.7 0.8
```

`results/completion/` 保存划分、各比例的 MAE 和 RMSE、逐目标预测和分波束模型。论文使用校园多小区实验，单场景的样本和空间划分不同。

## English

**XGBoost** trains one regressor per observed beam index. Its features include visible measurements, validity masks, cell statistics and relative site positions. From the repository root, check both beam and cell completion with ten trees.

```bash
python code/completion_baseline/baseline_xgb_gzs.py --data-dir NR/002 --xgb-trees 10
```

To sweep the cell masking ratios used in the paper with the default 800 trees per regressor, run the following.

```bash
python code/completion_baseline/baseline_xgb_gzs.py --data-dir NR/002 --mask-mode cell_random --mask-ratios 0.2 0.3 0.4 0.5 0.6 0.7 0.8
```

See `results/completion/` for the split, per-ratio MAE and RMSE in dB, individual predictions and trained models. The single-scene example uses its own spatial split. The paper evaluates multiple campus cells.

### GZS

已有 GZS 格式文件时，可分开运行训练与测试。只加载可信来源的 PKL 文件。If you have the original GZS inputs, train and test with the same split file. Use only trusted pickle files.

```bash
python code/completion_baseline/baseline_xgb_gzs.py --mr_file data/reports.pkl --pci_info_file data/cell_info.json --direction_file data/direction_vectors.json --split_path data/split.pkl --phase train --mask_mode cell_random
python code/completion_baseline/baseline_xgb_gzs.py --mr_file data/reports.pkl --pci_info_file data/cell_info.json --direction_file data/direction_vectors.json --split_path data/split.pkl --phase test --mask_mode cell_random
```
