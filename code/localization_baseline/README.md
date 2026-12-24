# User localization / 用户定位

[English](#english) · [任务定义 / Protocol](TASK.md) · [baseline_knn_loc.py](baseline_knn_loc.py) · [安装 / Setup](../README.md)

## 中文

**加权 k 近邻（WKNN）** 根据多小区 RSRP 和有效性掩码估计二维位置。从仓库根目录运行。

```bash
python code/localization_baseline/baseline_knn_loc.py --data-dir NR/002 --seed 42
```

随机抽取约 10% 的有效 MR 构建参考库，其余约 90% 用于评测。仅用参考库拟合标准化器，选取至多 5 个最近指纹，对已知坐标按距离倒数加权。按记录随机划分时，同一物理位置的不同记录可能分属两个集合。

`results/localization/` 保存参考和查询记录编号、邻居与权重、预测坐标及误差统计。报告均值、中位数和 P90，单位为米。

## English

**Weighted k-nearest neighbours (WKNN)** estimates XY coordinates from multi-cell RSRP readings and their validity mask. Run from the repository root.

```bash
python code/localization_baseline/baseline_knn_loc.py --data-dir NR/002 --seed 42
```

Use a random 10% of eligible reports as reference fingerprints and evaluate on the remaining 90%. Fit the standardizer on reference rows only. Find up to five nearest fingerprints and average their reference coordinates with inverse-distance weights. Repeated observations at one physical location may occur in both sets under this row split.

See `results/localization/` for row IDs, neighbours, weights, estimates and errors. The main metrics are mean, median and 90th percentile error in metres.

### GZS

已有 GZS 文件时可指定划分和指纹类型。只加载可信来源的 PKL 文件。Supply a saved split with `--split_path` or omit it to generate a seeded random split. Use only trusted pickle files. For changed training data, specify a new model path or add `--force_retrain`.

```bash
python code/localization_baseline/baseline_knn_loc.py --mr_file data/reports_loc.pkl --pci_info_file data/cell_info.json --direction_file data/direction_vectors.json --split_path data/split_loc.pkl --feature_type rsrp --n_neighbors 5
```

可选的 FAISS 后端需要额外安装 `faiss-cpu`。默认使用 scikit-learn。

For the optional FAISS backend, install `faiss-cpu` and pass `--knn_backend faiss_cpu` to the GZS command. The default backend uses scikit-learn.
