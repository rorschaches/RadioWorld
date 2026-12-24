"""Weighted k-NN for GZS or RadioWorld NR. Use --data-dir for NR scenes."""
import hashlib
import os
import json
import pickle
import random
import argparse
import logging
import time

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from tqdm import tqdm

from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

try:
    import faiss
except ImportError:
    faiss = None


def setup_logger(args, name='KNN Loc Baseline'):
    os.makedirs(args.log_dir, exist_ok=True)

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    log_file = os.path.join(
        args.log_dir,
        f'{name}_{time.strftime("%Y%m%d_%H%M")}.log'
    )

    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.INFO)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)

    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class MRDataset4_Loc(Dataset):
    """Serving-relative positions and GZS measurement fingerprints."""
    def __init__(
        self,
        mr_file,
        pci_info_file,
        direction_file,
        max_cells=7,
        rsrp_max=-30,
        rsrp_min=-160,
        if_normalize=False,
        max_distance=500
    ):
        self.max_cells = max_cells
        self.rsrp_max = rsrp_max
        self.rsrp_min = rsrp_min
        self.if_normalize = if_normalize
        self.max_distance = max_distance

        with open(mr_file, "rb") as f:
            data = pickle.load(f)
            self.cell_data = data['cell_data']
            self.locations = data['locations']

        with open(direction_file, 'r') as f:
            self.direction_data = json.load(f)

        with open(pci_info_file, 'r') as f:
            self.pci_info = json.load(f)

        self.sample_indices = []
        for i in range(len(self.cell_data)):
            serving_cell_id = int(self.cell_data[i][0][0])
            self.sample_indices.append((serving_cell_id, i))

    def __len__(self):
        return len(self.sample_indices)

    def __getitem__(self, idx):
        serving_cell_id, sample_idx = self.sample_indices[idx]

        serving_cell_pos = self.pci_info[str(serving_cell_id)][0:2]
        cell_data_sample = self.cell_data[sample_idx]
        location = self.locations[sample_idx]

        rsrp = np.zeros((20, 8, 1))
        mask = np.zeros((20, 8), dtype=bool)
        direction = np.zeros((20, 8, 3))
        cell_pos = np.zeros((20, 2))
        cell_power = np.zeros((20, 2))
        beam_num = np.zeros((20, 1))
        beam_scenario = np.zeros((20, 1))

        for cell_idx in range(min(self.max_cells, len(cell_data_sample), 20)):
            if int(cell_data_sample[cell_idx][0]) == -1:
                continue

            cell_rsrp = cell_data_sample[cell_idx][1]
            cell_id = str(int(cell_data_sample[cell_idx][0]))

            cell_pos[cell_idx] = [
                a - b for a, b in zip(self.pci_info[cell_id][0:2], serving_cell_pos)
            ]

            cell_power[cell_idx, 0] = self.pci_info[cell_id][6]
            frequency = self.pci_info[cell_id][7]
            cell_power[cell_idx, 1] = -20 * np.log10(frequency) if frequency > 0 else 0

            beam_num[cell_idx] = self.pci_info[cell_id][9]
            beam_scenario[cell_idx] = self.pci_info[cell_id][8]

            if np.isfinite(cell_rsrp) and cell_rsrp not in (-1, 0):
                if self.if_normalize:
                    rsrp[cell_idx, 0, 0] = (
                        cell_rsrp - self.rsrp_min
                    ) / (
                        self.rsrp_max - self.rsrp_min
                    )
                else:
                    rsrp[cell_idx, 0, 0] = cell_rsrp

                mask[cell_idx, 0] = True

            cell_direction = self.direction_data[cell_id]
            direction[cell_idx, 0] = cell_direction['antenna_angle']

            angles = cell_direction['beam_angle']
            base = 0 if '0' in angles else 1
            for beam_idx in range(min(7, len(cell_data_sample[cell_idx]) - 2)):
                beam_rsrp = cell_data_sample[cell_idx][beam_idx + 2]

                if np.isfinite(beam_rsrp) and beam_rsrp not in (-1, 0):
                    if self.if_normalize:
                        rsrp[cell_idx, beam_idx + 1, 0] = (
                            beam_rsrp - self.rsrp_min
                        ) / (
                            self.rsrp_max - self.rsrp_min
                        )
                    else:
                        rsrp[cell_idx, beam_idx + 1, 0] = beam_rsrp

                    mask[cell_idx, beam_idx + 1] = True
                    direction[cell_idx, beam_idx + 1] = angles.get(str(beam_idx + base), [0, 0, 0])

        relative_location = np.asarray(location[:2], dtype=np.float64) - serving_cell_pos

        return (
            torch.FloatTensor(rsrp),
            torch.BoolTensor(mask),
            torch.FloatTensor(direction),
            torch.FloatTensor(cell_pos),
            torch.FloatTensor(cell_power),
            torch.IntTensor(beam_num),
            torch.IntTensor(beam_scenario),
            torch.FloatTensor(relative_location),
            torch.IntTensor([int(serving_cell_id)])
        )


def build_knn_features(
    rsrp,
    valid_indicator,
    direction,
    cell_pos,
    cell_power,
    beam_num,
    beam_scenario,
    serving_cell_id=None,
    args=None
):
    """
    将一个 batch 的 MR 样本转换为 KNN 可用的二维特征矩阵。

    Args:
        rsrp: [B, 20, 8, 1]
        valid_indicator: [B, 20, 8]
        direction: [B, 20, 8, 3]
        cell_pos: [B, 20, 2]
        cell_power: [B, 20, 2]
        beam_num: [B, 20, 1]
        beam_scenario: [B, 20, 1]

    Returns:
        feature: [B, D]
    """

    rsrp = rsrp.numpy()
    valid_indicator = valid_indicator.numpy()
    direction = direction.numpy()
    cell_pos = cell_pos.numpy()
    cell_power = cell_power.numpy()
    beam_num = beam_num.numpy()
    beam_scenario = beam_scenario.numpy()

    B = rsrp.shape[0]

    valid_cells = valid_indicator.any(axis=2).astype(np.float32)

    # ===============================
    # 1. RSRP 特征
    # ===============================
    rsrp_filled = np.where(
        valid_indicator[..., None],
        rsrp,
        args.rsrp_min
    )

    if args.normalize_rsrp:
        rsrp_filled = np.clip(rsrp_filled, args.rsrp_min, args.rsrp_max)
        rsrp_filled = (
            rsrp_filled - args.rsrp_min
        ) / (
            args.rsrp_max - args.rsrp_min
        )

    rsrp_feat = rsrp_filled.reshape(B, -1)

    # ===============================
    # 2. mask 特征
    # ===============================
    mask_feat = valid_indicator.astype(np.float32).reshape(B, -1)

    # ===============================
    # 3. 方向特征
    # ===============================
    direction_masked = direction * valid_indicator[..., None].astype(np.float32)
    direction_feat = direction_masked.reshape(B, -1)

    # ===============================
    # 4. 小区相对位置特征
    # ===============================
    cell_pos_norm = cell_pos / args.max_distance
    cell_pos_norm = cell_pos_norm * valid_cells[..., None]
    cell_pos_feat = cell_pos_norm.reshape(B, -1)

    # ===============================
    # 5. 小区功率 / 频段特征
    # ===============================
    cell_power_masked = cell_power * valid_cells[..., None]
    cell_power_feat = cell_power_masked.reshape(B, -1)

    # ===============================
    # 6. beam 数量和场景
    # ===============================
    beam_num_feat = beam_num.astype(np.float32)
    beam_num_feat = beam_num_feat * valid_cells[..., None]
    beam_num_feat = beam_num_feat.reshape(B, -1)

    beam_scenario_feat = beam_scenario.astype(np.float32)
    beam_scenario_feat = beam_scenario_feat * valid_cells[..., None]
    beam_scenario_feat = beam_scenario_feat.reshape(B, -1)

    # ===============================
    # 7. 拼接特征
    # ===============================
    if args.feature_type == 'rsrp':
        feature = np.concatenate([
            rsrp_feat,
            mask_feat
        ], axis=1)

    elif args.feature_type == 'rsrp_pos':
        feature = np.concatenate([
            rsrp_feat,
            mask_feat,
            cell_pos_feat
        ], axis=1)

    elif args.feature_type == 'all':
        feature = np.concatenate([
            rsrp_feat,
            mask_feat,
            direction_feat,
            cell_pos_feat,
            cell_power_feat,
            beam_num_feat,
            beam_scenario_feat
        ], axis=1)

    else:
        raise ValueError(f"Unknown feature_type: {args.feature_type}")

    feature = feature.astype(np.float32)
    feature = np.nan_to_num(
        feature,
        nan=0.0,
        posinf=1e6,
        neginf=-1e6
    ).astype(np.float32)

    return feature


def extract_dataset_features(dataset, args, logger, desc='Extracting'):
    """
    从 dataset 中提取 KNN 特征和位置标签
    """
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=False
    )

    all_features = []
    all_locations = []
    all_serving_ids = []

    for batch in tqdm(loader, desc=desc):
        (
            rsrp,
            valid_indicator,
            direction,
            cell_pos,
            cell_power,
            beam_num,
            beam_scenario,
            true_location,
            serving_cell_id
        ) = batch

        feature = build_knn_features(
            rsrp=rsrp,
            valid_indicator=valid_indicator,
            direction=direction,
            cell_pos=cell_pos,
            cell_power=cell_power,
            beam_num=beam_num,
            beam_scenario=beam_scenario,
            serving_cell_id=serving_cell_id,
            args=args
        )

        all_features.append(feature)
        all_locations.append(true_location.numpy())
        all_serving_ids.append(serving_cell_id.numpy())

    X = np.concatenate(all_features, axis=0).astype(np.float32)
    y = np.concatenate(all_locations, axis=0).astype(np.float32)
    serving_ids = np.concatenate(all_serving_ids, axis=0).reshape(-1)

    logger.info(f"{desc} finished.")
    logger.info(f"Feature shape: {X.shape}")
    logger.info(f"Location shape: {y.shape}")

    return X, y, serving_ids


def faiss_search_batched(index, X, topk=1, batch_size=50000, desc='FAISS searching'):
    """
    FAISS CPU 分 batch 搜索，避免一次性占用太多内存。

    FAISS IndexFlatL2 返回的是 squared L2 distance。
    """
    all_D = []
    all_I = []

    n = X.shape[0]

    for start in tqdm(range(0, n, batch_size), desc=desc):
        end = min(start + batch_size, n)

        xb = np.ascontiguousarray(
            X[start:end].astype(np.float32)
        )

        D, I = index.search(xb, topk)

        all_D.append(D)
        all_I.append(I)

    D_all = np.concatenate(all_D, axis=0)
    I_all = np.concatenate(all_I, axis=0)

    return D_all, I_all


def sklearn_search_batched(knn_model, X, topk=1, batch_size=50000, desc='sklearn KNN searching'):
    """
    sklearn NearestNeighbors 分 batch 搜索。
    """
    all_D = []
    all_I = []

    n = X.shape[0]

    for start in tqdm(range(0, n, batch_size), desc=desc):
        end = min(start + batch_size, n)

        xb = X[start:end]

        D, I = knn_model.kneighbors(
            xb,
            n_neighbors=topk,
            return_distance=True
        )

        all_D.append(D.astype(np.float32))
        all_I.append(I.astype(np.int64))

    D_all = np.concatenate(all_D, axis=0)
    I_all = np.concatenate(all_I, axis=0)

    return D_all, I_all


def aggregate_knn_locations(neighbor_distances, neighbor_indices, y_train, args):
    """
    根据 KNN 检索结果聚合位置。

    Args:
        neighbor_distances:
            如果来自 sklearn，是 L2 distance。
            如果来自 FAISS CPU，这里传入前应转为 L2 distance。
        neighbor_indices: [N, K]
        y_train: [N_train, 2]

    Returns:
        pred_locations: [N, 2]
    """

    top_locations = y_train[neighbor_indices]

    if args.knn_aggregate == 'median':
        pred_locations = np.median(top_locations, axis=1).astype(np.float32)
        return pred_locations

    if args.knn_aggregate != 'mean':
        raise ValueError(f"Unknown knn_aggregate: {args.knn_aggregate}")

    if args.knn_weight == 'uniform':
        pred_locations = top_locations.mean(axis=1)

    elif args.knn_weight == 'distance':
        distances = np.maximum(neighbor_distances, 0.0)

        weights = 1.0 / (distances + args.knn_eps)
        weights = weights / weights.sum(axis=1, keepdims=True)

        pred_locations = np.sum(
            top_locations * weights[..., None],
            axis=1
        )

    else:
        raise ValueError(f"Unknown knn_weight: {args.knn_weight}")

    return pred_locations.astype(np.float32)


def train_knn_baseline(X_train, y_train, args, logger):
    """
    训练 KNN baseline。

    KNN 本身没有显式训练过程：
    1. fit StandardScaler
    2. 保存标准化后的训练特征
    3. 构建最近邻索引
    """

    logger.info("=" * 60)
    logger.info("Training KNN localization baseline")
    logger.info("=" * 60)

    n_train, dim = X_train.shape
    n_neighbors = min(args.n_neighbors, n_train)

    logger.info(f"Train samples: {n_train}")
    logger.info(f"Feature dim: {dim}")
    logger.info(f"K neighbors: {n_neighbors}")
    logger.info(f"KNN backend: {args.knn_backend}")
    logger.info(f"KNN weight: {args.knn_weight}")
    logger.info(f"KNN aggregate: {args.knn_aggregate}")

    # ===============================
    # 1. 标准化
    # ===============================
    logger.info("Fitting StandardScaler...")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    X_train_scaled = np.nan_to_num(
        X_train_scaled,
        nan=0.0,
        posinf=1e6,
        neginf=-1e6
    ).astype(np.float32)

    X_train_scaled = np.ascontiguousarray(X_train_scaled)
    y_train = y_train.astype(np.float32)

    # ===============================
    # 2. 构建 KNN 索引
    # ===============================
    if args.knn_backend == 'faiss_cpu':
        if faiss is None:
            raise ImportError(
                "faiss is not installed, but --knn_backend faiss_cpu was selected."
            )

        logger.info("Building FAISS CPU IndexFlatL2...")

        index = faiss.IndexFlatL2(dim)
        index.add(X_train_scaled)

        logger.info(f"FAISS CPU index ntotal: {index.ntotal}")

        # 为了让 pickle 保存更稳，保存序列化后的 index
        faiss_index_bytes = faiss.serialize_index(index)

        model_dict = {
            'backend': 'faiss_cpu',
            'scaler': scaler,
            'faiss_index_bytes': faiss_index_bytes,
            'y_train': y_train,
            'n_neighbors': n_neighbors,
            'feature_dim': dim,
            'args': vars(args)
        }

    elif args.knn_backend == 'sklearn':
        logger.info("Building sklearn NearestNeighbors...")

        knn_model = NearestNeighbors(
            n_neighbors=n_neighbors,
            algorithm=args.sklearn_knn_algorithm,
            metric='euclidean',
            n_jobs=args.n_jobs
        )

        knn_model.fit(X_train_scaled)

        model_dict = {
            'backend': 'sklearn',
            'scaler': scaler,
            'knn_model': knn_model,
            'y_train': y_train,
            'n_neighbors': n_neighbors,
            'feature_dim': dim,
            'args': vars(args)
        }

    else:
        raise ValueError(f"Unknown knn_backend: {args.knn_backend}")

    logger.info("KNN baseline training/index building finished.")

    return model_dict


def predict_knn_faiss_cpu(model_dict, X_test, args):
    """
    FAISS CPU KNN 定位预测。
    """

    if faiss is None:
        raise ImportError(
            "faiss is not installed, but model backend is faiss_cpu."
        )

    scaler = model_dict['scaler']
    y_train = model_dict['y_train']
    n_neighbors = model_dict['n_neighbors']

    X_test_scaled = scaler.transform(X_test)

    X_test_scaled = np.nan_to_num(
        X_test_scaled,
        nan=0.0,
        posinf=1e6,
        neginf=-1e6
    ).astype(np.float32)

    X_test_scaled = np.ascontiguousarray(X_test_scaled)

    index = faiss.deserialize_index(model_dict['faiss_index_bytes'])

    topk = min(args.n_neighbors, n_neighbors, index.ntotal)

    D_squared, I = faiss_search_batched(
        index=index,
        X=X_test_scaled,
        topk=topk,
        batch_size=args.knn_search_batch_size,
        desc='Predicting with FAISS CPU KNN'
    )

    # FAISS 返回 squared L2 distance，这里转成 L2 distance
    D = np.sqrt(np.maximum(D_squared, 0.0)).astype(np.float32)

    pred_locations = aggregate_knn_locations(
        neighbor_distances=D,
        neighbor_indices=I,
        y_train=y_train,
        args=args
    )

    return pred_locations


def predict_knn_sklearn(model_dict, X_test, args):
    """
    sklearn KNN 定位预测。
    """

    scaler = model_dict['scaler']
    knn_model = model_dict['knn_model']
    y_train = model_dict['y_train']
    n_neighbors = model_dict['n_neighbors']

    X_test_scaled = scaler.transform(X_test)

    X_test_scaled = np.nan_to_num(
        X_test_scaled,
        nan=0.0,
        posinf=1e6,
        neginf=-1e6
    ).astype(np.float32)

    topk = min(args.n_neighbors, n_neighbors)

    D, I = sklearn_search_batched(
        knn_model=knn_model,
        X=X_test_scaled,
        topk=topk,
        batch_size=args.knn_search_batch_size,
        desc='Predicting with sklearn KNN'
    )

    pred_locations = aggregate_knn_locations(
        neighbor_distances=D,
        neighbor_indices=I,
        y_train=y_train,
        args=args
    )

    return pred_locations


def predict_knn(model_dict, X_test, args):
    """
    根据 model_dict['backend'] 选择 KNN 预测方式。
    """

    backend = model_dict.get('backend', args.knn_backend)

    if backend == 'faiss_cpu':
        return predict_knn_faiss_cpu(
            model_dict=model_dict,
            X_test=X_test,
            args=args
        )

    elif backend == 'sklearn':
        return predict_knn_sklearn(
            model_dict=model_dict,
            X_test=X_test,
            args=args
        )

    else:
        raise ValueError(f"Unknown backend in model_dict: {backend}")


def evaluate_location(pred_locations, true_locations, logger):
    """
    计算定位指标
    """

    distance_errors = np.sqrt(
        np.sum((pred_locations - true_locations) ** 2, axis=1)
    )

    mean_error = np.mean(distance_errors)
    median_error = np.median(distance_errors)
    p67_error = np.percentile(distance_errors, 67)
    p90_error = np.percentile(distance_errors, 90)
    p95_error = np.percentile(distance_errors, 95)

    logger.info("\n" + "=" * 60)
    logger.info("KNN Location Test Results:")
    logger.info("=" * 60)
    logger.info(f"Mean Error: {mean_error:.2f}m")
    logger.info(f"Median Error: {median_error:.2f}m")
    logger.info(f"67th Percentile: {p67_error:.2f}m")
    logger.info(f"90th Percentile: {p90_error:.2f}m")
    logger.info(f"95th Percentile: {p95_error:.2f}m")
    logger.info("=" * 60)

    return {
        'mean_error': mean_error,
        'median_error': median_error,
        'p67_error': p67_error,
        'p90_error': p90_error,
        'p95_error': p95_error,
        'distance_errors': distance_errors
    }


def create_or_load_split(dataset, args, logger):

    if args.split_path is not None and os.path.exists(args.split_path):
        logger.info(f"Found existing split file: {args.split_path}")

        with open(args.split_path, 'rb') as f:
            split_info = pickle.load(f)

        train_indices = split_info['train_indices']
        test_indices = split_info['test_indices']

        logger.info(f"Loaded split with train_ratio={split_info.get('train_ratio', 'unknown')}")

    else:
        logger.info("No existing split found, creating new split.")

        dataset_size = len(dataset)
        indices = list(range(dataset_size))
        random.shuffle(indices)

        if dataset_size < 2:
            raise ValueError('At least two reports required')
        split = max(1, int(np.floor(args.train_ratio * dataset_size)))

        train_indices = indices[:split]
        test_indices = indices[split:]

        split_info = {
            'train_indices': train_indices,
            'test_indices': test_indices,
            'train_ratio': args.train_ratio,
            'seed': args.seed
        }

        if args.split_path is not None:
            split_dir = os.path.dirname(args.split_path)
            if split_dir != '':
                os.makedirs(split_dir, exist_ok=True)

            with open(args.split_path, 'wb') as f:
                pickle.dump(split_info, f)

            logger.info(f"New split saved to: {args.split_path}")

    for group in (train_indices, test_indices):
        if not len(group) or len(set(group)) != len(group) or min(group) < 0 or max(group) >= len(dataset):
            raise ValueError("Invalid GZS split indices")
    if set(train_indices).intersection(test_indices):
        raise ValueError("Overlapping reference and test indices")
    train_dataset = Subset(dataset, train_indices)
    test_dataset = Subset(dataset, test_indices)

    logger.info(f"Train samples: {len(train_dataset)}")
    logger.info(f"Test samples: {len(test_dataset)}")

    return train_dataset, test_dataset


def load_knn_baseline(model_save_path, logger):
    """
    从 model_save_path 加载已经训练好的 KNN baseline。
    """
    logger.info("=" * 60)
    logger.info("Loading existing KNN baseline")
    logger.info("=" * 60)
    logger.info(f"Model path: {model_save_path}")

    with open(model_save_path, "rb") as f:
        model_dict = pickle.load(f)

    logger.info("Existing KNN baseline loaded successfully.")
    logger.info(f"Loaded backend: {model_dict.get('backend', 'unknown')}")
    logger.info(f"Loaded feature dim: {model_dict.get('feature_dim', 'unknown')}")
    logger.info(f"Loaded n_neighbors: {model_dict.get('n_neighbors', 'unknown')}")

    return model_dict


def save_knn_baseline(model_dict, model_save_path, logger):
    """
    保存 KNN baseline。
    """
    model_dir = os.path.dirname(model_save_path)
    if model_dir != "":
        os.makedirs(model_dir, exist_ok=True)

    with open(model_save_path, "wb") as f:
        pickle.dump(model_dict, f)

    logger.info(f"KNN baseline saved to: {model_save_path}")


def check_loaded_model_feature_dim(model_dict, X_test, logger):
    """
    检查加载模型的特征维度是否和当前提取的测试特征一致。
    """
    saved_dim = model_dict.get("feature_dim", None)

    if saved_dim is None:
        logger.warning("Loaded model does not contain 'feature_dim'. Skip dimension check.")
        return

    current_dim = X_test.shape[1]

    if int(saved_dim) != int(current_dim):
        raise ValueError(
            f"Feature dimension mismatch between loaded model and current data. "
            f"Loaded model feature_dim={saved_dim}, current X_test dim={current_dim}. "
            f"Please check --feature_type, --max_cells, --normalize_rsrp, etc., "
            f"or delete the old model and retrain."
        )

    logger.info(f"Feature dimension check passed: {current_dim}")


def gzs_main():
    parser = argparse.ArgumentParser(description=__doc__, epilog="NR example: --data-dir NR/002")
    for name in ("mr_file", "pci_info_file", "direction_file"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--split_path")
    parser.add_argument("--save_dir", default="checkpoints_loc")
    parser.add_argument("--log_dir", default="logs_loc")
    parser.add_argument("--model_save_path")
    parser.add_argument(
        "--force_retrain",
        action="store_true",
        default=False,
        help="If set, ignore existing model_save_path and retrain the KNN baseline."
    )

    # 数据参数
    parser.add_argument('--max_cells', type=int, default=7)
    parser.add_argument('--max_distance', type=float, default=500)
    parser.add_argument('--rsrp_min', type=float, default=-160)
    parser.add_argument('--rsrp_max', type=float, default=-30)
    parser.add_argument('--normalize_rsrp', action='store_true', default=False)

    # KNN 参数
    parser.add_argument(
        '--knn_backend',
        type=str,
        default='sklearn',
        choices=['faiss_cpu', 'sklearn'],
        help='KNN backend: faiss_cpu is usually faster; sklearn is pure sklearn CPU'
    )
    parser.add_argument(
        '--n_neighbors',
        type=int,
        default=5,
        help='Number of nearest training samples used for localization'
    )
    parser.add_argument(
        '--knn_weight',
        type=str,
        default='distance',
        choices=['uniform', 'distance'],
        help='uniform: average locations; distance: inverse-distance weighted average'
    )
    parser.add_argument(
        '--knn_aggregate',
        type=str,
        default='mean',
        choices=['mean', 'median'],
        help='How to aggregate neighbor locations'
    )
    parser.add_argument(
        '--knn_eps',
        type=float,
        default=1e-6,
        help='Small epsilon for inverse-distance weighting'
    )
    parser.add_argument(
        '--knn_search_batch_size',
        type=int,
        default=50000,
        help='Batch size for KNN search'
    )

    # sklearn KNN 参数
    parser.add_argument(
        '--sklearn_knn_algorithm',
        type=str,
        default='brute',
        choices=['auto', 'ball_tree', 'kd_tree', 'brute'],
        help='sklearn NearestNeighbors algorithm'
    )
    parser.add_argument(
        '--n_jobs',
        type=int,
        default=-1,
        help='n_jobs for sklearn NearestNeighbors'
    )

    # 特征类型
    parser.add_argument(
        '--feature_type',
        type=str,
        default='rsrp',
        choices=['rsrp', 'rsrp_pos', 'all']
    )

    # 训练测试划分
    parser.add_argument('--train_ratio', type=float, default=0.1)

    # 其他
    parser.add_argument('--batch_size', type=int, default=4096)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42)

    args = parser.parse_args()

    if not 0 < args.train_ratio < 1 or not 1 <= args.max_cells <= 20 or args.n_neighbors < 1:
        parser.error("Invalid train_ratio, max_cells or n_neighbors")
    if args.knn_eps <= 0 or args.max_distance <= 0 or args.rsrp_min >= args.rsrp_max:
        parser.error("Invalid distance, RSRP range or weighting epsilon")
    if not args.model_save_path:
        args.model_save_path = os.path.join(args.save_dir, "knn_baseline.pkl")
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

    model_dir = os.path.dirname(args.model_save_path)
    if model_dir != '':
        os.makedirs(model_dir, exist_ok=True)

    logger = setup_logger(args)
    set_seed(args.seed)

    logger.info("=" * 60)
    logger.info("KNN Localization Baseline Starting")
    logger.info("=" * 60)
    logger.info(f"Arguments: {vars(args)}")

    if args.knn_backend == 'faiss_cpu' and faiss is None:
        raise ImportError(
            "You selected --knn_backend faiss_cpu, but faiss is not installed."
        )

    if args.knn_backend == 'faiss_cpu':
        logger.info("Using FAISS CPU for KNN search.")
        try:
            logger.info(f"FAISS version: {faiss.__version__}")
        except Exception:
            pass

    # ===============================
    # 1. 加载数据集
    # ===============================
    logger.info("Loading dataset...")

    dataset = MRDataset4_Loc(
        mr_file=args.mr_file,
        pci_info_file=args.pci_info_file,
        direction_file=args.direction_file,
        max_cells=args.max_cells,
        rsrp_max=args.rsrp_max,
        rsrp_min=args.rsrp_min,
        if_normalize=False,
        max_distance=args.max_distance
    )

    logger.info(f"Dataset loaded. Total samples: {len(dataset)}")

    # ===============================
    # 2. 加载或创建划分
    # ===============================
    train_dataset, test_dataset = create_or_load_split(
        dataset,
        args,
        logger
    )

    # ===============================
    # 3. 如果模型存在，则直接加载；否则训练并保存
    # ===============================
    digest = hashlib.sha256()
    for path in (args.mr_file, args.pci_info_file, args.direction_file):
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(block)
    digest.update(np.asarray(train_dataset.indices, dtype=np.int64).tobytes())
    digest.update(str((args.max_cells, args.max_distance, args.feature_type, args.normalize_rsrp,
                       args.rsrp_min, args.rsrp_max, args.knn_backend, args.n_neighbors)).encode())
    identity = digest.hexdigest()
    model_exists = (
        args.model_save_path is not None
        and os.path.isfile(args.model_save_path)
        and os.path.getsize(args.model_save_path) > 0
    )

    if model_exists and not args.force_retrain:
        logger.info(f"Found existing model: {args.model_save_path}")
        logger.info("Skip training and load model directly.")

        model_dict = load_knn_baseline(
            model_save_path=args.model_save_path,
            logger=logger
        )

        if model_dict.get("data_id") != identity:
            raise ValueError("Different data, features or split. Use --force_retrain or a new model path.")

        # 加载已有模型时，不需要提取 train 特征
        # 但仍然需要提取 test 特征用于测试
        X_test, y_test, serving_test = extract_dataset_features(
            test_dataset,
            args,
            logger,
            desc='Extracting test features'
        )

        # 检查当前 test 特征维度是否和保存模型一致
        check_loaded_model_feature_dim(
            model_dict=model_dict,
            X_test=X_test,
            logger=logger
        )

    else:
        if args.force_retrain:
            logger.info("--force_retrain is set. Existing model will be ignored.")
        else:
            logger.info(f"No existing model found at: {args.model_save_path}")
            logger.info("Training a new KNN baseline.")

        # 只有需要训练时，才提取 train 特征
        X_train, y_train, serving_train = extract_dataset_features(
            train_dataset,
            args,
            logger,
            desc='Extracting train features'
        )

        X_test, y_test, serving_test = extract_dataset_features(
            test_dataset,
            args,
            logger,
            desc='Extracting test features'
        )

        # 构建 KNN baseline
        model_dict = train_knn_baseline(
            X_train,
            y_train,
            args,
            logger
        )

        model_dict['data_id'] = identity
        # 保存 KNN baseline
        save_knn_baseline(
            model_dict=model_dict,
            model_save_path=args.model_save_path,
            logger=logger
        )

    # ===============================
    # 6. 测试
    # ===============================
    pred_locations = predict_knn(
        model_dict,
        X_test,
        args
    )

    results = evaluate_location(
        pred_locations,
        y_test,
        logger
    )

    logger.info("KNN baseline finished.")


def nr_features(data):
    from common import nr_tensors
    values, valid, _, direction, positions, power, counts, scenarios = nr_tensors(data, for_completion=False)
    settings = argparse.Namespace(rsrp_min=-160, rsrp_max=-30, normalize_rsrp=False,
                                  feature_type="rsrp", max_distance=500)
    features = build_knn_features(
        *(torch.from_numpy(v) for v in (values, valid, direction, positions, power, counts, scenarios)),
        args=settings)
    return features, np.flatnonzero(valid.any(axis=(1, 2)))


def nr_predict(features, reference_xy, ref, query):
    settings = argparse.Namespace(n_neighbors=5, knn_backend="sklearn", knn_weight="distance",
                                  knn_aggregate="mean", knn_eps=1e-6, sklearn_knn_algorithm="brute",
                                  n_jobs=1, knn_search_batch_size=2048)
    model = train_knn_baseline(features[ref], reference_xy, settings, logging.getLogger(__name__))
    distances, neighbors = sklearn_search_batched(
        model["knn_model"], model["scaler"].transform(features[query]),
        topk=model["n_neighbors"], batch_size=settings.knn_search_batch_size)
    predicted = aggregate_knn_locations(distances, neighbors, model["y_train"], settings)
    weights = 1.0 / (np.maximum(distances, 0.0) + settings.knn_eps)
    weights /= weights.sum(axis=1, keepdims=True)
    return predicted, neighbors, weights, distances


def run(data, args, run_id):
    from common import save_csv, save_json, save_demo, demo_header, flattened, location_metrics, content_id
    features, eligible = nr_features(data)
    if len(eligible) < 2:
        raise ValueError("Need at least two measured fingerprints")
    order = eligible.tolist()
    random.Random(args.seed).shuffle(order)
    n = max(1, int(0.1 * len(order)))
    ref, query = np.asarray(order[:n]), np.asarray(order[n:])
    xy = data["xyz"][:, :2]
    # A single NR scene has one serving site. Translate before float32 aggregation.
    origin = xy[ref].mean(axis=0)
    pred, neighbors, weights, distances = nr_predict(features, xy[ref] - origin, ref, query)
    pred = pred.astype(np.float64) + origin
    truth = xy[query]
    metrics = location_metrics(truth, pred)
    errors = np.linalg.norm(pred - truth, axis=1)
    metrics.update(reference_rows=n, query_rows=len(query), k=neighbors.shape[1],
                   feature_type="rsrp", feature_dimensions=features.shape[1],
                   p67_le_m=float(np.percentile(errors, 67)), p95_le_m=float(np.percentile(errors, 95)))
    rows, pids = data["row_ids"], data["position_ids"]
    split = {"seed": args.seed, "train_ratio": 0.1, "unit": "random MR rows",
             "reference_mr_row_ids": rows[ref].tolist(), "query_mr_row_ids": rows[query].tolist(),
             "reference_position_ids": np.unique(pids[ref]).tolist(),
             "query_position_ids": np.unique(pids[query]).tolist(), "coordinate_system": data["frame"]}
    split_id = content_id(split)
    out = args.output_dir / "localization"
    save_json(out / "metrics.json", metrics)
    save_json(out / "split.json", {"split_id": split_id, **split})
    save_csv(out / "predictions.csv",
             ["mr_row_id", "position_id", "truth_x_m", "truth_y_m", "prediction_x_m", "prediction_y_m", "error_m"],
             ([int(rows[i]), int(pids[i]), *t, *p, float(e)] for i, t, p, e in zip(query, truth, pred, errors)))
    save_json(out / "neighbors.json",
              [{"mr_row_id": int(rows[i]), "reference_mr_row_ids": rows[ref[idx]].tolist(),
                "distances": d.tolist(), "weights": w.tolist()}
               for i, idx, w, d in zip(query, neighbors, weights, distances)])
    method = "Weighted k-NN (RSRP and validity mask, standardized on reference rows)"
    payload = demo_header(data, "localization", method, run_id, split_id, metrics, args.seed)
    payload["reference_position_ids"] = split["reference_position_ids"]
    payload["samples"] = [
        {"mr_row_id": int(rows[i]), "position_id": int(pids[i]), "truth_xy": truth[j].tolist(),
         "pred_xy": pred[j].tolist(), "error_m": float(errors[j]), "fingerprint": flattened(data["cells"][i]),
         "reference_position_ids": pids[ref[neighbors[j]]].tolist(), "weights": weights[j].tolist()}
        for j, i in enumerate(query)]
    save_demo(args.demo_dir, "localization", payload)
    return {"task_id": "localization", "method": method, "split_id": split_id, "metrics": metrics}


def main():
    import sys
    from pathlib import Path
    if any(arg == "--data-dir" or arg.startswith("--data-dir=") for arg in sys.argv):
        here = Path(__file__).resolve().parent
        for root in (here, here.parent, here / "RSRP Completion&Localization"):
            if (root / "common.py").is_file():
                sys.path.insert(0, str(root))
                break
        from common import run_nr
        run_nr("localization", run)
    else:
        gzs_main()


if __name__ == "__main__":
    main()
