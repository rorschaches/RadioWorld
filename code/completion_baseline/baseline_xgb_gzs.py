"""XGBoost completion for GZS or RadioWorld NR. Use --data-dir for NR scenes."""
import argparse
import os
import time
import json
import pickle
import random
import logging
from typing import List, Dict, Optional, Tuple, Any

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from tqdm import tqdm

try:
    from xgboost import XGBRegressor
except Exception as e:
    raise ImportError("Please install xgboost first: pip install xgboost") from e


PARAM_TYPES = [
    "all_modified",
    "azimuth",
    "tilt",
    "power_re",
    "digital_azimuth",
    "electrical_tilt",
    "beam_scenario",
]

POSITION_GROUP_TYPES = [
    "mask_cells_all",
    "mask_cells_diff_pos",
    "mask_cells_same_pos_diff_freq",
    "mask_cells_same_pos_same_freq",
    "mask_cells_not_in_pci_dict",
]


def setup_logger(log_dir: str, name: str = "XGBContextPublicBaseline"):
    os.makedirs(log_dir, exist_ok=True)

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    if len(logger.handlers) > 0:
        return logger

    log_file = os.path.join(log_dir, f"{name}_{time.strftime('%Y%m%d_%H%M%S')}.log")

    fh = logging.FileHandler(log_file, encoding="utf-8")
    ch = logging.StreamHandler()

    fh.setLevel(logging.INFO)
    ch.setLevel(logging.INFO)

    formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)

    logger.addHandler(fh)
    logger.addHandler(ch)

    logger.info("=" * 100)
    logger.info("Logger initialized.")
    logger.info(f"Log file: {log_file}")
    logger.info("=" * 100)

    return logger


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def mean_or_nan(values):
    if len(values) == 0:
        return float("nan")

    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]

    if arr.size == 0:
        return float("nan")

    return float(np.mean(arr))


def mean_p10_p90(values):
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")

    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]

    if arr.size == 0:
        return float("nan"), float("nan"), float("nan")

    return (
        float(np.mean(arr)),
        float(np.percentile(arr, 10)),
        float(np.percentile(arr, 90)),
    )


def extend_list(dst, tensor):
    if tensor is None:
        return
    if tensor.numel() == 0:
        return
    dst.extend(tensor.detach().cpu().tolist())


def format_float(x, digits=4):
    if x is None:
        return "nan"

    try:
        x = float(x)
    except Exception:
        return "nan"

    if not np.isfinite(x):
        return "nan"

    return f"{x:.{digits}f}"


def format_metric_p10p90(value, p10, p90, digits=4):
    return (
        f"{format_float(value, digits)}"
        f"[{format_float(p10, digits)}, {format_float(p90, digits)}]"
    )


def build_compact_summary(result: Dict[str, Any], digits: int = 4) -> str:
    mae_summary = (
        f"{format_metric_p10p90(result['rsrp_mae'], result['rsrp_mae_p10'], result['rsrp_mae_p90'], digits)},"
        f"{format_metric_p10p90(result['rsrp_mae_serving'], result['rsrp_mae_serving_p10'], result['rsrp_mae_serving_p90'], digits)},"
        f"{format_metric_p10p90(result['rsrp_mae_neighbor'], result['rsrp_mae_neighbor_p10'], result['rsrp_mae_neighbor_p90'], digits)}"
    )

    rmse_summary = (
        f"{format_metric_p10p90(result['rsrp_rmse'], result['rsrp_rmse_p10'], result['rsrp_rmse_p90'], digits)},"
        f"{format_metric_p10p90(result['rsrp_rmse_serving'], result['rsrp_rmse_serving_p10'], result['rsrp_rmse_serving_p90'], digits)},"
        f"{format_metric_p10p90(result['rsrp_rmse_neighbor'], result['rsrp_rmse_neighbor_p10'], result['rsrp_rmse_neighbor_p90'], digits)}"
    )

    nmse_summary = (
        f"{format_metric_p10p90(result['rsrp_nmse'], result['rsrp_nmse_p10'], result['rsrp_nmse_p90'], digits)},"
        f"{format_metric_p10p90(result['rsrp_nmse_serving'], result['rsrp_nmse_serving_p10'], result['rsrp_nmse_serving_p90'], digits)},"
        f"{format_metric_p10p90(result['rsrp_nmse_neighbor'], result['rsrp_nmse_neighbor_p10'], result['rsrp_nmse_neighbor_p90'], digits)}"
    )

    r2_summary = format_float(result.get("r2_masked_global", float("nan")), digits)

    return f"{mae_summary}/{rmse_summary}/{nmse_summary}/{r2_summary}"


def parse_int_list(x) -> List[int]:
    if x is None:
        return []

    if isinstance(x, (list, tuple, set)):
        return [int(v) for v in x]

    if isinstance(x, str):
        s = x.strip()
        if len(s) == 0:
            return []
        s = s.replace(",", " ")
        return [int(v) for v in s.split() if len(v.strip()) > 0]

    raise TypeError(f"Unsupported int list type: {type(x)}")


def safe_float(x, default=0.0):
    try:
        v = float(x)
        if not np.isfinite(v):
            return default
        return v
    except Exception:
        return default


def load_any(path: str):
    if path is None or len(str(path)) == 0:
        return None

    if not os.path.exists(path):
        raise FileNotFoundError(path)

    if path.endswith(".json"):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    if path.endswith(".pkl") or path.endswith(".pickle"):
        with open(path, "rb") as f:
            return pickle.load(f)

    if path.endswith(".pt") or path.endswith(".pth"):
        obj = torch.load(path, map_location="cpu")
        if isinstance(obj, torch.Tensor):
            obj = obj.numpy()
        return obj

    raise ValueError(f"Unsupported file format: {path}")


def extract_cell_list(obj) -> List[int]:
    if obj is None:
        return []

    if isinstance(obj, dict):
        for key in ["cells", "cell_ids", "mask_cells", "ids", "values"]:
            if key in obj:
                obj = obj[key]
                break
        else:
            return []

    if isinstance(obj, np.ndarray):
        obj = obj.tolist()

    if isinstance(obj, (list, tuple, set)):
        return [int(x) for x in obj]

    return []


def get_first_existing_list(data: Dict[str, Any], keys: List[str]) -> List[int]:
    for key in keys:
        if key in data:
            return extract_cell_list(data[key])
    return []


def detect_cell_group_format(data: Dict[str, Any], group_format: str = "auto") -> str:
    group_format = "auto" if group_format is None else str(group_format).lower()

    if group_format in ["position", "pos", "pos_freq", "cluster"]:
        return "position"

    if group_format in ["param", "parameter", "para"]:
        return "param"

    if group_format != "auto":
        raise ValueError(
            f"Unsupported cell_group_format={group_format}. "
            f"Choose from auto / position / param."
        )

    keys = set(data.keys())

    position_keys = {
        "diff_pos_cells",
        "same_pos_diff_freq_cells",
        "same_pos_same_freq_cells",
        "not_in_pci_dict_cells",
        "mask_cells_all",
        "mask_cells_diff_pos",
        "mask_cells_same_pos_diff_freq",
        "mask_cells_same_pos_same_freq",
        "cell_mask_all_new",
        "cell_mask_diff_pos",
        "cell_mask_same_pos_diff_freq",
        "cell_mask_same_pos_same_freq",
    }

    param_keys = set(PARAM_TYPES)

    if len(keys & param_keys) >= 2:
        return "param"

    if len(keys & position_keys) >= 2:
        return "position"

    raise ValueError(
        "Cannot auto-detect cell group file format. "
        f"Existing keys are: {list(data.keys())}. "
        "Expected position group keys or param group keys."
    )


def load_cell_group_file(
    path: str,
    logger=None,
    group_format: str = "auto",
) -> Dict[str, Any]:
    if path is None or len(str(path)) == 0:
        raise ValueError("cell_group_file is empty.")

    if not os.path.exists(path):
        raise FileNotFoundError(f"Cell group file not found: {path}")

    if path.endswith(".json"):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    elif path.endswith(".pkl") or path.endswith(".pickle"):
        with open(path, "rb") as f:
            data = pickle.load(f)
    else:
        raise ValueError(
            f"Unsupported cell_group_file format: {path}. "
            f"Please use .json / .pkl / .pickle"
        )

    if not isinstance(data, dict):
        raise TypeError(f"Cell group file should contain dict, got {type(data)}")

    fmt = detect_cell_group_format(data, group_format=group_format)

    if fmt == "position":
        diff_pos_cells = get_first_existing_list(
            data,
            [
                "mask_cells_diff_pos",
                "cell_mask_diff_pos",
                "diff_pos_cells",
            ],
        )

        same_pos_diff_freq_cells = get_first_existing_list(
            data,
            [
                "mask_cells_same_pos_diff_freq",
                "cell_mask_same_pos_diff_freq",
                "same_pos_diff_freq_cells",
            ],
        )

        same_pos_same_freq_cells = get_first_existing_list(
            data,
            [
                "mask_cells_same_pos_same_freq",
                "cell_mask_same_pos_same_freq",
                "same_pos_same_freq_cells",
            ],
        )

        not_in_pci_dict_cells = get_first_existing_list(
            data,
            [
                "mask_cells_not_in_pci_dict",
                "cell_mask_not_in_pci_dict",
                "not_in_pci_dict_cells",
            ],
        )

        all_from_file = get_first_existing_list(
            data,
            [
                "mask_cells_all",
                "cell_mask_all_new",
                "all_new_cells",
                "test_only_cell_ids",
            ],
        )

        if len(all_from_file) > 0:
            mask_cells_all = sorted(set(all_from_file))
        else:
            mask_cells_all = sorted(
                set(diff_pos_cells)
                | set(same_pos_diff_freq_cells)
                | set(same_pos_same_freq_cells)
                | set(not_in_pci_dict_cells)
            )

        groups = {
            "mask_cells_all": mask_cells_all,
            "mask_cells_diff_pos": sorted(set(diff_pos_cells)),
            "mask_cells_same_pos_diff_freq": sorted(set(same_pos_diff_freq_cells)),
            "mask_cells_same_pos_same_freq": sorted(set(same_pos_same_freq_cells)),
            "mask_cells_not_in_pci_dict": sorted(set(not_in_pci_dict_cells)),
        }

        mask_all_key = "mask_cells_all"

        default_metric_keys = [
            "mask_cells_all",
            "mask_cells_diff_pos",
            "mask_cells_same_pos_diff_freq",
            "mask_cells_same_pos_same_freq",
        ]

    elif fmt == "param":
        groups = {}
        concrete_sets = []

        for param in PARAM_TYPES:
            if param == "all_modified":
                continue

            cells = extract_cell_list(data.get(param, []))
            cells = sorted(set(cells))
            groups[param] = cells
            concrete_sets.append(set(cells))

        all_modified_from_file = extract_cell_list(data.get("all_modified", []))

        if len(all_modified_from_file) > 0:
            all_modified = sorted(set(all_modified_from_file))
        else:
            all_modified = sorted(set().union(*concrete_sets)) if concrete_sets else []

        groups = {
            "all_modified": all_modified,
            **groups,
        }

        mask_all_key = "all_modified"
        default_metric_keys = PARAM_TYPES.copy()

    else:
        raise ValueError(f"Unsupported detected group format: {fmt}")

    if logger is not None:
        logger.info("=" * 120)
        logger.info(f"Loaded cell group file: {path}")
        logger.info(f"Detected group format: {fmt}")
        logger.info(f"mask_all_key: {mask_all_key}")
        logger.info("-" * 120)

        for k, v in groups.items():
            logger.info(f"{k:<35}: {len(v)} cells")
            if len(v) > 0:
                logger.info(f"  First 20: {v[:20]}")

        if "summary" in data:
            logger.info("-" * 120)
            logger.info("Summary from group file:")
            try:
                for k, v in data["summary"].items():
                    logger.info(f"{k}: {v}")
            except Exception:
                logger.info(data["summary"])

        logger.info("=" * 120)

    return {
        "format": fmt,
        "mask_all_key": mask_all_key,
        "groups": groups,
        "default_metric_keys": default_metric_keys,
        "raw": data,
    }


def build_metric_cell_groups_from_group_info(args, group_info, logger):
    fmt = group_info["format"]
    groups = group_info["groups"]
    mask_all_key = group_info["mask_all_key"]

    if mask_all_key not in groups:
        raise KeyError(f"mask_all_key={mask_all_key} not found in groups.")

    mask_cell_ids = groups[mask_all_key]

    metric_cell_groups = {}

    if fmt == "position":
        if getattr(args, "include_group_all", True):
            metric_cell_groups["mask_cells_all"] = groups["mask_cells_all"]

        metric_cell_groups["mask_cells_diff_pos"] = groups["mask_cells_diff_pos"]
        metric_cell_groups["mask_cells_same_pos_diff_freq"] = groups["mask_cells_same_pos_diff_freq"]
        metric_cell_groups["mask_cells_same_pos_same_freq"] = groups["mask_cells_same_pos_same_freq"]

        if getattr(args, "include_group_not_in_pci", False):
            metric_cell_groups["mask_cells_not_in_pci_dict"] = groups["mask_cells_not_in_pci_dict"]

    elif fmt == "param":
        param_group_types = getattr(args, "param_group_types", PARAM_TYPES)

        if param_group_types is None or len(param_group_types) == 0:
            param_group_types = PARAM_TYPES

        for key in param_group_types:
            if key == "all_modified" and not getattr(args, "include_group_all", True):
                continue

            if key not in groups:
                logger.warning(f"Param group key '{key}' not found. Skip.")
                continue

            metric_cell_groups[key] = groups[key]

    else:
        raise ValueError(f"Unsupported group format: {fmt}")

    logger.info("=" * 120)
    logger.info("Cell-groups evaluation with one unified mask")
    logger.info(f"group_format: {fmt}")
    logger.info(f"mask_all_key: {mask_all_key}")
    logger.info(f"Number of cells to mask: {len(mask_cell_ids)}")

    if len(mask_cell_ids) > 0:
        logger.info(f"First 20 masked cells: {mask_cell_ids[:20]}")

    logger.info("-" * 120)
    logger.info("Metric groups:")
    for group_name, cell_list in metric_cell_groups.items():
        logger.info(f"{group_name:<35}: {len(cell_list)} cells")
        if len(cell_list) > 0:
            logger.info(f"  First 20: {cell_list[:20]}")
    logger.info("=" * 120)

    return mask_cell_ids, metric_cell_groups


def get_by_cell_id(table, cell_id):
    cid = int(cell_id)

    if table is None:
        return None

    if isinstance(table, dict):
        if cid in table:
            return table[cid]
        if str(cid) in table:
            return table[str(cid)]
        return None

    try:
        return table[cid]
    except Exception:
        return None


def get_direction_by_cell_id(direction_table, cell_id):
    if direction_table is None:
        return None

    cid = int(cell_id)

    if isinstance(direction_table, dict):
        if str(cid) in direction_table:
            return direction_table[str(cid)]
        if cid in direction_table:
            return direction_table[cid]

    return None


def select_date_table(root, date_idx):
    if root is None:
        return None

    if date_idx is None:
        return root

    try:
        d = int(date_idx)
    except Exception:
        return root

    if isinstance(root, dict):
        if d in root and isinstance(root[d], dict) and "antenna_angle" not in root[d]:
            return root[d]
        if str(d) in root and isinstance(root[str(d)], dict) and "antenna_angle" not in root[str(d)]:
            return root[str(d)]

    return root


class MRRSRPPublicDataset(Dataset):
    def __init__(
        self,
        mr_file: str,
        pci_info_file: str,
        direction_file: str,
        max_cells: int = 20,
        num_beams: int = 8,
        invalid_cell_id_values: Tuple[int, ...] = (-1, 0),
        invalid_cell_rsrp_values: Tuple[float, ...] = (-1.0, 0.0),
        invalid_beam_values: Tuple[float, ...] = (-1.0,),
        treat_zero_beam_as_invalid: bool = False,
        min_valid_rsrp: Optional[float] = -140,
        pos_scale: float = 1.0,
        use_location_relative_to_cell: bool = False,
    ):
        super().__init__()

        self.mr_file = mr_file
        self.pci_info_file = pci_info_file
        self.direction_file = direction_file

        self.max_cells = int(max_cells)
        self.num_beams = int(num_beams)

        self.invalid_cell_id_values = set([int(x) for x in invalid_cell_id_values])
        self.invalid_cell_rsrp_values = set([float(x) for x in invalid_cell_rsrp_values])
        self.invalid_beam_values = set([float(x) for x in invalid_beam_values])

        self.treat_zero_beam_as_invalid = treat_zero_beam_as_invalid
        self.min_valid_rsrp = min_valid_rsrp

        self.pos_scale = float(pos_scale)
        self.use_location_relative_to_cell = bool(use_location_relative_to_cell)

        with open(mr_file, "rb") as f:
            data = pickle.load(f)

        self.cell_data = data["cell_data"]
        self.locations = data.get("locations", None)

        self.pci_info_root = load_any(pci_info_file)
        self.direction_root = load_any(direction_file)

        self.sample_indices = []
        for i in range(len(self.cell_data)):
            try:
                serving_cell_id = int(self.cell_data[i][0][0])
            except Exception:
                serving_cell_id = 0
            self.sample_indices.append((serving_cell_id, i))

    def __len__(self):
        return len(self.sample_indices)

    def _date_idx_of_sample(self, sample_idx):
        if self.locations is None:
            return None

        try:
            loc = self.locations[sample_idx]
            if len(loc) >= 3:
                return int(loc[2])
        except Exception:
            return None

        return None

    def _is_invalid_cell(self, cell_id, cell_rsrp):
        try:
            cid = int(cell_id)
        except Exception:
            return True

        if cid in self.invalid_cell_id_values:
            return True

        # An absent cell-wide RSRP does not invalidate its measured SSB beams.
        return False

    def _is_valid_beam_rsrp(self, value):
        if value is None:
            return False

        try:
            v = float(value)
        except Exception:
            return False

        if not np.isfinite(v):
            return False

        if len(self.invalid_beam_values) > 0 and v in self.invalid_beam_values:
            return False

        if self.treat_zero_beam_as_invalid and v == 0.0:
            return False

        if self.min_valid_rsrp is not None and v <= self.min_valid_rsrp:
            return False

        return True

    def _extract_public_features(
        self,
        cell_id: int,
        serving_cell_pos,
        pci_info,
        direction_data,
        sample_idx: int,
    ):
        cell_pos = np.zeros((2,), dtype=np.float32)
        cell_power = np.zeros((2,), dtype=np.float32)
        beam_num = np.zeros((1,), dtype=np.int64)
        beam_scenario = np.zeros((1,), dtype=np.int64)
        direction = np.zeros((self.num_beams, 3), dtype=np.float32)

        row = get_by_cell_id(pci_info, cell_id)

        if row is not None:
            row = np.asarray(row)

            if len(row) >= 2:
                cell_xy = np.asarray(row[0:2], dtype=np.float32)

                if self.use_location_relative_to_cell and self.locations is not None:
                    loc = np.asarray(self.locations[sample_idx][:2], dtype=np.float32)
                    cell_pos[:] = (loc - cell_xy) * self.pos_scale
                else:
                    if serving_cell_pos is not None:
                        cell_pos[:] = (cell_xy - serving_cell_pos) * self.pos_scale
                    else:
                        cell_pos[:] = cell_xy * self.pos_scale

            if len(row) > 6:
                cell_power[0] = safe_float(row[6], default=0.0)

            if len(row) > 7:
                freq_raw = safe_float(row[7], default=0.0)
                if freq_raw > 0:
                    cell_power[1] = -20.0 * np.log10(freq_raw)
                else:
                    cell_power[1] = 0.0

            if len(row) > 9:
                bn = int(safe_float(row[9], default=0.0))
                beam_num[0] = bn

            if len(row) > 8:
                sc = int(safe_float(row[8], default=0.0))
                beam_scenario[0] = sc

        cell_dir = get_direction_by_cell_id(direction_data, cell_id)

        if cell_dir is not None:
            try:
                if "antenna_angle" in cell_dir:
                    direction[0] = np.asarray(cell_dir["antenna_angle"], dtype=np.float32)

                if "beam_angle" in cell_dir:
                    beam_angle = cell_dir["beam_angle"]

                    for beam_idx in range(1, self.num_beams):
                        base = 0 if "0" in beam_angle or 0 in beam_angle else 1
                        key = beam_idx - 1 + base
                        vector = beam_angle.get(str(key), beam_angle.get(key))
                        if vector is not None:
                            direction[beam_idx] = np.asarray(vector, dtype=np.float32)
            except Exception:
                pass

        return cell_pos, cell_power, beam_num, beam_scenario, direction

    def __getitem__(self, idx):
        serving_cell_id, sample_idx = self.sample_indices[idx]
        cell_data_sample = self.cell_data[sample_idx]

        date_idx = self._date_idx_of_sample(sample_idx)
        pci_info = select_date_table(self.pci_info_root, date_idx)
        direction_data = select_date_table(self.direction_root, date_idx)

        serving_row = get_by_cell_id(pci_info, serving_cell_id)
        serving_cell_pos = None

        if serving_row is not None:
            serving_row = np.asarray(serving_row)
            if len(serving_row) >= 2:
                serving_cell_pos = np.asarray(serving_row[0:2], dtype=np.float32)

        rsrp = np.zeros((self.max_cells, self.num_beams, 2), dtype=np.float32)
        valid_indicator = np.zeros((self.max_cells, self.num_beams), dtype=bool)
        cell_ids = np.zeros((self.max_cells,), dtype=np.int64)

        direction = np.zeros((self.max_cells, self.num_beams, 3), dtype=np.float32)
        cell_pos = np.zeros((self.max_cells, 2), dtype=np.float32)
        cell_power = np.zeros((self.max_cells, 2), dtype=np.float32)
        beam_num = np.zeros((self.max_cells, 1), dtype=np.int64)
        beam_scenario = np.zeros((self.max_cells, 1), dtype=np.int64)

        for cell_idx in range(self.max_cells):
            if cell_idx >= len(cell_data_sample):
                break

            cell_id_raw = cell_data_sample[cell_idx][0]
            cell_rsrp_raw = cell_data_sample[cell_idx][1]

            if self._is_invalid_cell(cell_id_raw, cell_rsrp_raw):
                continue

            cell_id = int(cell_id_raw)
            cell_rsrp = safe_float(cell_rsrp_raw, default=-1.0)

            cell_ids[cell_idx] = cell_id

            (
                cell_pos_i,
                cell_power_i,
                beam_num_i,
                beam_scenario_i,
                direction_i,
            ) = self._extract_public_features(
                cell_id=cell_id,
                serving_cell_pos=serving_cell_pos,
                pci_info=pci_info,
                direction_data=direction_data,
                sample_idx=sample_idx,
            )

            cell_pos[cell_idx] = cell_pos_i
            cell_power[cell_idx] = cell_power_i
            beam_num[cell_idx] = beam_num_i
            beam_scenario[cell_idx] = beam_scenario_i
            direction[cell_idx] = direction_i

            # cell-level RSRP, beam_idx=0
            if cell_rsrp not in self.invalid_cell_rsrp_values and self._is_valid_beam_rsrp(cell_rsrp):
                rsrp[cell_idx, 0, 0] = cell_rsrp
                rsrp[cell_idx, 0, 1] = 0.0
                valid_indicator[cell_idx, 0] = True

            for beam_idx in range(1, self.num_beams):
                raw_idx = beam_idx + 1

                if raw_idx >= len(cell_data_sample[cell_idx]):
                    continue

                beam_rsrp = cell_data_sample[cell_idx][raw_idx]

                if not self._is_valid_beam_rsrp(beam_rsrp):
                    continue

                beam_rsrp_f = float(beam_rsrp)

                rsrp[cell_idx, beam_idx, 0] = beam_rsrp_f
                rsrp[cell_idx, beam_idx, 1] = beam_rsrp_f - cell_rsrp if valid_indicator[cell_idx, 0] else 0.0
                valid_indicator[cell_idx, beam_idx] = True

        return (
            torch.FloatTensor(rsrp),
            torch.BoolTensor(valid_indicator),
            torch.LongTensor(cell_ids),
            torch.FloatTensor(direction),
            torch.FloatTensor(cell_pos),
            torch.FloatTensor(cell_power),
            torch.LongTensor(beam_num),
            torch.LongTensor(beam_scenario),
        )


def create_dataset(args, split_name: str, logger):
    dataset = MRRSRPPublicDataset(
        mr_file=args.mr_file,
        pci_info_file=args.pci_info_file,
        direction_file=args.direction_file,
        max_cells=args.max_cells,
        num_beams=args.num_beams,
        invalid_cell_id_values=tuple(args.invalid_cell_id_values),
        invalid_cell_rsrp_values=tuple(args.invalid_cell_rsrp_values),
        invalid_beam_values=tuple(args.invalid_beam_values),
        treat_zero_beam_as_invalid=args.treat_zero_beam_as_invalid,
        min_valid_rsrp=args.min_valid_rsrp,
        pos_scale=args.pos_scale,
        use_location_relative_to_cell=args.use_location_relative_to_cell,
    )

    if args.split_path is not None and len(str(args.split_path)) > 0 and split_name != "all":
        logger.info(f"Loading split from: {args.split_path}")

        with open(args.split_path, "rb") as f:
            split_info = pickle.load(f)

        if split_name == "train":
            if "train_indices" in split_info:
                indices = split_info["train_indices"]
            elif "mr2_train_indices" in split_info:
                indices = split_info["mr2_train_indices"]
            else:
                raise KeyError("Cannot find train indices in split file.")

        elif split_name == "test":
            if "test_indices" in split_info:
                indices = split_info["test_indices"]
            elif "mr2_test_indices" in split_info:
                indices = split_info["mr2_test_indices"]
            else:
                raise KeyError("Cannot find test indices in split file.")
        else:
            raise ValueError(f"Unsupported split_name: {split_name}")

        train_ids = split_info.get("train_indices", split_info.get("mr2_train_indices", []))
        test_ids = split_info.get("test_indices", split_info.get("mr2_test_indices", []))
        if set(train_ids).intersection(test_ids):
            raise ValueError("Overlapping GZS train/test indices")
        if not len(indices) or min(indices) < 0 or max(indices) >= len(dataset) or len(set(indices)) != len(indices):
            raise ValueError(f"Invalid {split_name} indices")
        dataset = Subset(dataset, indices)

    logger.info("=" * 100)
    logger.info(f"Dataset created: split={split_name}")
    logger.info(f"mr_file: {args.mr_file}")
    logger.info(f"pci_info_file: {args.pci_info_file}")
    logger.info(f"direction_file: {args.direction_file}")
    logger.info(f"num samples: {len(dataset)}")
    logger.info(f"max_cells: {args.max_cells}")
    logger.info(f"num_beams: {args.num_beams}")
    logger.info(f"beam_start_index: {args.beam_start_index}")
    logger.info(f"min_valid_rsrp: {args.min_valid_rsrp}")
    logger.info("=" * 100)

    return dataset


def create_loader(dataset, args, shuffle=False):
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
    )


class GlobalR2Meter:
    def __init__(self, eps=1e-8):
        self.n = 0.0
        self.sum_y = 0.0
        self.sum_y2 = 0.0
        self.ss_res = 0.0
        self.eps = eps

    def update(self, pred, target, mask):
        pred = pred.detach().float()
        target = target.detach().float()
        mask = mask.bool()

        if mask.sum().item() == 0:
            return

        y = target[mask]
        y_hat = pred[mask]

        self.n += float(y.numel())
        self.sum_y += y.sum().item()
        self.sum_y2 += (y ** 2).sum().item()
        self.ss_res += ((y - y_hat) ** 2).sum().item()

    def compute(self):
        if self.n <= 1:
            return float("nan")

        ss_tot = self.sum_y2 - (self.sum_y ** 2) / self.n

        if ss_tot <= self.eps:
            return float("nan")

        return 1.0 - self.ss_res / ss_tot


def compute_sample_mae_rmse_nmse(pred, target, eval_mask, eps=1e-8):
    pred = pred.float()
    target = target.float()
    eval_mask = eval_mask.bool()

    abs_err = torch.abs(pred - target)
    sq_err = (pred - target) ** 2
    mask_float = eval_mask.float()

    count = mask_float.sum(dim=(1, 2))
    abs_sum = (abs_err * mask_float).sum(dim=(1, 2))
    sq_sum = (sq_err * mask_float).sum(dim=(1, 2))
    target_power_sum = ((target ** 2) * mask_float).sum(dim=(1, 2))

    valid = count > 0
    valid_nmse = valid & (target_power_sum > eps)

    mae = torch.empty_like(count, dtype=torch.float32)
    rmse = torch.empty_like(count, dtype=torch.float32)
    nmse = torch.empty_like(count, dtype=torch.float32)

    mae[:] = float("nan")
    rmse[:] = float("nan")
    nmse[:] = float("nan")

    mae[valid] = abs_sum[valid] / count[valid].clamp_min(eps)
    rmse[valid] = torch.sqrt(sq_sum[valid] / count[valid].clamp_min(eps))
    nmse[valid_nmse] = sq_sum[valid_nmse] / target_power_sum[valid_nmse].clamp_min(eps)

    return mae[valid], rmse[valid], nmse[valid_nmse]


def make_serving_neighbor_masks(eval_mask, serving_cell_index=0):
    B, C, N = eval_mask.shape

    serving_mask = torch.zeros_like(eval_mask, dtype=torch.bool)
    neighbor_mask = torch.zeros_like(eval_mask, dtype=torch.bool)

    if 0 <= serving_cell_index < C:
        serving_mask[:, serving_cell_index, :] = eval_mask[:, serving_cell_index, :]

        if serving_cell_index > 0:
            neighbor_mask[:, :serving_cell_index, :] = eval_mask[:, :serving_cell_index, :]

        if serving_cell_index + 1 < C:
            neighbor_mask[:, serving_cell_index + 1:, :] = eval_mask[:, serving_cell_index + 1:, :]
    else:
        neighbor_mask = eval_mask.clone()

    return serving_mask, neighbor_mask


def init_metric_stat(with_r2=True):
    stat = {
        "mae": [],
        "rmse": [],
        "nmse": [],
        "mae_serving": [],
        "rmse_serving": [],
        "nmse_serving": [],
        "mae_neighbor": [],
        "rmse_neighbor": [],
        "nmse_neighbor": [],
    }

    if with_r2:
        stat["r2_meter"] = GlobalR2Meter()

    return stat


def update_metric_stat(stat, pred, target, eval_mask, serving_cell_index, eps=1e-8):
    mae_s, rmse_s, nmse_s = compute_sample_mae_rmse_nmse(
        pred,
        target,
        eval_mask,
        eps,
    )

    extend_list(stat["mae"], mae_s)
    extend_list(stat["rmse"], rmse_s)
    extend_list(stat["nmse"], nmse_s)

    serving_mask, neighbor_mask = make_serving_neighbor_masks(
        eval_mask,
        serving_cell_index,
    )

    mae_serv, rmse_serv, nmse_serv = compute_sample_mae_rmse_nmse(
        pred,
        target,
        serving_mask,
        eps,
    )

    extend_list(stat["mae_serving"], mae_serv)
    extend_list(stat["rmse_serving"], rmse_serv)
    extend_list(stat["nmse_serving"], nmse_serv)

    mae_nei, rmse_nei, nmse_nei = compute_sample_mae_rmse_nmse(
        pred,
        target,
        neighbor_mask,
        eps,
    )

    extend_list(stat["mae_neighbor"], mae_nei)
    extend_list(stat["rmse_neighbor"], rmse_nei)
    extend_list(stat["nmse_neighbor"], nmse_nei)

    if "r2_meter" in stat:
        stat["r2_meter"].update(
            pred,
            target,
            eval_mask,
        )

    return mae_s, mae_serv, mae_nei


def pack_metric_stat(stat):
    rsrp_mae, rsrp_mae_p10, rsrp_mae_p90 = mean_p10_p90(stat["mae"])
    rsrp_mae_serving, rsrp_mae_serving_p10, rsrp_mae_serving_p90 = mean_p10_p90(stat["mae_serving"])
    rsrp_mae_neighbor, rsrp_mae_neighbor_p10, rsrp_mae_neighbor_p90 = mean_p10_p90(stat["mae_neighbor"])

    rsrp_rmse, rsrp_rmse_p10, rsrp_rmse_p90 = mean_p10_p90(stat["rmse"])
    rsrp_rmse_serving, rsrp_rmse_serving_p10, rsrp_rmse_serving_p90 = mean_p10_p90(stat["rmse_serving"])
    rsrp_rmse_neighbor, rsrp_rmse_neighbor_p10, rsrp_rmse_neighbor_p90 = mean_p10_p90(stat["rmse_neighbor"])

    rsrp_nmse, rsrp_nmse_p10, rsrp_nmse_p90 = mean_p10_p90(stat["nmse"])
    rsrp_nmse_serving, rsrp_nmse_serving_p10, rsrp_nmse_serving_p90 = mean_p10_p90(stat["nmse_serving"])
    rsrp_nmse_neighbor, rsrp_nmse_neighbor_p10, rsrp_nmse_neighbor_p90 = mean_p10_p90(stat["nmse_neighbor"])

    result = {
        "rsrp_mae": rsrp_mae,
        "rsrp_mae_p10": rsrp_mae_p10,
        "rsrp_mae_p90": rsrp_mae_p90,
        "rsrp_mae_serving": rsrp_mae_serving,
        "rsrp_mae_serving_p10": rsrp_mae_serving_p10,
        "rsrp_mae_serving_p90": rsrp_mae_serving_p90,
        "rsrp_mae_neighbor": rsrp_mae_neighbor,
        "rsrp_mae_neighbor_p10": rsrp_mae_neighbor_p10,
        "rsrp_mae_neighbor_p90": rsrp_mae_neighbor_p90,

        "rsrp_rmse": rsrp_rmse,
        "rsrp_rmse_p10": rsrp_rmse_p10,
        "rsrp_rmse_p90": rsrp_rmse_p90,
        "rsrp_rmse_serving": rsrp_rmse_serving,
        "rsrp_rmse_serving_p10": rsrp_rmse_serving_p10,
        "rsrp_rmse_serving_p90": rsrp_rmse_serving_p90,
        "rsrp_rmse_neighbor": rsrp_rmse_neighbor,
        "rsrp_rmse_neighbor_p10": rsrp_rmse_neighbor_p10,
        "rsrp_rmse_neighbor_p90": rsrp_rmse_neighbor_p90,

        "rsrp_nmse": rsrp_nmse,
        "rsrp_nmse_p10": rsrp_nmse_p10,
        "rsrp_nmse_p90": rsrp_nmse_p90,
        "rsrp_nmse_serving": rsrp_nmse_serving,
        "rsrp_nmse_serving_p10": rsrp_nmse_serving_p10,
        "rsrp_nmse_serving_p90": rsrp_nmse_serving_p90,
        "rsrp_nmse_neighbor": rsrp_nmse_neighbor,
        "rsrp_nmse_neighbor_p10": rsrp_nmse_neighbor_p10,
        "rsrp_nmse_neighbor_p90": rsrp_nmse_neighbor_p90,

        "valid_sample_count_all": len(stat["mae"]),
        "valid_sample_count_serving": len(stat["mae_serving"]),
        "valid_sample_count_neighbor": len(stat["mae_neighbor"]),
    }

    if "r2_meter" in stat:
        result["r2_masked_global"] = stat["r2_meter"].compute()
        result["r2_masked_point_count"] = int(stat["r2_meter"].n)

    result["compact_summary"] = build_compact_summary(result)

    return result


class MaskGenerator:
    def __init__(
        self,
        max_cells=20,
        num_beams=8,
        beam_start_index=0,
        keep_at_least_one_observed=True,
    ):
        self.max_cells = max_cells
        self.num_beams = num_beams
        self.beam_start_index = int(beam_start_index)
        self.keep_at_least_one_observed = keep_at_least_one_observed

    def beam_domain_mask_torch(self, valid_indicator):
        B, C, N = valid_indicator.shape
        device = valid_indicator.device

        domain = torch.zeros((1, 1, N), dtype=torch.bool, device=device)
        domain[:, :, self.beam_start_index:] = True

        return valid_indicator.bool() & domain.expand(B, C, N)

    def beam_domain_mask_numpy(self, valid_indicator):
        domain = np.zeros_like(valid_indicator, dtype=bool)
        domain[:, self.beam_start_index:] = True
        return valid_indicator.astype(bool) & domain

    def generate_beam_random_mask(self, valid_indicator, mask_ratio):
        valid_beam_indicator = self.beam_domain_mask_torch(valid_indicator)

        B, C, N = valid_beam_indicator.shape
        device = valid_beam_indicator.device

        eval_mask = torch.zeros((B, C, N), dtype=torch.bool, device=device)

        for b in range(B):
            valid_flat = valid_beam_indicator[b].reshape(-1)
            valid_indices = torch.nonzero(valid_flat, as_tuple=True)[0]
            num_valid = valid_indices.numel()

            if num_valid == 0:
                continue

            num_to_mask = max(1, int(num_valid * mask_ratio)) if mask_ratio > 0 else 0

            if self.keep_at_least_one_observed:
                num_to_mask = min(num_to_mask, max(num_valid - 1, 0))
            else:
                num_to_mask = min(num_to_mask, num_valid)

            if num_to_mask <= 0:
                continue

            perm = torch.randperm(num_valid, device=device)
            chosen = valid_indices[perm[:num_to_mask]]
            eval_mask[b].reshape(-1)[chosen] = True

        cell_mask = eval_mask.any(dim=2)
        return eval_mask, cell_mask, valid_beam_indicator

    def generate_cell_random_mask(self, valid_indicator, mask_ratio):
        valid_beam_indicator = self.beam_domain_mask_torch(valid_indicator)

        B, C, N = valid_beam_indicator.shape
        device = valid_beam_indicator.device

        valid_cells = valid_beam_indicator.any(dim=2)
        cell_mask = torch.zeros((B, C), dtype=torch.bool, device=device)

        for b in range(B):
            valid_cell_indices = torch.nonzero(valid_cells[b], as_tuple=True)[0]
            num_valid_cells = valid_cell_indices.numel()

            if num_valid_cells == 0:
                continue

            num_to_mask = max(1, int(num_valid_cells * mask_ratio)) if mask_ratio > 0 else 0

            if self.keep_at_least_one_observed:
                num_to_mask = min(num_to_mask, max(num_valid_cells - 1, 0))
            else:
                num_to_mask = min(num_to_mask, num_valid_cells)

            if num_to_mask <= 0:
                continue

            perm = torch.randperm(num_valid_cells, device=device)
            chosen_cells = valid_cell_indices[perm[:num_to_mask]]
            cell_mask[b, chosen_cells] = True

        eval_mask = valid_beam_indicator & cell_mask.unsqueeze(-1).expand(-1, -1, N)
        return eval_mask, cell_mask, valid_beam_indicator

    def generate_cell_id_mask(self, valid_indicator, cell_ids, specified_cell_ids):
        if cell_ids is None:
            raise ValueError("mask_mode='cell_id' requires cell_ids.")

        valid_beam_indicator = self.beam_domain_mask_torch(valid_indicator)

        device = valid_indicator.device
        valid_cells = valid_beam_indicator.any(dim=2)

        if specified_cell_ids is None or len(specified_cell_ids) == 0:
            cell_mask = torch.zeros_like(cell_ids, dtype=torch.bool, device=device)
        else:
            specified_tensor = torch.tensor(
                [int(x) for x in specified_cell_ids],
                dtype=cell_ids.dtype,
                device=device,
            )
            cell_mask = torch.isin(cell_ids, specified_tensor)

        cell_mask = cell_mask & valid_cells

        if self.keep_at_least_one_observed:
            for b in range(valid_indicator.shape[0]):
                remain = valid_beam_indicator[b] & (~cell_mask[b].unsqueeze(-1))
                if valid_beam_indicator[b].any() and (not remain.any()):
                    valid_cell_indices = torch.nonzero(valid_cells[b], as_tuple=True)[0]
                    if valid_cell_indices.numel() > 0:
                        cell_mask[b, valid_cell_indices[0]] = False

        eval_mask = valid_beam_indicator & cell_mask.unsqueeze(-1)
        return eval_mask, cell_mask, valid_beam_indicator

    def generate(
        self,
        valid_indicator,
        mask_mode,
        mask_ratio=0.4,
        cell_ids=None,
        specified_cell_ids=None,
    ):
        if mask_mode == "beam_random":
            return self.generate_beam_random_mask(valid_indicator, mask_ratio)

        if mask_mode == "cell_random":
            return self.generate_cell_random_mask(valid_indicator, mask_ratio)

        if mask_mode == "cell_id":
            return self.generate_cell_id_mask(valid_indicator, cell_ids, specified_cell_ids)

        raise ValueError(f"Unsupported mask_mode={mask_mode}")


class XGBContextPublicFeatureBuilder:
    def __init__(
        self,
        max_cells=20,
        num_beams=8,
        beam_start_index=0,
        sentinel=-160.0,
        include_cell_id_feature=False,
        use_public_features=True,
    ):
        self.max_cells = max_cells
        self.num_beams = num_beams
        self.beam_start_index = int(beam_start_index)
        self.sentinel = float(sentinel)
        self.include_cell_id_feature = include_cell_id_feature
        self.use_public_features = use_public_features

    def beam_domain_mask_numpy(self, valid_indicator):
        domain = np.zeros_like(valid_indicator, dtype=bool)
        domain[:, self.beam_start_index:] = True
        return valid_indicator.astype(bool) & domain

    def build_one(
        self,
        rsrp_sample,
        valid_indicator_sample,
        cell_ids_sample,
        direction_sample,
        cell_pos_sample,
        cell_power_sample,
        beam_num_sample,
        beam_scenario_sample,
        eval_mask_sample,
        target_cell_idx,
        target_beam_idx,
    ):
        C, N = valid_indicator_sample.shape
        c = int(target_cell_idx)
        n = int(target_beam_idx)

        target = rsrp_sample[:, :, 0].astype(np.float32)

        valid_domain = self.beam_domain_mask_numpy(valid_indicator_sample)
        eval_mask_sample = eval_mask_sample.astype(bool)

        observed_mask = valid_domain & (~eval_mask_sample)

        obs_rsrp = np.full((C, N), self.sentinel, dtype=np.float32)
        obs_rsrp[observed_mask] = target[observed_mask]

        observed_float = observed_mask.astype(np.float32)
        valid_float = valid_domain.astype(np.float32)

        cell_count = observed_float.sum(axis=1)
        cell_sum = (obs_rsrp * observed_float).sum(axis=1)

        cell_mean = np.full((C,), self.sentinel, dtype=np.float32)
        valid_cell_stat = cell_count > 0
        cell_mean[valid_cell_stat] = cell_sum[valid_cell_stat] / np.maximum(
            cell_count[valid_cell_stat],
            1.0,
        )

        cell_min = np.full((C,), self.sentinel, dtype=np.float32)
        cell_max = np.full((C,), self.sentinel, dtype=np.float32)

        for i in range(C):
            vals = obs_rsrp[i][observed_mask[i]]
            if vals.size > 0:
                cell_min[i] = vals.min()
                cell_max[i] = vals.max()

        sample_vals = obs_rsrp[observed_mask]

        if sample_vals.size > 0:
            sample_mean = float(sample_vals.mean())
            sample_std = float(sample_vals.std())
            sample_min = float(sample_vals.min())
            sample_max = float(sample_vals.max())
        else:
            sample_mean = self.sentinel
            sample_std = 0.0
            sample_min = self.sentinel
            sample_max = self.sentinel

        sample_count = float(sample_vals.size)

        valid_cells = valid_domain.any(axis=1).astype(np.float32)
        masked_cells = eval_mask_sample.any(axis=1).astype(np.float32)

        target_cell_id = int(cell_ids_sample[c]) if c < len(cell_ids_sample) else 0

        feat = []

        feat.extend([
            float(c),
            float(n),
            float(c == 0),
            float(target_cell_id if self.include_cell_id_feature else 0),
            float(valid_indicator_sample[c, n]),
            float(valid_domain[c, n]),
        ])

        if self.include_cell_id_feature:
            feat.extend(cell_ids_sample.astype(np.float32).reshape(-1).tolist())
        else:
            feat.extend(np.zeros((C,), dtype=np.float32).tolist())

        feat.extend(obs_rsrp.reshape(-1).astype(np.float32).tolist())
        feat.extend(observed_float.reshape(-1).astype(np.float32).tolist())
        feat.extend(valid_float.reshape(-1).astype(np.float32).tolist())

        feat.extend(cell_mean.astype(np.float32).tolist())
        feat.extend(cell_count.astype(np.float32).tolist())
        feat.extend(cell_min.astype(np.float32).tolist())
        feat.extend(cell_max.astype(np.float32).tolist())

        feat.extend(valid_cells.astype(np.float32).tolist())
        feat.extend(masked_cells.astype(np.float32).tolist())

        feat.extend([
            float(sample_mean),
            float(sample_std),
            float(sample_min),
            float(sample_max),
            float(sample_count),
        ])

        if self.use_public_features:
            direction_sample = direction_sample.astype(np.float32)
            cell_pos_sample = cell_pos_sample.astype(np.float32)
            cell_power_sample = cell_power_sample.astype(np.float32)
            beam_num_sample = beam_num_sample.astype(np.float32).reshape(C)
            beam_scenario_sample = beam_scenario_sample.astype(np.float32).reshape(C)

            feat.extend(direction_sample[c, n].reshape(-1).tolist())
            feat.extend(cell_pos_sample[c].reshape(-1).tolist())
            feat.extend(cell_power_sample[c].reshape(-1).tolist())
            feat.append(float(beam_num_sample[c]))
            feat.append(float(beam_scenario_sample[c]))

            feat.extend(direction_sample.reshape(-1).tolist())
            feat.extend(cell_pos_sample.reshape(-1).tolist())
            feat.extend(cell_power_sample.reshape(-1).tolist())
            feat.extend(beam_num_sample.reshape(-1).tolist())
            feat.extend(beam_scenario_sample.reshape(-1).tolist())

        return np.asarray(feat, dtype=np.float32)


class XGBContextPublicImputer:
    def __init__(
        self,
        max_cells=20,
        num_beams=8,
        beam_start_index=0,
        sentinel=-160.0,
        include_cell_id_feature=False,
        use_public_features=True,
        xgb_params=None,
    ):
        self.max_cells = max_cells
        self.num_beams = num_beams
        self.beam_start_index = int(beam_start_index)
        self.sentinel = float(sentinel)
        self.include_cell_id_feature = include_cell_id_feature
        self.use_public_features = use_public_features

        self.feature_builder = XGBContextPublicFeatureBuilder(
            max_cells=max_cells,
            num_beams=num_beams,
            beam_start_index=beam_start_index,
            sentinel=sentinel,
            include_cell_id_feature=include_cell_id_feature,
            use_public_features=use_public_features,
        )

        self.xgb_params = xgb_params or {}
        self.models = {i: None for i in range(num_beams)}
        self.beam_means = {i: float(sentinel) for i in range(num_beams)}
        self.feature_dim = None

    def fit(self, X_by_beam, y_by_beam, logger=None):
        if not any(len(y) for y in y_by_beam.values()):
            raise ValueError("No eligible masked training targets")
        for beam_idx in range(self.num_beams):
            X = X_by_beam.get(beam_idx, None)
            y = y_by_beam.get(beam_idx, None)

            if X is None or y is None or len(y) == 0:
                if logger:
                    logger.warning(f"Beam {beam_idx}: no training samples.")
                self.models[beam_idx] = None
                self.beam_means[beam_idx] = float(self.sentinel)
                continue

            X = np.asarray(X, dtype=np.float32)
            y = np.asarray(y, dtype=np.float32)

            self.feature_dim = X.shape[1]
            self.beam_means[beam_idx] = float(np.mean(y))

            if logger:
                logger.info(
                    f"Training XGBoost beam={beam_idx}, "
                    f"X={X.shape}, y_mean={self.beam_means[beam_idx]:.4f}, "
                    f"y_std={float(np.std(y)):.4f}"
                )

            model = XGBRegressor(**self.xgb_params)
            model.fit(X, y)
            self.models[beam_idx] = model

    def predict_batch_numpy(
        self,
        rsrp,
        valid_indicator,
        cell_ids,
        direction,
        cell_pos,
        cell_power,
        beam_num,
        beam_scenario,
        eval_mask,
    ):
        target = rsrp[:, :, :, 0].astype(np.float32)
        pred = target.copy()

        B, C, N = target.shape

        X_by_beam = {i: [] for i in range(N)}
        pos_by_beam = {i: [] for i in range(N)}

        for b in range(B):
            positions = np.argwhere(eval_mask[b])

            for c, n in positions:
                x = self.feature_builder.build_one(
                    rsrp_sample=rsrp[b],
                    valid_indicator_sample=valid_indicator[b],
                    cell_ids_sample=cell_ids[b],
                    direction_sample=direction[b],
                    cell_pos_sample=cell_pos[b],
                    cell_power_sample=cell_power[b],
                    beam_num_sample=beam_num[b],
                    beam_scenario_sample=beam_scenario[b],
                    eval_mask_sample=eval_mask[b],
                    target_cell_idx=int(c),
                    target_beam_idx=int(n),
                )

                X_by_beam[int(n)].append(x)
                pos_by_beam[int(n)].append((b, int(c), int(n)))

        for n in range(N):
            if len(X_by_beam[n]) == 0:
                continue

            X = np.asarray(X_by_beam[n], dtype=np.float32)
            model = self.models.get(n, None)

            if model is None:
                raise ValueError(f"No trained regressor for evaluated slot {n}")
            else:
                y_hat = model.predict(X).astype(np.float32)

            for k, (b, c, beam_idx) in enumerate(pos_by_beam[n]):
                pred[b, c, beam_idx] = y_hat[k]

        return pred

    def set_xgb_device(self, device="cpu", logger=None):
        if device is None or len(str(device)) == 0:
            return

        device = str(device)
        self.xgb_params["device"] = device

        if logger:
            logger.info("=" * 100)
            logger.info(f"Setting XGBoost prediction device to: {device}")
            logger.info("=" * 100)

        for beam_idx, model in self.models.items():
            if model is None:
                continue

            try:
                model.set_params(device=device)
            except Exception as e:
                if logger:
                    logger.warning(f"Beam {beam_idx}: set_params failed: {e}")

            try:
                model.get_booster().set_param({"device": device})
            except Exception as e:
                if logger:
                    logger.warning(f"Beam {beam_idx}: booster.set_param failed: {e}")

    def save(self, path, extra=None):
        save_dir = os.path.dirname(path)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)

        payload = {
            "models": self.models,
            "beam_means": self.beam_means,
            "max_cells": self.max_cells,
            "num_beams": self.num_beams,
            "beam_start_index": self.beam_start_index,
            "sentinel": self.sentinel,
            "include_cell_id_feature": self.include_cell_id_feature,
            "use_public_features": self.use_public_features,
            "xgb_params": self.xgb_params,
            "feature_dim": self.feature_dim,
            "extra": extra or {},
        }

        with open(path, "wb") as f:
            pickle.dump(payload, f)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            payload = pickle.load(f)

        obj = cls(
            max_cells=payload["max_cells"],
            num_beams=payload["num_beams"],
            beam_start_index=payload["beam_start_index"],
            sentinel=payload["sentinel"],
            include_cell_id_feature=payload.get("include_cell_id_feature", False),
            use_public_features=payload.get("use_public_features", True),
            xgb_params=payload["xgb_params"],
        )

        obj.models = payload["models"]
        obj.beam_means = payload["beam_means"]
        obj.feature_dim = payload.get("feature_dim", None)
        obj.extra = payload.get("extra", {})

        return obj


def unpack_batch(batch, device):
    (
        rsrp_t,
        valid_indicator_t,
        cell_ids_t,
        direction_t,
        cell_pos_t,
        cell_power_t,
        beam_num_t,
        beam_scenario_t,
    ) = batch

    rsrp_t = rsrp_t.to(device, non_blocking=True)
    valid_indicator_t = valid_indicator_t.to(device, non_blocking=True).bool()
    cell_ids_t = cell_ids_t.to(device, non_blocking=True).long()

    direction_t = direction_t.to(device, non_blocking=True).float()
    cell_pos_t = cell_pos_t.to(device, non_blocking=True).float()
    cell_power_t = cell_power_t.to(device, non_blocking=True).float()
    beam_num_t = beam_num_t.to(device, non_blocking=True).long()
    beam_scenario_t = beam_scenario_t.to(device, non_blocking=True).long()

    return (
        rsrp_t,
        valid_indicator_t,
        cell_ids_t,
        direction_t,
        cell_pos_t,
        cell_power_t,
        beam_num_t,
        beam_scenario_t,
    )


def build_xgb_training_data(loader, args, mask_mode, epoch, logger):
    if mask_mode not in ["beam_random", "cell_random"]:
        raise ValueError("Training mask_mode must be beam_random or cell_random.")

    feature_builder = XGBContextPublicFeatureBuilder(
        max_cells=args.max_cells,
        num_beams=args.num_beams,
        beam_start_index=args.beam_start_index,
        sentinel=args.sentinel,
        include_cell_id_feature=args.include_cell_id_feature,
        use_public_features=args.use_public_features,
    )

    mask_generator = MaskGenerator(
        max_cells=args.max_cells,
        num_beams=args.num_beams,
        beam_start_index=args.beam_start_index,
        keep_at_least_one_observed=True,
    )

    X_by_beam = {i: [] for i in range(args.num_beams)}
    y_by_beam = {i: [] for i in range(args.num_beams)}

    max_rows_per_beam = int(args.max_train_rows_per_beam)

    logger.info("=" * 120)
    logger.info("Building XGB training data with public features")
    logger.info(f"epoch: {epoch}")
    logger.info(f"mask_mode: {mask_mode}")
    logger.info(f"train_mask_ratio: {args.train_mask_ratio}")
    logger.info(f"num_mask_repeats: {args.num_mask_repeats}")
    logger.info(f"max_train_rows_per_beam: {max_rows_per_beam}")
    logger.info(f"use_public_features: {args.use_public_features}")
    logger.info("=" * 120)

    pbar = tqdm(loader, desc=f"Build train data | epoch={epoch} | {mask_mode}")

    for batch_idx, batch in enumerate(pbar):
        (
            rsrp_t,
            valid_indicator_t,
            cell_ids_t,
            direction_t,
            cell_pos_t,
            cell_power_t,
            beam_num_t,
            beam_scenario_t,
        ) = unpack_batch(batch, args.device)

        B, C, N, _ = rsrp_t.shape

        rsrp = rsrp_t.detach().cpu().numpy()
        valid_indicator = valid_indicator_t.detach().cpu().numpy().astype(bool)
        cell_ids = cell_ids_t.detach().cpu().numpy()
        direction = direction_t.detach().cpu().numpy()
        cell_pos = cell_pos_t.detach().cpu().numpy()
        cell_power = cell_power_t.detach().cpu().numpy()
        beam_num = beam_num_t.detach().cpu().numpy()
        beam_scenario = beam_scenario_t.detach().cpu().numpy()

        for repeat_idx in range(args.num_mask_repeats):
            eval_mask_t, _, _ = mask_generator.generate(
                valid_indicator=valid_indicator_t,
                mask_mode=mask_mode,
                mask_ratio=args.train_mask_ratio,
                cell_ids=cell_ids_t,
                specified_cell_ids=None,
            )

            eval_mask = eval_mask_t.detach().cpu().numpy().astype(bool)

            for b in range(B):
                positions = np.argwhere(eval_mask[b])

                if positions.shape[0] == 0:
                    continue

                if args.max_targets_per_sample_per_repeat > 0:
                    if positions.shape[0] > args.max_targets_per_sample_per_repeat:
                        chosen = np.random.choice(
                            positions.shape[0],
                            size=args.max_targets_per_sample_per_repeat,
                            replace=False,
                        )
                        positions = positions[chosen]

                for c, n in positions:
                    n = int(n)

                    if len(X_by_beam[n]) >= max_rows_per_beam:
                        continue

                    x = feature_builder.build_one(
                        rsrp_sample=rsrp[b],
                        valid_indicator_sample=valid_indicator[b],
                        cell_ids_sample=cell_ids[b],
                        direction_sample=direction[b],
                        cell_pos_sample=cell_pos[b],
                        cell_power_sample=cell_power[b],
                        beam_num_sample=beam_num[b],
                        beam_scenario_sample=beam_scenario[b],
                        eval_mask_sample=eval_mask[b],
                        target_cell_idx=int(c),
                        target_beam_idx=n,
                    )

                    y = float(rsrp[b, int(c), n, 0])

                    X_by_beam[n].append(x)
                    y_by_beam[n].append(y)

        pbar.set_postfix({f"b{i}": len(X_by_beam[i]) for i in range(min(args.num_beams, 4))})

        if all(
            len(X_by_beam[i]) >= max_rows_per_beam
            for i in range(args.beam_start_index, args.num_beams)
        ):
            logger.info("All target beams reached max_train_rows_per_beam. Stop early.")
            break

    for i in range(args.num_beams):
        if len(X_by_beam[i]) > 0:
            X_by_beam[i] = np.asarray(X_by_beam[i], dtype=np.float32)
            y_by_beam[i] = np.asarray(y_by_beam[i], dtype=np.float32)
        else:
            X_by_beam[i] = np.empty((0, 0), dtype=np.float32)
            y_by_beam[i] = np.empty((0,), dtype=np.float32)

        logger.info(f"Beam {i}: X={X_by_beam[i].shape}, y={y_by_beam[i].shape}")

    return X_by_beam, y_by_beam


def train_one_epoch_xgb(train_loader, args, mask_mode, epoch, logger):
    X_by_beam, y_by_beam = build_xgb_training_data(
        loader=train_loader,
        args=args,
        mask_mode=mask_mode,
        epoch=epoch,
        logger=logger,
    )

    xgb_params = {
        "objective": "reg:squarederror",
        "n_estimators": args.xgb_n_estimators,
        "max_depth": args.xgb_max_depth,
        "learning_rate": args.xgb_learning_rate,
        "subsample": args.xgb_subsample,
        "colsample_bytree": args.xgb_colsample_bytree,
        "reg_lambda": args.xgb_reg_lambda,
        "reg_alpha": args.xgb_reg_alpha,
        "min_child_weight": args.xgb_min_child_weight,
        "tree_method": args.xgb_tree_method,
        "n_jobs": args.xgb_n_jobs,
        "random_state": args.seed + epoch,
    }

    if args.xgb_device is not None and len(str(args.xgb_device)) > 0:
        xgb_params["device"] = args.xgb_device

    imputer = XGBContextPublicImputer(
        max_cells=args.max_cells,
        num_beams=args.num_beams,
        beam_start_index=args.beam_start_index,
        sentinel=args.sentinel,
        include_cell_id_feature=args.include_cell_id_feature,
        use_public_features=args.use_public_features,
        xgb_params=xgb_params,
    )

    logger.info("=" * 120)
    logger.info("Start fitting XGBContextPublicImputer")
    logger.info(f"epoch: {epoch}")
    logger.info(f"mask_mode: {mask_mode}")
    logger.info(f"xgb_params: {xgb_params}")
    logger.info("=" * 120)

    imputer.fit(X_by_beam, y_by_beam, logger=logger)

    return imputer


def evaluate_xgb_context_public(
    imputer,
    loader,
    args,
    logger,
    mask_mode,
    mask_ratio,
    tag="",
    deterministic_seed=None,
    specified_cell_ids=None,
    metric_cell_groups: Optional[Dict[str, List[int]]] = None,
):
    if mask_mode not in ["beam_random", "cell_random", "cell_id"]:
        raise ValueError(
            f"Unsupported mask_mode={mask_mode}. "
            f"Choose from beam_random / cell_random / cell_id."
        )

    if deterministic_seed is not None:
        set_seed(deterministic_seed)

    keep_at_least_one_observed = mask_mode in ["beam_random", "cell_random"]

    mask_generator = MaskGenerator(
        max_cells=args.max_cells,
        num_beams=args.num_beams,
        beam_start_index=args.beam_start_index,
        keep_at_least_one_observed=keep_at_least_one_observed,
    )

    eps = 1e-8
    overall_stat = init_metric_stat(with_r2=True)

    total_samples = 0
    total_valid_points = 0
    total_masked_points = 0
    total_unmasked_points = 0
    total_valid_cells = 0
    total_masked_cells = 0

    if metric_cell_groups is None:
        metric_cell_groups = {}

    group_cell_id_tensors = {}
    group_stats = {}

    for group_name, group_cell_ids in metric_cell_groups.items():
        group_cell_ids = [] if group_cell_ids is None else [int(x) for x in group_cell_ids]

        if len(group_cell_ids) == 0:
            group_cell_id_tensors[group_name] = None
        else:
            group_cell_id_tensors[group_name] = torch.tensor(
                group_cell_ids,
                dtype=torch.long,
                device=args.device,
            )

        group_stats[group_name] = init_metric_stat(with_r2=True)
        group_stats[group_name]["masked_points"] = 0
        group_stats[group_name]["masked_cells"] = 0
        group_stats[group_name]["valid_cells"] = 0

    logger.info("\n" + "=" * 140)
    logger.info("Start XGB-Context-Public evaluation")
    logger.info(f"tag: {tag}")
    logger.info(f"mask_mode: {mask_mode}")
    logger.info(f"mask_ratio: {mask_ratio}")
    logger.info(f"beam_start_index: {args.beam_start_index}")
    logger.info(f"use_public_features: {imputer.use_public_features}")
    logger.info(f"feature_dim: {imputer.feature_dim}")
    logger.info(f"specified_cell_ids count: {0 if specified_cell_ids is None else len(specified_cell_ids)}")
    logger.info(f"keep_at_least_one_observed: {keep_at_least_one_observed}")

    if len(metric_cell_groups) > 0:
        logger.info("-" * 140)
        logger.info("Metric cell groups, only used for evaluation, not for masking:")
        for group_name, group_cell_ids in metric_cell_groups.items():
            logger.info(
                f"  {group_name:<35}: "
                f"{0 if group_cell_ids is None else len(group_cell_ids)} cells"
            )

    logger.info("-" * 140)
    logger.info("Metrics:")
    logger.info("  MAE/RMSE/NMSE: sample-level average over masked beam positions")
    logger.info("  P10/P90      : percentiles over sample-level metric values")
    logger.info("  R2           : global-level over masked positions only")
    logger.info("  Compact order: MAE/RMSE/NMSE/R2")
    logger.info("  Each metric  : Overall,Serving,Neighbor")
    logger.info("=" * 140)

    pbar = tqdm(loader, desc=f"{tag} | {mask_mode} | ratio={mask_ratio}")

    for batch_idx, batch in enumerate(pbar):
        (
            rsrp_t,
            valid_indicator_t,
            cell_ids_t,
            direction_t,
            cell_pos_t,
            cell_power_t,
            beam_num_t,
            beam_scenario_t,
        ) = unpack_batch(batch, args.device)

        eval_mask_t, cell_mask_t, valid_beam_indicator_t = mask_generator.generate(
            valid_indicator=valid_indicator_t,
            mask_mode=mask_mode,
            mask_ratio=mask_ratio,
            cell_ids=cell_ids_t,
            specified_cell_ids=specified_cell_ids,
        )

        rsrp_np = rsrp_t.detach().cpu().numpy()
        valid_np = valid_indicator_t.detach().cpu().numpy().astype(bool)
        cell_ids_np = cell_ids_t.detach().cpu().numpy()
        direction_np = direction_t.detach().cpu().numpy()
        cell_pos_np = cell_pos_t.detach().cpu().numpy()
        cell_power_np = cell_power_t.detach().cpu().numpy()
        beam_num_np = beam_num_t.detach().cpu().numpy()
        beam_scenario_np = beam_scenario_t.detach().cpu().numpy()
        eval_mask_np = eval_mask_t.detach().cpu().numpy().astype(bool)

        pred_np = imputer.predict_batch_numpy(
            rsrp=rsrp_np,
            valid_indicator=valid_np,
            cell_ids=cell_ids_np,
            direction=direction_np,
            cell_pos=cell_pos_np,
            cell_power=cell_power_np,
            beam_num=beam_num_np,
            beam_scenario=beam_scenario_np,
            eval_mask=eval_mask_np,
        )

        pred = torch.from_numpy(pred_np).to(args.device)
        target = rsrp_t[:, :, :, 0].float()

        eval_mask = eval_mask_t.bool()
        cell_mask = cell_mask_t.bool()
        valid_beam_indicator = valid_beam_indicator_t.bool()
        unmasked_mask = valid_beam_indicator & (~eval_mask)

        B, C, N = target.shape
        valid_cells = valid_beam_indicator.any(dim=2)

        mae_s, mae_serv, mae_nei = update_metric_stat(
            stat=overall_stat,
            pred=pred,
            target=target,
            eval_mask=eval_mask,
            serving_cell_index=args.serving_cell_index,
            eps=eps,
        )

        for group_name, group_ids_tensor in group_cell_id_tensors.items():
            if group_ids_tensor is None or group_ids_tensor.numel() == 0:
                group_cell_pos = torch.zeros_like(cell_ids_t, dtype=torch.bool)
            else:
                group_cell_pos = torch.isin(cell_ids_t, group_ids_tensor)

            group_eval_mask = eval_mask & group_cell_pos.unsqueeze(-1)

            update_metric_stat(
                stat=group_stats[group_name],
                pred=pred,
                target=target,
                eval_mask=group_eval_mask,
                serving_cell_index=args.serving_cell_index,
                eps=eps,
            )

            group_stats[group_name]["masked_points"] += int(group_eval_mask.sum().item())
            group_stats[group_name]["masked_cells"] += int(
                (cell_mask & valid_cells & group_cell_pos).sum().item()
            )
            group_stats[group_name]["valid_cells"] += int(
                (valid_cells & group_cell_pos).sum().item()
            )

        total_samples += B
        total_valid_points += int(valid_beam_indicator.sum().item())
        total_masked_points += int(eval_mask.sum().item())
        total_unmasked_points += int(unmasked_mask.sum().item())
        total_valid_cells += int(valid_cells.sum().item())
        total_masked_cells += int((cell_mask & valid_cells).sum().item())

        batch_mae = mae_s.mean().item() if mae_s.numel() > 0 else float("nan")
        batch_serv_mae = mae_serv.mean().item() if mae_serv.numel() > 0 else float("nan")
        batch_nei_mae = mae_nei.mean().item() if mae_nei.numel() > 0 else float("nan")
        cur_r2 = overall_stat["r2_meter"].compute()

        pbar.set_postfix({
            "MAE": format_float(batch_mae),
            "Srv": format_float(batch_serv_mae),
            "Nbr": format_float(batch_nei_mae),
            "R2": format_float(cur_r2),
        })

    results = {
        "tag": tag,
        "mask_mode": mask_mode,
        "mask_ratio": mask_ratio,
        "beam_start_index": args.beam_start_index,
        "use_public_features": imputer.use_public_features,
        "feature_dim": imputer.feature_dim,
        "specified_cell_ids_count": 0 if specified_cell_ids is None else len(specified_cell_ids),
    }

    results.update(pack_metric_stat(overall_stat))

    results.update({
        "total_samples": int(total_samples),
        "total_valid_points": int(total_valid_points),
        "total_masked_points": int(total_masked_points),
        "total_unmasked_points": int(total_unmasked_points),
        "total_valid_cells": int(total_valid_cells),
        "total_masked_cells": int(total_masked_cells),
        "group_metrics": {},
    })

    for group_name, stat in group_stats.items():
        gr = pack_metric_stat(stat)

        gr.update({
            "masked_points": int(stat["masked_points"]),
            "masked_cells": int(stat["masked_cells"]),
            "valid_cells": int(stat["valid_cells"]),
        })

        results["group_metrics"][group_name] = gr

    logger.info("\n" + "=" * 140)
    logger.info("XGB-Context-Public Evaluation Results")
    logger.info(f"tag: {tag}")
    logger.info(f"mask_mode: {mask_mode}")
    logger.info(f"mask_ratio: {mask_ratio}")
    logger.info(f"beam_start_index: {args.beam_start_index}")

    logger.info("-" * 140)
    logger.info(
        "RSRP MAE  Total,Serving,Neighbor : "
        f"{format_metric_p10p90(results['rsrp_mae'], results['rsrp_mae_p10'], results['rsrp_mae_p90'])},"
        f"{format_metric_p10p90(results['rsrp_mae_serving'], results['rsrp_mae_serving_p10'], results['rsrp_mae_serving_p90'])},"
        f"{format_metric_p10p90(results['rsrp_mae_neighbor'], results['rsrp_mae_neighbor_p10'], results['rsrp_mae_neighbor_p90'])}"
    )
    logger.info(
        "RSRP RMSE Total,Serving,Neighbor : "
        f"{format_metric_p10p90(results['rsrp_rmse'], results['rsrp_rmse_p10'], results['rsrp_rmse_p90'])},"
        f"{format_metric_p10p90(results['rsrp_rmse_serving'], results['rsrp_rmse_serving_p10'], results['rsrp_rmse_serving_p90'])},"
        f"{format_metric_p10p90(results['rsrp_rmse_neighbor'], results['rsrp_rmse_neighbor_p10'], results['rsrp_rmse_neighbor_p90'])}"
    )
    logger.info(
        "RSRP NMSE Total,Serving,Neighbor : "
        f"{format_metric_p10p90(results['rsrp_nmse'], results['rsrp_nmse_p10'], results['rsrp_nmse_p90'])},"
        f"{format_metric_p10p90(results['rsrp_nmse_serving'], results['rsrp_nmse_serving_p10'], results['rsrp_nmse_serving_p90'])},"
        f"{format_metric_p10p90(results['rsrp_nmse_neighbor'], results['rsrp_nmse_neighbor_p10'], results['rsrp_nmse_neighbor_p90'])}"
    )
    logger.info(
        "R2 global Masked                 : "
        f"{format_float(results['r2_masked_global'])}"
    )

    logger.info("-" * 140)
    logger.info("MAE/RMSE/NMSE/R2 compact summary:")
    logger.info(results["compact_summary"])

    logger.info("-" * 140)
    logger.info(f"Total samples          : {results['total_samples']}")
    logger.info(f"Total valid beam points: {results['total_valid_points']}")
    logger.info(f"Total masked points    : {results['total_masked_points']}")
    logger.info(f"Total unmasked points  : {results['total_unmasked_points']}")
    logger.info(f"Total valid cells      : {results['total_valid_cells']}")
    logger.info(f"Total masked cells     : {results['total_masked_cells']}")

    if results["total_valid_points"] > 0:
        logger.info(
            f"Actual point mask ratio: "
            f"{results['total_masked_points'] / results['total_valid_points'] * 100:.2f}%"
        )

    if results["total_valid_cells"] > 0:
        logger.info(
            f"Actual cell mask ratio : "
            f"{results['total_masked_cells'] / results['total_valid_cells'] * 100:.2f}%"
        )

    logger.info("-" * 140)
    logger.info(
        f"Valid sample counts all/serving/neighbor: "
        f"{results['valid_sample_count_all']},"
        f"{results['valid_sample_count_serving']},"
        f"{results['valid_sample_count_neighbor']}"
    )
    logger.info(f"R2 masked point count: {results['r2_masked_point_count']}")

    if len(results["group_metrics"]) > 0:
        logger.info("\n" + "-" * 220)
        logger.info("Cell-group metrics under the same unified all-cell mask")
        logger.info("Each MAE/RMSE/NMSE value is formatted as: mean[p10, p90]")
        logger.info("R2 has no P10/P90")
        logger.info("-" * 220)

        for group_name, gr in results["group_metrics"].items():
            logger.info("-" * 220)
            logger.info(f"Group: {group_name}")

            logger.info(
                "  RSRP MAE  Total,Serving,Neighbor : "
                f"{format_metric_p10p90(gr['rsrp_mae'], gr['rsrp_mae_p10'], gr['rsrp_mae_p90'])},"
                f"{format_metric_p10p90(gr['rsrp_mae_serving'], gr['rsrp_mae_serving_p10'], gr['rsrp_mae_serving_p90'])},"
                f"{format_metric_p10p90(gr['rsrp_mae_neighbor'], gr['rsrp_mae_neighbor_p10'], gr['rsrp_mae_neighbor_p90'])}"
            )
            logger.info(
                "  RSRP RMSE Total,Serving,Neighbor : "
                f"{format_metric_p10p90(gr['rsrp_rmse'], gr['rsrp_rmse_p10'], gr['rsrp_rmse_p90'])},"
                f"{format_metric_p10p90(gr['rsrp_rmse_serving'], gr['rsrp_rmse_serving_p10'], gr['rsrp_rmse_serving_p90'])},"
                f"{format_metric_p10p90(gr['rsrp_rmse_neighbor'], gr['rsrp_rmse_neighbor_p10'], gr['rsrp_rmse_neighbor_p90'])}"
            )
            logger.info(
                "  RSRP NMSE Total,Serving,Neighbor : "
                f"{format_metric_p10p90(gr['rsrp_nmse'], gr['rsrp_nmse_p10'], gr['rsrp_nmse_p90'])},"
                f"{format_metric_p10p90(gr['rsrp_nmse_serving'], gr['rsrp_nmse_serving_p10'], gr['rsrp_nmse_serving_p90'])},"
                f"{format_metric_p10p90(gr['rsrp_nmse_neighbor'], gr['rsrp_nmse_neighbor_p10'], gr['rsrp_nmse_neighbor_p90'])}"
            )
            logger.info(
                "  R2 global Masked                 : "
                f"{format_float(gr['r2_masked_global'])}"
            )
            logger.info("  MAE/RMSE/NMSE/R2 compact summary:")
            logger.info(f"  {gr['compact_summary']}")
            logger.info(
                f"  Pts={gr['masked_points']}, "
                f"Cells={gr['masked_cells']}, "
                f"Samples={gr['valid_sample_count_all']}, "
                f"R2Pts={gr['r2_masked_point_count']}"
            )

    logger.info("=" * 140)

    return results


def get_checkpoint_paths(args):
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    public_tag = "public" if args.use_public_features else "nopublic"

    base = (
        f"xgb_context_{public_tag}_"
        f"{args.mask_mode}_"
        f"ratio{args.train_mask_ratio}_"
        f"beamstart{args.beam_start_index}"
    )

    best_path = os.path.join(args.checkpoint_dir, f"{base}_best.pkl")
    last_path = os.path.join(args.checkpoint_dir, f"{base}_last.pkl")

    return best_path, last_path


def save_checkpoint(imputer, path, args, epoch, eval_results, best_metric, logger):
    imputer.save(
        path,
        extra={
            "epoch": epoch,
            "mask_mode": args.mask_mode,
            "train_mask_ratio": args.train_mask_ratio,
            "eval_mask_ratio": args.eval_mask_ratio,
            "beam_start_index": args.beam_start_index,
            "best_metric": best_metric,
            "eval_results": eval_results,
            "args": vars(args),
            "time": time.strftime("%Y%m%d_%H%M%S"),
        },
    )

    logger.info("=" * 120)
    logger.info(f"Checkpoint saved: {path}")
    logger.info(f"epoch: {epoch}")
    logger.info(f"best_metric: {best_metric}")
    logger.info("=" * 120)


def train_loop(train_loader, validation_loader, args, logger):
    if args.mask_mode not in ["beam_random", "cell_random"]:
        raise ValueError("args.mask_mode must be beam_random or cell_random for training.")

    best_path, last_path = get_checkpoint_paths(args)

    best_metric = float("inf")
    best_epoch = -1

    logger.info("=" * 120)
    logger.info("Start XGB-Context-Public training")
    logger.info(f"mask_mode: {args.mask_mode}")
    logger.info(f"train_mask_ratio: {args.train_mask_ratio}")
    logger.info(f"eval_mask_ratio: {args.eval_mask_ratio}")
    logger.info(f"use_public_features: {args.use_public_features}")
    logger.info(f"best checkpoint: {best_path}")
    logger.info("=" * 120)

    for epoch in range(1, args.epochs + 1):
        logger.info("\n" + "=" * 120)
        logger.info(f"Epoch {epoch}/{args.epochs}")
        logger.info("=" * 120)

        set_seed(args.seed + epoch)

        imputer = train_one_epoch_xgb(
            train_loader=train_loader,
            args=args,
            mask_mode=args.mask_mode,
            epoch=epoch,
            logger=logger,
        )

        eval_results = evaluate_xgb_context_public(
            imputer=imputer,
            loader=validation_loader,
            args=args,
            logger=logger,
            mask_mode=args.mask_mode,
            mask_ratio=args.eval_mask_ratio,
            tag=f"epoch_{epoch}_eval",
            deterministic_seed=args.eval_seed,
            specified_cell_ids=None,
        )

        current_metric = eval_results["rsrp_mae"]

        save_checkpoint(
            imputer=imputer,
            path=last_path,
            args=args,
            epoch=epoch,
            eval_results=eval_results,
            best_metric=best_metric,
            logger=logger,
        )

        if np.isfinite(current_metric) and current_metric < best_metric:
            best_metric = current_metric
            best_epoch = epoch

            save_checkpoint(
                imputer=imputer,
                path=best_path,
                args=args,
                epoch=epoch,
                eval_results=eval_results,
                best_metric=best_metric,
                logger=logger,
            )

            logger.info(f"New best model at epoch {epoch}: RSRP MAE={best_metric:.4f}")

        logger.info(
            f"Epoch {epoch} finished. "
            f"Current MAE={format_float(current_metric)}, "
            f"Best MAE={format_float(best_metric)} at epoch {best_epoch}"
        )

    logger.info("\n" + "=" * 120)
    logger.info("Training completed")
    logger.info(f"Best epoch: {best_epoch}")
    logger.info(f"Best RSRP MAE: {format_float(best_metric)}")
    logger.info(f"Best checkpoint: {best_path}")
    logger.info("=" * 120)


def log_final_summary(all_results, logger):
    logger.info("\n" + "=" * 220)
    logger.info("Final XGB Public Test Summary")
    logger.info("MAE/RMSE/NMSE format: mean[p10, p90]")
    logger.info("R2 format: value only")
    logger.info("Compact order: MAE/RMSE/NMSE/R2")
    logger.info("For MAE/RMSE/NMSE: Overall,Serving,Neighbor")
    logger.info("=" * 220)

    for name, r in all_results.items():
        logger.info("-" * 220)
        logger.info(f"Experiment: {name}")
        logger.info(
            f"  tag={r.get('tag', '')}, "
            f"mask_mode={r.get('mask_mode', '')}, "
            f"mask_ratio={r.get('mask_ratio', '')}, "
            f"beam_start_index={r.get('beam_start_index', '')}"
        )

        logger.info(
            "  RSRP MAE  Total,Serving,Neighbor : "
            f"{format_metric_p10p90(r['rsrp_mae'], r['rsrp_mae_p10'], r['rsrp_mae_p90'])},"
            f"{format_metric_p10p90(r['rsrp_mae_serving'], r['rsrp_mae_serving_p10'], r['rsrp_mae_serving_p90'])},"
            f"{format_metric_p10p90(r['rsrp_mae_neighbor'], r['rsrp_mae_neighbor_p10'], r['rsrp_mae_neighbor_p90'])}"
        )

        logger.info(
            "  RSRP RMSE Total,Serving,Neighbor : "
            f"{format_metric_p10p90(r['rsrp_rmse'], r['rsrp_rmse_p10'], r['rsrp_rmse_p90'])},"
            f"{format_metric_p10p90(r['rsrp_rmse_serving'], r['rsrp_rmse_serving_p10'], r['rsrp_rmse_serving_p90'])},"
            f"{format_metric_p10p90(r['rsrp_rmse_neighbor'], r['rsrp_rmse_neighbor_p10'], r['rsrp_rmse_neighbor_p90'])}"
        )

        logger.info(
            "  RSRP NMSE Total,Serving,Neighbor : "
            f"{format_metric_p10p90(r['rsrp_nmse'], r['rsrp_nmse_p10'], r['rsrp_nmse_p90'])},"
            f"{format_metric_p10p90(r['rsrp_nmse_serving'], r['rsrp_nmse_serving_p10'], r['rsrp_nmse_serving_p90'])},"
            f"{format_metric_p10p90(r['rsrp_nmse_neighbor'], r['rsrp_nmse_neighbor_p10'], r['rsrp_nmse_neighbor_p90'])}"
        )

        logger.info(
            "  R2 global Masked                 : "
            f"{format_float(r['r2_masked_global'])}"
        )

        logger.info("  MAE/RMSE/NMSE/R2 compact summary:")
        logger.info(f"  {r['compact_summary']}")

        logger.info(
            f"  Valid sample counts all/serving/neighbor: "
            f"{r.get('valid_sample_count_all', 0)}, "
            f"{r.get('valid_sample_count_serving', 0)}, "
            f"{r.get('valid_sample_count_neighbor', 0)}"
        )

        logger.info(
            f"  R2 masked point count: {r.get('r2_masked_point_count', 0)}"
        )

    logger.info("=" * 220)

    has_group_metrics = any(
        isinstance(r, dict)
        and "group_metrics" in r
        and len(r["group_metrics"]) > 0
        for r in all_results.values()
    )

    if has_group_metrics:
        logger.info("\n" + "=" * 240)
        logger.info("Final XGB Public Cell-group Summary under the Same Unified Mask")
        logger.info("MAE/RMSE/NMSE format: mean[p10, p90]")
        logger.info("R2 format: value only")
        logger.info("=" * 240)

        for exp_name, r in all_results.items():
            if "group_metrics" not in r or len(r["group_metrics"]) == 0:
                continue

            logger.info("-" * 240)
            logger.info(f"Experiment: {exp_name}")

            for group_name, gr in r["group_metrics"].items():
                logger.info("-" * 240)
                logger.info(f"  Group: {group_name}")

                logger.info(
                    "    RSRP MAE  Total,Serving,Neighbor : "
                    f"{format_metric_p10p90(gr['rsrp_mae'], gr['rsrp_mae_p10'], gr['rsrp_mae_p90'])},"
                    f"{format_metric_p10p90(gr['rsrp_mae_serving'], gr['rsrp_mae_serving_p10'], gr['rsrp_mae_serving_p90'])},"
                    f"{format_metric_p10p90(gr['rsrp_mae_neighbor'], gr['rsrp_mae_neighbor_p10'], gr['rsrp_mae_neighbor_p90'])}"
                )

                logger.info(
                    "    RSRP RMSE Total,Serving,Neighbor : "
                    f"{format_metric_p10p90(gr['rsrp_rmse'], gr['rsrp_rmse_p10'], gr['rsrp_rmse_p90'])},"
                    f"{format_metric_p10p90(gr['rsrp_rmse_serving'], gr['rsrp_rmse_serving_p10'], gr['rsrp_rmse_serving_p90'])},"
                    f"{format_metric_p10p90(gr['rsrp_rmse_neighbor'], gr['rsrp_rmse_neighbor_p10'], gr['rsrp_rmse_neighbor_p90'])}"
                )

                logger.info(
                    "    RSRP NMSE Total,Serving,Neighbor : "
                    f"{format_metric_p10p90(gr['rsrp_nmse'], gr['rsrp_nmse_p10'], gr['rsrp_nmse_p90'])},"
                    f"{format_metric_p10p90(gr['rsrp_nmse_serving'], gr['rsrp_nmse_serving_p10'], gr['rsrp_nmse_serving_p90'])},"
                    f"{format_metric_p10p90(gr['rsrp_nmse_neighbor'], gr['rsrp_nmse_neighbor_p10'], gr['rsrp_nmse_neighbor_p90'])}"
                )

                logger.info(
                    "    R2 global Masked                 : "
                    f"{format_float(gr['r2_masked_global'])}"
                )

                logger.info("    MAE/RMSE/NMSE/R2 compact summary:")
                logger.info(f"    {gr['compact_summary']}")

                logger.info(
                    f"    Pts={gr.get('masked_points', 0)}, "
                    f"Cells={gr.get('masked_cells', 0)}, "
                    f"Samples={gr.get('valid_sample_count_all', 0)}, "
                    f"R2Pts={gr.get('r2_masked_point_count', 0)}"
                )

        logger.info("=" * 240)


def test_only(test_loader, args, logger):
    model_path = args.model_path

    if model_path is None or len(str(model_path)) == 0:
        best_path, _ = get_checkpoint_paths(args)
        model_path = best_path

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"XGB checkpoint not found: {model_path}")

    logger.info("=" * 120)
    logger.info(f"Loading XGBContextPublicImputer from: {model_path}")
    logger.info("=" * 120)

    imputer = XGBContextPublicImputer.load(model_path)

    xgb_predict_device = getattr(args, "xgb_predict_device", "cpu")
    imputer.set_xgb_device(xgb_predict_device, logger=logger)

    all_results = {}

    test_mode = getattr(args, "test_mode", args.mask_mode)

    logger.info("=" * 120)
    logger.info("XGB Public Test Config")
    logger.info(f"test_mode: {test_mode}")
    logger.info(f"args.mask_mode: {args.mask_mode}")
    logger.info(f"model_path: {model_path}")
    logger.info("=" * 120)

    if test_mode == "beam_random":
        for ratio in args.mask_ratios:
            result = evaluate_xgb_context_public(
                imputer=imputer,
                loader=test_loader,
                args=args,
                logger=logger,
                mask_mode="beam_random",
                mask_ratio=ratio,
                tag=f"beam_random_ratio_{ratio}",
                deterministic_seed=args.eval_seed,
                specified_cell_ids=None,
                metric_cell_groups=None,
            )
            all_results[f"beam_random_{ratio}"] = result

    elif test_mode == "cell_random":
        for ratio in args.mask_ratios:
            result = evaluate_xgb_context_public(
                imputer=imputer,
                loader=test_loader,
                args=args,
                logger=logger,
                mask_mode="cell_random",
                mask_ratio=ratio,
                tag=f"cell_random_ratio_{ratio}",
                deterministic_seed=args.eval_seed,
                specified_cell_ids=None,
                metric_cell_groups=None,
            )
            all_results[f"cell_random_{ratio}"] = result

    elif test_mode == "cell_id":
        specified_cell_ids = parse_int_list(args.specified_cell_ids)

        logger.info("=" * 100)
        logger.info("Specified cell ids for XGB Public test:")
        logger.info(specified_cell_ids)
        logger.info(f"Number of specified cell ids: {len(specified_cell_ids)}")
        logger.info("=" * 100)

        result = evaluate_xgb_context_public(
            imputer=imputer,
            loader=test_loader,
            args=args,
            logger=logger,
            mask_mode="cell_id",
            mask_ratio=0.0,
            tag="specified_cell_ids",
            deterministic_seed=args.eval_seed,
            specified_cell_ids=specified_cell_ids,
            metric_cell_groups=None,
        )
        all_results["specified_cell_ids"] = result

    elif test_mode == "cell_groups":
        if args.cell_group_file is None or len(str(args.cell_group_file)) == 0:
            raise ValueError("test_mode='cell_groups' requires args.cell_group_file.")

        group_info = load_cell_group_file(
            path=args.cell_group_file,
            logger=logger,
            group_format=getattr(args, "cell_group_format", "auto"),
        )

        mask_cell_ids, metric_cell_groups = build_metric_cell_groups_from_group_info(
            args=args,
            group_info=group_info,
            logger=logger,
        )

        result = evaluate_xgb_context_public(
            imputer=imputer,
            loader=test_loader,
            args=args,
            logger=logger,
            mask_mode="cell_id",
            mask_ratio=0.0,
            tag=f"cell_groups_{group_info['format']}_all_masked",
            deterministic_seed=args.eval_seed,
            specified_cell_ids=mask_cell_ids,
            metric_cell_groups=metric_cell_groups,
        )

        all_results[f"cell_groups_{group_info['format']}_all_masked"] = result

    elif test_mode == "all_random":
        for eval_mask_mode in ["beam_random", "cell_random"]:
            for ratio in args.mask_ratios:
                result = evaluate_xgb_context_public(
                    imputer=imputer,
                    loader=test_loader,
                    args=args,
                    logger=logger,
                    mask_mode=eval_mask_mode,
                    mask_ratio=ratio,
                    tag=f"{eval_mask_mode}_ratio_{ratio}",
                    deterministic_seed=args.eval_seed,
                    specified_cell_ids=None,
                    metric_cell_groups=None,
                )
                all_results[f"{eval_mask_mode}_{ratio}"] = result

    else:
        raise ValueError(
            f"Unsupported test_mode={test_mode}. "
            f"Choose from beam_random / cell_random / cell_id / cell_groups / all_random."
        )

    log_final_summary(all_results, logger)

    if args.save_result_path is not None and len(str(args.save_result_path)) > 0:
        save_dir = os.path.dirname(args.save_result_path)

        if save_dir:
            os.makedirs(save_dir, exist_ok=True)

        with open(args.save_result_path, "wb") as f:
            pickle.dump(
                {
                    "args": vars(args),
                    "results": all_results,
                    "model_path": model_path,
                },
                f,
            )

        logger.info(f"Test result saved to: {args.save_result_path}")

    return all_results


def xgb_defaults():
    return argparse.Namespace(
        max_cells=7, num_beams=8, beam_start_index=0, serving_cell_index=0,
        invalid_cell_id_values=[-1], invalid_cell_rsrp_values=[-1.0, 0.0],
        invalid_beam_values=[-1.0, 0.0], treat_zero_beam_as_invalid=True,
        min_valid_rsrp=-140, pos_scale=1, use_location_relative_to_cell=False,
        num_mask_repeats=2, max_targets_per_sample_per_repeat=64,
        max_train_rows_per_beam=300000, sentinel=-160.0,
        include_cell_id_feature=False, use_public_features=True,
        xgb_n_estimators=800, xgb_max_depth=6, xgb_learning_rate=0.03,
        xgb_subsample=0.8, xgb_colsample_bytree=0.8, xgb_reg_lambda=1.0,
        xgb_reg_alpha=0.0, xgb_min_child_weight=5, xgb_tree_method="hist",
        xgb_device="cpu", xgb_predict_device="cpu", xgb_n_jobs=8,
        batch_size=1024, num_workers=0, pin_memory=False, device="cpu",
        train_mask_ratio=0.2, eval_mask_ratio=0.2, seed=42, eval_seed=42,
        cell_group_format="auto", include_group_all=True, include_group_not_in_pci=False,
        param_group_types=PARAM_TYPES, specified_cell_ids=[], cell_group_file=None,
        save_result_path=None,
    )


def gzs_main():
    p = argparse.ArgumentParser(description=__doc__, epilog="NR example: --data-dir NR/002 --xgb-trees 10")
    for name in ("mr_file", "pci_info_file", "direction_file", "split_path"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--phase", choices=("train", "test"), default="train")
    p.add_argument("--mask_mode", choices=("beam_random", "cell_random"), default="beam_random")
    p.add_argument("--test_mode", choices=("beam_random", "cell_random", "all_random", "cell_id", "cell_groups"))
    p.add_argument("--train_mask_ratio", type=float, default=0.2)
    p.add_argument("--mask_ratios", type=float, nargs="+", default=[i / 10 for i in range(2, 9)])
    p.add_argument("--specified_cell_ids", type=int, nargs="*", default=[])
    p.add_argument("--cell_group_file")
    p.add_argument("--save_result_path")
    p.add_argument("--model_path")
    p.add_argument("--checkpoint_dir", default="checkpoints_xgb")
    p.add_argument("--log_dir", default="logs_baseline_xgb")
    p.add_argument("--xgb_device", default="cpu")
    p.add_argument("--xgb_n_estimators", type=int, default=800)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(namespace=xgb_defaults())
    if (min(args.epochs, args.xgb_n_estimators) < 1 or
            not all(0 < r < 1 for r in [args.train_mask_ratio, *args.mask_ratios])):
        p.error("Require positive epochs and trees, and mask ratios in (0, 1)")
    args.test_mode = args.test_mode or args.mask_mode
    args.eval_seed = args.seed
    args.eval_mask_ratio = args.train_mask_ratio
    logger = setup_logger(args.log_dir)
    set_seed(args.seed)
    if args.phase == "train":
        development = create_dataset(args, "train", logger)
        size = len(development)
        if size < 2:
            p.error("Need two or more development reports for checkpoint selection")
        # Hold back validation rows from training. Never rank checkpoints on the test split.
        order = np.random.default_rng(args.seed).permutation(size)
        n_val = max(1, round(size * 0.1))
        train = Subset(development, order[n_val:].tolist())
        val = Subset(development, order[:n_val].tolist())
        train_loop(create_loader(train, args, True), create_loader(val, args), args, logger)
    else:
        test_only(create_loader(create_dataset(args, "test", logger), args), args, logger)


def nr_mask(valid, mode, ratio, seed):
    generator = MaskGenerator(max_cells=7, num_beams=8)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        mask, _, _ = generator.generate(torch.from_numpy(valid), mode, ratio)
    return mask.numpy()


def nr_prediction(model, arrays, mask):
    # Remove every hidden value before passing the report to the feature builder.
    values, *context = arrays
    masked = values.copy()
    masked[mask] = 0
    return model.predict_batch_numpy(masked, *context, mask)


def run(data, args, run_id):
    from common import (content_id, demo_header, flattened, nr_tensors, power_metrics,
                        save_csv, save_demo, save_json, spatial_split)
    if args.xgb_trees < 1 or any(not 0 < r < 1 for r in args.mask_ratios):
        raise ValueError("Use positive tree counts and mask ratios in (0, 1)")
    if len(set(args.mask_ratios)) != len(args.mask_ratios):
        raise ValueError("Repeated mask ratios")
    arrays = nr_tensors(data, for_completion=True)
    valid = arrays[1]
    ids = np.flatnonzero(valid.any(axis=(1, 2)))
    train, test, split = spatial_split(data["xyz"][ids], seed=args.seed)
    train, test = ids[train], ids[test]
    rows = data["row_ids"]
    split.update(train_mr_row_ids=rows[train].tolist(), test_mr_row_ids=rows[test].tolist(),
                 mask_ratios=args.mask_ratios, mask_mode=args.mask_mode, xgb_trees=args.xgb_trees)
    split_id = content_id(split)
    out = args.output_dir / "completion"
    save_json(out / "split.json", {"split_id": split_id, **split})
    settings = xgb_defaults()
    settings.seed = args.seed
    settings.xgb_n_estimators = args.xgb_trees
    training = torch.utils.data.TensorDataset(*(torch.from_numpy(a[train]) for a in arrays))
    evaluation = tuple(a[test] for a in arrays)
    modes = ["cell_random", "beam_random"] if args.mask_mode == "both" else [args.mask_mode]
    metrics = {"train_rows": len(train), "test_rows": len(test), "trees": args.xgb_trees,
               "training_mask_ratio": settings.train_mask_ratio, "scores": {}}
    samples = [{"mr_row_id": int(rows[i]), "position_id": int(data["position_ids"][i]),
                "observed": flattened(data["cells"][i]), "beam_hidden": [], "cell_hidden": []}
               for i in test]
    for mode in modes:
        track = mode.split("_")[0]
        set_seed(args.seed)
        settings.mask_mode = mode
        model = train_one_epoch_xgb(create_loader(training, settings, shuffle=True), settings,
                                    mode, epoch=1, logger=logging.getLogger(__name__))
        folder = out / track
        folder.mkdir(parents=True, exist_ok=True)
        trained = []
        for b, regressor in model.models.items():
            if regressor is not None:
                regressor.save_model(folder / f"beam_{b}.ubj")
                trained.append(b)
        save_json(folder / "model.json", {"trained_beams": trained, "split_id": split_id})
        metrics["scores"][track] = {}
        for ratio in args.mask_ratios:
            mask = nr_mask(evaluation[1], mode, ratio, args.seed)
            if not mask.any():
                raise ValueError(f"No eligible {mode} targets. Check serving and neighbor observations.")
            predictions = nr_prediction(model, evaluation, mask)
            truth = evaluation[0][..., 0]
            scores = power_metrics(truth[mask].astype(float), predictions[mask].astype(float))
            scores["rows"] = int(mask.any(axis=(1, 2)).sum())
            metrics["scores"][track][str(ratio)] = scores
            records = []
            for j, c, b in zip(*np.nonzero(mask)):
                i = test[j]
                pci = int(evaluation[2][j, c])
                y, pred = float(truth[j, c, b]), float(predictions[j, c, b])
                records.append((int(rows[i]), int(data["position_ids"][i]), int(c), pci, int(b), y, pred, pred-y))
                if ratio == args.mask_ratios[0]:
                    samples[j][track + "_hidden"].append([pci, int(b), y, pred])
            save_csv(folder / f"predictions_{ratio}.csv",
                     ["mr_row_id", "position_id", "cell_slot", "cell_pci", "beam",
                      "truth_dbm", "prediction_dbm", "error_db"], records)
    save_json(out / "metrics.json", metrics)
    method = "XGBoost per SSB beam"
    payload = demo_header(data, "completion", method, run_id, split_id, metrics, args.seed)
    payload.update(samples=samples, displayed_mask_ratio=args.mask_ratios[0])
    save_demo(args.demo_dir, "completion", payload)
    return {"task_id": "completion", "method": method, "split_id": split_id, "metrics": metrics}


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
        run_nr("completion", run)
    else:
        gzs_main()


if __name__ == "__main__":
    main()
