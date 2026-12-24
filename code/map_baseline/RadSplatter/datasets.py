"""Load the prepared split without imputing missing radio measurements."""
import numpy as np
import torch
from torch.utils.data import Dataset


class RSRP_dataset(Dataset):
    def __init__(self, indexdir, scale_worldsize=1, rsrp_path="./data/675/RSRP_data.npy",
                 location_path="./data/675/location.npy", n_beams=8):
        super().__init__()
        locations = np.load(location_path, allow_pickle=False)
        powers = np.load(rsrp_path, allow_pickle=False)
        if locations.shape != (len(powers), 3) or powers.shape != (len(locations), n_beams):
            raise ValueError("Expected matching [N,3] and [N,n_beams] arrays")
        if not np.isfinite(locations).all() or not np.isfinite(scale_worldsize) or scale_worldsize <= 0:
            raise ValueError("Invalid coordinates or world scale")
        ids = np.loadtxt(indexdir, ndmin=1)
        if (ids.ndim != 1 or not ids.size or not np.isfinite(ids).all() or
                (ids != np.floor(ids)).any() or ids.min() < 1 or ids.max() > len(powers)
                or len(np.unique(ids)) != len(ids)):
            raise ValueError(f"Invalid or repeated 1-based indices in {indexdir}")
        self.dataset_index = ids.astype(np.int64) - 1
        self.nn_inputs = torch.from_numpy(locations[self.dataset_index]).float() / scale_worldsize
        self.nn_labels = torch.from_numpy(powers[self.dataset_index]).float()
        if torch.isinf(self.nn_labels).any():
            raise ValueError("Use NaN for missing values")

    def __len__(self):
        return len(self.dataset_index)

    def __getitem__(self, index):
        return self.nn_inputs[index], self.nn_labels[index]
