"""Train RadSplatter with validation-only checkpoint selection, or score a saved model."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

if __package__:
    from .datasets import RSRP_dataset
    from .gaussian_model_radsplatter import GaussModel
    from .gaussian_render_radsplatter import GaussRenderer
else:
    from datasets import RSRP_dataset
    from gaussian_model_radsplatter import GaussModel
    from gaussian_render_radsplatter import GaussRenderer


def normalizer(labels):
    """Map typical training dBm values to positive power, independently per beam."""
    valid = torch.isfinite(labels)
    count = valid.sum(0)
    if (count == 0).any():
        missing = torch.where(count == 0)[0].tolist()
        raise ValueError(f"No training observations for evaluated beams {missing}")
    offset = labels.masked_fill(~valid, torch.inf).amin(0) - 5.0
    scale = (labels.nanmean(0) - offset).clamp_min(10)
    return offset, scale


def smooth_loss(pred, truth, positions):
    valid = torch.isfinite(truth)
    if not valid.any():
        raise ValueError("Batch has no observed targets")
    loss = (pred[valid] - truth[valid]).square().mean()
    if len(pred) > 1:
        distances = torch.cdist(positions, positions)
        nearest = distances.fill_diagonal_(torch.inf).argmin(1)
        loss = loss + 0.2 * (pred - pred[nearest]).abs().sum(1).mean()
    return loss


def split_indices(paths, data, meta, locations):
    groups, seen, occupied = {}, set(), set()
    for split in ("train", "val", "test"):
        path = Path(paths.get(split + "_index_path", data / (split + "_index.txt")))
        ids = np.loadtxt(path, dtype=np.int64, ndmin=1) - 1
        if (ids.ndim != 1 or not len(ids) or ids.min() < 0 or ids.max() >= len(locations)
                or len(ids) != len(set(ids)) or seen.intersection(ids)):
            raise ValueError(f"Invalid or overlapping indices in {path}")
        blocks = set(map(tuple, np.floor(locations[ids, :2] / meta["block_m"])))
        if occupied.intersection(blocks):
            raise ValueError(f"Spatial block shared with another split in {path}")
        seen.update(ids)
        occupied.update(blocks)
        groups[split] = path
    if len(seen) != len(locations):
        raise ValueError("Splits must cover the prepared locations exactly once")
    return groups


class DGS_Runner:
    def __init__(self, mode, device, path, train, newtrain):
        self.device = device
        self.settings = train
        self.beams = int(path["eval_n_beams"])
        n_beams = int(path["n_beams"])
        data = Path(path["datadir"])
        meta = json.loads((data / "meta.json").read_text(encoding="utf-8"))
        if meta.get("format_version") != 2:
            raise ValueError("Re-run prepare_cuhksz_cell.py to preserve missing values and separate validation")
        if self.beams != meta["n_beams_eval"] or n_beams != meta["n_beams_data"]:
            raise ValueError("Beam settings differ from prepared metadata")
        world = float(meta["world_size"])
        locations = Path(path.get("location_path", data / "location.npy"))
        powers = Path(path.get("rsrp_path", data / "RSRP_data.npy"))
        points_file = Path(path.get("points_path", data / "points.txt"))
        xyz = np.load(locations, allow_pickle=False)
        groups = split_indices(path, data, meta, xyz)
        self.directory = Path(path["logdir"]) / path["expname"]
        self.ckpts = self.directory / "ckpts_radsplatter"
        if mode == "train":
            self.ckpts.mkdir(parents=True, exist_ok=True)
        self.best = float("inf")
        self.step = 0
        self.batch_size = int(train["batch_size"])
        if min(self.batch_size, int(train["total_iterations"]), int(train["val_freq"]),
               int(train["save_freq"]), int(train["report_freq"])) < 1:
            raise ValueError("Batch size, iterations and logging frequencies must be positive")

        def dataset(split):
            return RSRP_dataset(groups[split], world, powers, locations, n_beams)

        reference = dataset("train")
        validation = dataset("val")
        points = torch.as_tensor(np.loadtxt(points_file, ndmin=2), dtype=torch.float32) / world
        # Bind checkpoints to this geometry, split and development set, excluding test powers.
        digest = hashlib.sha256()
        for value in (xyz, points.numpy(), reference.nn_labels.numpy(), validation.nn_labels.numpy()):
            digest.update(value.tobytes())
        for file in groups.values():
            digest.update(file.read_bytes())
        digest.update(str((world, self.beams, tuple(path["beam_grid"]))).encode())
        self.data_id = digest.hexdigest()
        self.offset, self.scale = (v.to(device) for v in normalizer(reference.nn_labels[:, :self.beams]))
        self.train_iter = DataLoader(reference, batch_size=self.batch_size, shuffle=True)
        evaluation = validation if mode == "train" else dataset("test")
        self.eval_iter = DataLoader(evaluation, batch_size=self.batch_size, shuffle=False)
        self.mode = mode
        bs = torch.zeros(3, device=device)
        count = min(int(path.get("max_scatterers", 2000)), max(4, len(points) // 2))
        self.model = GaussModel(mode=mode, n_beams=n_beams).to(device)
        self.model.create_from_pcd(points.to(device), count, bs)
        self.renderer = GaussRenderer(bs, n_beams=n_beams, beam_grid=path["beam_grid"])
        self.optimizer = self.model.training_setup(newtrain)
        if mode == "test" or train["load_ckpt"]:
            self.restore("best" if mode == "test" else "last")

    def save(self, name):
        path = self.ckpts / (name + ".pth")
        tmp = path.with_suffix(".tmp")
        torch.save({"model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
                    "step": self.step, "degree": self.model.active_sh_degree, "best": self.best,
                    "offset": self.offset, "scale": self.scale, "data_id": self.data_id}, tmp)
        tmp.replace(path)

    def restore(self, name):
        path = self.ckpts / (name + ".pth")
        if not path.is_file():
            raise FileNotFoundError(f"No trained checkpoint at {path}. Run training first.")
        state = torch.load(path, map_location=self.device, weights_only=True)
        if state["data_id"] != self.data_id:
            raise ValueError("Checkpoint does not match prepared data, splits or beam configuration")
        self.model.load_state_dict(state["model"])
        if self.mode == "train":
            self.optimizer.load_state_dict(state["optimizer"])
        self.step = state["step"]
        self.best = state["best"]
        self.model.active_sh_degree = state["degree"]
        self.offset, self.scale = state["offset"], state["scale"]

    @torch.no_grad()
    def predict(self, locations):
        self.model.eval()
        output = self.renderer(self.model, locations.to(self.device), eval=True)[0]
        return output[:, :self.beams] * self.scale + self.offset

    def eval_network_rsrp(self, *, collect=False):
        batches = []
        total_abs = total_sq = count = 0
        for loc, label in self.eval_iter:
            prediction = self.predict(loc)
            if collect:
                batches.append(prediction.cpu().numpy())
            truth = label[:, :self.beams].to(self.device)
            mask = torch.isfinite(truth)
            error = prediction[mask].double() - truth[mask].double()
            if not torch.isfinite(error).all():
                raise FloatingPointError("Non-finite prediction")
            total_abs += error.abs().sum().item()
            total_sq += error.square().sum().item()
            count += error.numel()
        if count == 0:
            raise ValueError("No measured evaluation targets")
        result = {"split": "test" if self.mode == "test" else "validation", "step": self.step,
                  "targets": count, "mae_db": total_abs / count, "rmse_db": (total_sq / count) ** 0.5}
        print(json.dumps(result, allow_nan=False))
        if collect:
            return result, np.concatenate(batches)
        return result

    def train(self):
        limit = int(self.settings["total_iterations"])
        while self.step < limit:
            for loc, label in self.train_iter:
                self.model.train()
                positions = loc.to(self.device)
                target = (label[:, :self.beams].to(self.device) - self.offset) / self.scale
                self.optimizer.zero_grad(set_to_none=True)
                output, _, centres, bias, _, selection, _ = self.renderer(self.model, positions)
                loss = 15 * smooth_loss(output[:, :self.beams], target, positions)
                loss = loss + 0.03 * centres.norm(dim=1).mean() + 0.01 * bias.norm()
                loss = loss + 17 * (selection.amax(1) - 1).norm()
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss at step {self.step}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 10, error_if_nonfinite=True)
                self.optimizer.step()
                self.step += 1
                if self.step % 500 == 0:
                    self.model.oneupSHdegree()
                if self.step % self.settings["report_freq"] == 0 or self.step == limit:
                    print(f"Step {self.step}/{limit}, training loss {loss.item():.6f}")
                if self.step % self.settings["val_freq"] == 0 or self.step == limit:
                    metrics = self.eval_network_rsrp()
                    if metrics["mae_db"] < self.best:
                        self.best = metrics["mae_db"]
                        self.save("best")
                        self.write_metrics(metrics)
                if self.step % self.settings["save_freq"] == 0 or self.step == limit:
                    self.save("last")
                if self.step >= limit:
                    break

    def write_metrics(self, result):
        path = self.directory / (result["split"] + "_metrics.json")
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def setup_device(seed, gpu):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if gpu >= 0 and torch.cuda.is_available():
        torch.cuda.set_device(gpu)
        device = torch.device("cuda", gpu)
    else:
        device = torch.device("cpu")
    print(f"Device: {device}")
    return device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("radsplatter_setting.yml"))
    parser.add_argument("--gpu", type=int, default=0, help="CUDA index, or -1 for CPU")
    parser.add_argument("--mode", choices=["train", "test"], default="train")
    parser.add_argument("--datadir", type=Path)
    parser.add_argument("--logdir", type=Path)
    parser.add_argument("--expname")
    parser.add_argument("--iterations", type=int)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8-sig"))
    for key in ("datadir", "logdir", "expname"):
        if getattr(args, key) is not None:
            config["path"][key] = getattr(args, key)
    if args.iterations is not None:
        config["train"]["total_iterations"] = args.iterations
    device = setup_device(int(config["train"]["seed"]), args.gpu)
    runner = DGS_Runner(args.mode, device, **config)
    if args.mode == "train":
        runner.train()
    else:
        runner.write_metrics(runner.eval_network_rsrp())


if __name__ == "__main__":
    main()
