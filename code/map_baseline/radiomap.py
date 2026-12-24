"""Train and evaluate RadSplatter on a single NR serving cell."""
from pathlib import Path
import json

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import yaml

from common import content_id, parser, power_metrics, save_csv, save_json, sha256
from map_baseline.RadSplatter.prepare_cuhksz_cell import prepare
from map_baseline.RadSplatter.train_radsplatter import DGS_Runner, setup_device


def geometry(args):
    path = args.map_las or args.data_dir / (args.data_dir.name + ".las")
    if args.map_las is not None and not path.is_file():
        raise FileNotFoundError(path)
    return path if path.is_file() else None


def configuration(out, seed, iterations):
    settings = Path(__file__).parent / "RadSplatter" / "radsplatter_setting.yml"
    config = yaml.safe_load(settings.read_text(encoding="utf-8-sig"))
    config["path"].update(datadir=out / "data", logdir=out, expname="model")
    config["train"].update(seed=seed, total_iterations=iterations, load_ckpt=False)
    return config


def run(args):
    if args.map_iterations < 1:
        raise ValueError("--map-iterations must be positive")
    out = args.output_dir / "map"
    prepared = out / "data"
    config = configuration(out, args.seed, args.map_iterations)
    meta = prepare(args.data_dir, prepared, seed=args.seed, n_points=args.map_points, las=geometry(args))
    device = setup_device(args.seed, args.map_gpu)
    trainer = DGS_Runner("train", device, **config)
    trainer.train()
    del trainer
    # A new instance loads the checkpoint selected on validation data.
    evaluator = DGS_Runner("test", device, **config)
    scores, estimates = evaluator.eval_network_rsrp(collect=True)
    evaluator.write_metrics(scores)
    dataset = evaluator.eval_iter.dataset
    indices = dataset.dataset_index
    truth = dataset.nn_labels.numpy()[:, :evaluator.beams].astype(np.float64)
    estimates = estimates.astype(np.float64)
    valid = np.isfinite(truth)
    per_beam = {}
    for beam in range(evaluator.beams):
        keep = valid[:, beam]
        if keep.any():
            per_beam[str(beam)] = power_metrics(truth[keep, beam], estimates[keep, beam])

    split = {"seed": args.seed, "block_m": meta["block_m"], "coord_round_m": meta["coord_round"],
             "position_id_definition": "Zero-based row of data/location.npy, relative to the serving antenna",
             "aggregation": "Mean of finite dBm measurements per beam in each quantized XYZ bin"}
    for group in ("train", "val", "test"):
        ids = np.loadtxt(prepared / f"{group}_index.txt", dtype=np.int64, ndmin=1) - 1
        split[group + "_position_ids"] = ids.tolist()
    split_id = content_id(split)
    validation = json.loads((evaluator.directory / "validation_metrics.json").read_bytes())
    if validation["step"] != evaluator.step or validation["mae_db"] != evaluator.best:
        raise ValueError("Checkpoint and validation record disagree")
    selection = {"method": "RadSplatter", "criterion": "minimum validation MAE",
                 "test_labels_used_for_selection": False, "validation": validation,
                 "iterations": args.map_iterations, "data_id": evaluator.data_id,
                 "checkpoint_sha256": sha256(evaluator.ckpts / "best.pth")}
    metrics = {**power_metrics(truth[valid], estimates[valid]), "per_beam": per_beam,
               "train_positions": meta["n_train"], "validation_positions": meta["n_val"],
               "query_positions": meta["n_test"], "geometry": meta["points_source"],
               "candidate_points": meta["n_points"], "scatterers": len(evaluator.model._T),
               "best_step": evaluator.step}
    save_json(out / "split.json", {"split_id": split_id, **split})
    save_json(out / "validation_selection.json", selection)
    save_json(out / "metrics.json", metrics)
    save_csv(out / "predictions.csv",
             ["position_id", "beam", "truth_dbm", "prediction_dbm", "error_db"],
             ((int(indices[i]), int(b), truth[i, b], estimates[i, b], estimates[i, b] - truth[i, b])
              for i, b in zip(*np.nonzero(valid))))
    return {"task_id": "map", "method": "RadSplatter", "device": str(device),
            "iterations": args.map_iterations, "split_id": split_id, "metrics": metrics}


def main():
    args = parser(__doc__, radio_map=True).parse_args()
    print(json.dumps(run(args), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
