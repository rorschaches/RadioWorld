"""Check the four task outputs, including angular spectra and Round 2 predictions."""
import csv
import gzip
import json
import math
import numpy as np
from common import parser, load_data, save_json, content_id
from channel_modeling.measurements import load_pair, input_hashes, GRID_M, FLOOR_DBM
from channel_modeling.wnomp import fit_aps
from completion_baseline import baseline_xgb_gzs as xgb
from localization_baseline import baseline_knn_loc as wknn


def check_close(actual,expected,atol=1e-9):
    if not np.allclose(actual,expected,rtol=0,atol=atol):
        raise AssertionError(f"Mismatch: {actual} != {expected}")


def independent_power(records,metric):
    delta=np.array([float(r["prediction_dbm"])-float(r["truth_dbm"]) for r in records])
    assert len(delta)==metric["targets"]
    check_close(np.mean(abs(delta)),metric["mae_db"])
    check_close(np.sqrt(np.dot(delta,delta)/len(delta)),metric["rmse_db"])


def read_csv(path):
    with path.open(newline="",encoding="utf-8") as f:return list(csv.DictReader(f))


def verify_channel(args, task, audit):
    before, after = load_pair(args.before_cell_dir or args.data_dir, args.after_cell_dir)
    out = args.output_dir / "channel_modeling"
    hashes = input_hashes(before, after)
    assert hashes == audit["input_hashes"] == json.loads((out / "inputs.json").read_bytes())
    assert content_id(hashes) == task["split_id"]
    metrics = task["metrics"]
    assert metrics == json.loads((out / "metrics.json").read_bytes())
    assert metrics["pci"] == before.pci and metrics["cell_id"] == before.cell_id
    assert metrics["frame"] == before.frame == audit["frame"]
    assert metrics["grid_size_m"] == GRID_M and metrics["before_grids"] == len(before.grids)

    spectra = {}
    for row in read_csv(out / "aps.csv"):
        grid = int(row["grid_x"]), int(row["grid_y"])
        beta, alpha = int(row["beta_index"]), int(row["alpha_index"])
        weight = float(row["power_mw"])
        assert 0 <= beta < 91 and 0 <= alpha < 72 and math.isfinite(weight) and weight > 0
        spectrum = spectra.setdefault(grid, {})
        index = beta * 72 + alpha
        assert index not in spectrum
        spectrum[index] = weight
    assert spectra.keys() == before.grids.keys()
    for grid, spectrum in spectra.items():
        # Refit from Round 1 alone, including grids absent from Round 2.
        indices, weights = fit_aps(before.response, before.grids[grid])
        assert len(spectrum) <= np.isfinite(before.grids[grid]).sum()
        assert sorted(spectrum) == indices.tolist()
        np.testing.assert_allclose([spectrum[i] for i in indices], weights, rtol=1e-8, atol=0)

    records = read_csv(out / "predictions.csv")
    if after is None:
        assert not records and metrics["targets"] == 0 and metrics["evaluation"] == "APS only"
        assert not {"mae_db", "rmse_db", "bias_db"} & metrics.keys()
        return

    # Reproject the exported sparse APS using an independent circular shift.
    shift = np.rint(after.angles / [5, 2]) - np.rint(before.angles / [5, 2])
    response = np.roll(after.response, shift.astype(int), axis=(2, 1))
    matched = spectra.keys() & after.grids.keys()
    assert metrics["after_grids"] == len(after.grids) and metrics["matched_grids"] == len(matched)
    assert metrics["evaluation"] == "Round 2 RSRP"
    check_close(metrics["before_angles_deg"], before.angles)
    check_close(metrics["after_angles_deg"], after.angles)
    expected = {(grid, b) for grid in matched for b in np.flatnonzero(np.isfinite(after.grids[grid]))}
    for row in records:
        grid = int(row["grid_x"]), int(row["grid_y"])
        beam = int(row["beam"])
        expected.remove((grid, beam))
        power = math.fsum(response[beam].flat[i] * w for i, w in spectra[grid].items())
        estimate = 10 * math.log10(max(power, 10 ** (FLOOR_DBM / 10)))
        truth = 10 * math.log10(after.grids[grid][beam])
        check_close([float(row[k]) for k in ("truth_dbm", "prediction_dbm", "error_db")],
                    [truth, estimate, estimate - truth])
    assert not expected
    independent_power(records, metrics)
    check_close(np.mean([float(r["error_db"]) for r in records]), metrics["bias_db"])



def verify_map(args, data, summary, audit):
    from common import number, sha256
    from map_baseline.radiomap import configuration, geometry
    from map_baseline.RadSplatter.train_radsplatter import DGS_Runner, setup_device

    task = summary["tasks"]["map"]
    out = args.output_dir / "map"
    prepared = out / "data"
    meta = json.loads((prepared / "meta.json").read_bytes())
    metrics = json.loads((out / "metrics.json").read_bytes())
    split = json.loads((out / "split.json").read_bytes())
    assert task["method"] == "RadSplatter" and task["metrics"] == metrics
    assert split.pop("split_id") == task["split_id"] == content_id(split)
    assert split["seed"] == summary["seed"] == meta["seed"]
    assert split["block_m"] == meta["block_m"] == 20
    assert split["coord_round_m"] == meta["coord_round"] == 0.5
    assert meta["points_source"] == audit["geometry"] == metrics["geometry"]
    las = geometry(args)
    assert ("las" if las else "training_positions") == audit["geometry"]
    assert (sha256(las) if las else None) == audit["las_sha256"]

    # Independently reconstruct positions and finite beam means from the raw local XYZ reports.
    groups = {}
    for row, point in zip(data["rows"], data["xyz"]):
        values = [number(row.get(f"SSB Beam {b} RSRP(dBm)")) for b in range(8)]
        if not any(math.isfinite(v) for v in values[:7]):
            continue
        key = tuple(round(v / meta["coord_round"]) for v in point)
        groups.setdefault(key, []).append((*point, *values))
    def mean_finite(column):
        values = [v for v in column if math.isfinite(v)]
        return math.fsum(values) / len(values) if values else float("nan")

    grouped = np.array([[mean_finite(col) for col in zip(*groups[k])] for k in sorted(groups)])
    ep = data["catalogue"][meta["pci"]]
    antenna = [float(ep["x"]), float(ep["y"]), float(ep["z"]) + float(ep["antenna_height_m"])]
    check_close(meta["bs_xyz_m"], antenna)
    xyz = np.load(prepared / "location.npy", allow_pickle=False)
    labels = np.load(prepared / "RSRP_data.npy", allow_pickle=False)
    check_close(xyz, (grouped[:, :3] - antenna).astype(np.float32), atol=1e-4)
    np.testing.assert_allclose(labels, grouped[:, 3:], atol=1e-5, rtol=0, equal_nan=True)
    assert meta["n_beams_eval"] == 7 and meta["n_samples"] == len(groups)

    all_ids, blocks = set(), set()
    for kind in ("train", "val", "test"):
        ids = split[kind + "_position_ids"]
        assert len(ids) == len(set(ids)) == meta["n_" + kind] > 0
        assert not all_ids.intersection(ids)
        all_ids.update(ids)
        saved = np.loadtxt(prepared / (kind + "_index.txt"), dtype=int, ndmin=1)
        assert (saved - 1).tolist() == ids
        current = set(map(tuple, np.floor(xyz[ids, :2] / meta["block_m"])))
        assert not current.intersection(blocks)
        blocks.update(current)
        assert meta[kind + "_targets"] == np.isfinite(labels[ids, :7]).sum()
    assert all_ids == set(range(len(xyz)))
    test_ids = split["test_position_ids"]
    assert len(test_ids) == metrics["query_positions"]
    assert len(split["train_position_ids"]) == metrics["train_positions"]
    assert len(split["val_position_ids"]) == metrics["validation_positions"]

    selection = json.loads((out / "validation_selection.json").read_bytes())
    assert selection["method"] == task["method"]
    assert selection["test_labels_used_for_selection"] is False
    assert selection["iterations"] == task["iterations"] == audit["iterations"]
    assert selection["criterion"] == "minimum validation MAE"
    assert selection["checkpoint_sha256"] == sha256(out / "model" / "ckpts_radsplatter" / "best.pth")
    validation = json.loads((out / "model" / "validation_metrics.json").read_bytes())
    assert selection["validation"] == validation and validation["split"] == "validation"
    assert validation["targets"] == meta["val_targets"]
    assert 1 <= validation["step"] == metrics["best_step"] <= task["iterations"]
    config = configuration(out, meta["seed"], task["iterations"])
    device = setup_device(meta["seed"], audit["gpu"] if task["device"].startswith("cuda") else -1)
    evaluator = DGS_Runner("test", device, **config)
    assert evaluator.data_id == selection["data_id"] and evaluator.step == validation["step"]
    check_close(evaluator.best, validation["mae_db"])
    predictions = np.vstack([evaluator.predict(x).cpu().numpy() for x, _ in evaluator.eval_iter])
    records = read_csv(out / "predictions.csv")
    independent_power(records, metrics)
    scores = json.loads((out / "model" / "test_metrics.json").read_bytes())
    assert scores["split"] == "test" and scores["step"] == evaluator.step
    for field in ("targets", "mae_db", "rmse_db"):
        check_close(scores[field], metrics[field])
    valid = np.isfinite(labels[test_ids, :7])
    expected = [(test_ids[i], int(b)) for i, b in zip(*np.nonzero(valid))]
    assert [(int(r["position_id"]), int(r["beam"])) for r in records] == expected
    check_close([float(r["truth_dbm"]) for r in records], labels[test_ids, :7][valid])
    check_close([float(r["prediction_dbm"]) for r in records], predictions[valid], atol=1e-3)
    check_close([float(r["error_db"]) for r in records],
                [float(r["prediction_dbm"]) - float(r["truth_dbm"]) for r in records])
    assert set(metrics["per_beam"]) == {r["beam"] for r in records}
    for beam, stats in metrics["per_beam"].items():
        independent_power([r for r in records if r["beam"] == beam], stats)
    return len(test_ids)


def verified_split(args, task, name):
    out = args.output_dir / name
    assert task["metrics"] == json.loads((out / "metrics.json").read_bytes())
    split = json.loads((out / "split.json").read_bytes())
    assert split.pop("split_id") == task["split_id"] == content_id(split)
    return split


def verify_completion(args, task, data, payload):
    from common import nr_tensors, spatial_split
    split = verified_split(args, task, "completion")
    metrics = task["metrics"]
    tensors = nr_tensors(data, for_completion=True)
    eligible = np.flatnonzero(tensors[1].any(axis=(1, 2)))
    a, b, _ = spatial_split(data["xyz"][eligible], seed=split["seed"])
    train, test = eligible[a], eligible[b]
    rows = data["row_ids"]
    assert rows[train].tolist() == split["train_mr_row_ids"]
    assert rows[test].tolist() == split["test_mr_row_ids"]
    assert len(train) == metrics["train_rows"] and len(test) == metrics["test_rows"]
    assert [s["mr_row_id"] for s in payload["samples"]] == rows[test].tolist()
    train_blocks = set(map(tuple, np.floor(data["xyz"][train, :2] / split["block_m"])))
    test_blocks = set(map(tuple, np.floor(data["xyz"][test, :2] / split["block_m"])))
    assert not train_blocks.intersection(test_blocks)
    arrays = tuple(t[test] for t in tensors)
    values, valid, pcis = arrays[:3]
    modes = ["cell", "beam"] if split["mask_mode"] == "both" else [split["mask_mode"].split("_")[0]]
    assert set(metrics["scores"]) == set(modes)
    for track in modes:
        folder = args.output_dir / "completion" / track
        info = json.loads((folder / "model.json").read_bytes())
        assert info["split_id"] == task["split_id"]
        model = xgb.XGBContextPublicImputer(max_cells=7, num_beams=8)
        for index in info["trained_beams"]:
            regressor = xgb.XGBRegressor(n_jobs=4)
            regressor.load_model(folder / f"beam_{index}.ubj")
            model.models[index] = regressor
        for ratio in split["mask_ratios"]:
            mask = xgb.nr_mask(valid, track + "_random", ratio, split["seed"])
            assert not (mask & ~valid).any()
            assert (~mask & valid).any(axis=(1, 2)).all()
            if track == "cell":
                assert np.array_equal(mask, valid & mask.any(axis=2, keepdims=True))
            # Reload the trained models and change every withheld signal before inference.
            changed = values.copy()
            changed[mask] = 999.0
            estimates = model.predict_batch_numpy(changed, *arrays[1:], mask)
            records = read_csv(folder / f"predictions_{ratio}.csv")
            score = metrics["scores"][track][str(ratio)]
            independent_power(records, score)
            assert score["rows"] == mask.any(axis=(1, 2)).sum()
            assert len(records) == mask.sum()
            hidden = [[] for _ in test]
            for row, (j, c, n) in zip(records, np.argwhere(mask)):
                i = test[j]
                pci = int(pcis[j, c])
                assert int(row["cell_pci"]) == pci and int(row["cell_slot"]) == c
                assert int(row["mr_row_id"]) == rows[i] and int(row["beam"]) == n
                assert int(row["position_id"]) == data["position_ids"][i]
                truth, prediction = float(row["truth_dbm"]), float(row["prediction_dbm"])
                assert truth == float(np.float32(data["cells"][i][pci][int(n)]))
                assert abs(prediction - estimates[j, c, n]) < 1e-5
                assert abs(float(row["error_db"]) - (prediction - truth)) < 1e-8
                hidden[j].append([pci, int(n), truth, prediction])
            if ratio == payload["displayed_mask_ratio"]:
                assert hidden == [s[track + "_hidden"] for s in payload["samples"]]


def verify_localization(args, task, data, payload):
    import random
    split = verified_split(args, task, "localization")
    metrics = task["metrics"]
    features, eligible = wknn.nr_features(data)
    order = eligible.tolist()
    random.Random(split["seed"]).shuffle(order)
    n = max(1, int(len(order) * 0.1))
    ref, query = np.asarray(order[:n]), np.asarray(order[n:])
    rows = data["row_ids"]
    assert rows[ref].tolist() == split["reference_mr_row_ids"]
    assert rows[query].tolist() == split["query_mr_row_ids"]
    assert not set(ref).intersection(query)
    assert n == metrics["reference_rows"] and len(query) == metrics["queries"]
    altered = dict(data, xyz=data["xyz"].copy(), rows=list(data["rows"]))
    altered["xyz"][query] = 999999
    for i in query:
        altered["rows"][i] = dict(data["rows"][i], X="0", Y="0", Z="0", Longitude="0", Latitude="0")
    test_features, _ = wknn.nr_features(altered)
    np.testing.assert_array_equal(features, test_features)
    xy = data["xyz"][:, :2]
    origin = xy[ref].mean(axis=0)
    predicted, neighbors, _, distances = wknn.nr_predict(test_features, xy[ref] - origin, ref, query)
    pred = predicted.astype(np.float64) + origin
    check_close(pred, [s["pred_xy"] for s in payload["samples"]])
    out = args.output_dir / "localization"
    saved = json.loads((out / "neighbors.json").read_bytes())
    assert [r["reference_mr_row_ids"] for r in saved] == rows[ref[neighbors]].tolist()
    assert [r["mr_row_id"] for r in saved] == rows[query].tolist()
    check_close([r["distances"] for r in saved], distances)
    weights = 1 / (distances.astype(float) + 1e-6)
    weights /= weights.sum(axis=1, keepdims=True)
    check_close([r["weights"] for r in saved], weights, 1e-6)
    check_close((xy[ref[neighbors]] * weights[:, :, None]).sum(axis=1), pred, 1e-3)
    records = read_csv(out / "predictions.csv")
    assert [int(r["mr_row_id"]) for r in records] == rows[query].tolist()
    check_close([[float(r["prediction_x_m"]), float(r["prediction_y_m"])] for r in records], pred)
    check_close([[float(r["truth_x_m"]), float(r["truth_y_m"])] for r in records], xy[query])
    errors = np.hypot(*(pred - xy[query]).T)
    check_close([float(r["error_m"]) for r in records], errors)
    check_close([errors.mean(), np.sqrt(np.mean(errors**2))], [metrics["mean_le_m"], metrics["rmse_le_m"]])
    check_close(np.percentile(errors, [50, 67, 90, 95]),
                [metrics[k + "_le_m"] for k in ("median", "p67", "p90", "p95")])


def main():
    if not __debug__:
        raise RuntimeError("Run verification without Python optimization flags")
    args=parser(__doc__, channel=True).parse_args()
    data=load_data(args.data_dir)
    summary=json.loads((args.output_dir/"summary.json").read_bytes())
    audit=json.loads((args.output_dir/"data_audit.json").read_bytes())
    assert audit["input_hashes"]==data["input_hashes"]
    assert audit["skipped_xyz_row_ids"]==data["skipped_xyz"]
    assert audit["mr_rows"]==len(data["rows"])
    assert set(summary["tasks"]) == {"completion", "localization", "map", "channel_modeling"}
    channel = summary["tasks"]["channel_modeling"]
    verify_channel(args, channel, audit["channel_modeling"])
    demo={}
    for task in ("completion","localization"):
        path=args.demo_dir/f"{task}.json"
        raw=path.read_bytes()
        assert gzip.decompress(path.with_suffix(".json.gz").read_bytes())==raw
        demo[task]=json.loads(raw)
        assert demo[task]["metrics"] == summary["tasks"][task]["metrics"]
        assert demo[task]["source_mr_sha256"]==data["source_mr_sha256"]
        assert demo[task]["run_id"]==summary["run_id"]
        assert demo[task]["evaluation_only"] is True
        check_close(demo[task]["positions"],data["positions"])
    c, loc = demo["completion"], demo["localization"]
    verify_completion(args, summary["tasks"]["completion"], data, c)
    verify_localization(args, summary["tasks"]["localization"], data, loc)
    map_count = verify_map(args, data, summary, audit["map"])
    report={"passed":True,"run_id":summary["run_id"],"checks":["compressed payload equivalence","source hashes and common stable position IDs",
            "independent saved-prediction metric recomputation","XGBoost masks, spatial split and saved models with hidden signals perturbed",
            "10% reference rows and independent inverse-distance coordinate aggregation",
            "query label changes leave localization fingerprints and predictions unchanged",
            "RadSplatter validation checkpoint and disjoint train, validation and test blocks",
            "finite dBm means rebuilt from raw MR and checkpoint predictions matched to all measured test pairs",
            "nonnegative sparse APS refitted from Round 1 only",
            "Round 2 antenna projection and metrics" if channel["metrics"]["targets"] else "single round has no test scores"],
            "completion_samples":len(c["samples"]),"localization_samples":len(loc["samples"]),"map_samples":map_count,
            "channel_grids":channel["metrics"]["before_grids"],"channel_targets":channel["metrics"]["targets"]}
    save_json(args.output_dir/"verification.json",report)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=="__main__":main()
