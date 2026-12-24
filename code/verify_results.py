"""Check the four task outputs, including angular spectra and Round 2 predictions."""
import csv
import gzip
import json
import math
import numpy as np
from common import parser, load_data, save_json, content_id
from channel_modeling.measurements import load_pair, input_hashes, GRID_M, FLOOR_DBM
from channel_modeling.wnomp import fit_aps
from completion_baseline import rsrp_completion_mean_baseline as mean
from localization_baseline import rsrp_localization_wknn_baseline as wknn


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
    c=demo["completion"]
    assert len(c["samples"])==len(data["rows"])
    for track in ("beam","cell"):
        records=read_csv(args.output_dir/"completion"/f"{track}_predictions.csv")
        independent_power(records,c["metrics"][track])
    for index,sample in enumerate(c["samples"]):
        observed={(c,b):v for c,b,v in sample["observed"]}
        assert sample["mr_row_id"]==int(data["row_ids"][index])
        assert sample["position_id"]==int(data["position_ids"][index])
        assert observed=={(pci,b):v for pci,beams in data["cells"][index].items() for b,v in beams.items()}
        bh=sample["beam_hidden"]
        if bh:
            cell,beam,truth,pred=bh[0]
            assert (cell,beam) in observed
            visible=[v for (c,b),v in observed.items() if c==cell and b!=beam]
            check_close(sum(visible)/len(visible),pred)
            check_close(observed[(cell,beam)],truth)
        ch=sample["cell_hidden"]
        if ch:
            cell=ch[0][0]
            visible=[v for (c,b),v in observed.items() if c!=cell]
            for pci,b,truth,pred in ch:
                assert pci==cell
                check_close(sum(visible)/len(visible),pred)
                check_close(observed[(pci,b)],truth)
    loc=demo["localization"]
    loc_split=json.loads((args.output_dir/"localization"/"split.json").read_text())
    config_features=wknn.build_config_features(data["catalogue"])
    # Keep the recorded split fixed, then alter only withheld query position labels.
    # Configuration coordinates remain unchanged: they describe cells, not query UEs.
    perturbed_query_features=[]
    original_query_features=[]
    def indices_for(source_ids):
        indices = np.searchsorted(data["row_ids"],source_ids)
        assert np.array_equal(data["row_ids"][indices],source_ids)
        return indices

    assert [s["mr_row_id"] for s in loc["samples"]] == loc_split["query_mr_row_ids"]
    for index in indices_for(loc_split["query_mr_row_ids"]):
        row=data["rows"][index]
        changed=dict(row)
        for key,value in {"X":"987654321","Y":"-987654321","Z":"123456789",
                          "Longitude":"-123.5","Latitude":"80.25","Height":"8888"}.items():
            changed[key]=value
        before=wknn.fingerprint_features(row,config_features,ep_weight=.25)
        after=wknn.fingerprint_features(changed,config_features,ep_weight=.25)
        assert before==after
        assert mean.extract_cells(row)==mean.extract_cells(changed)
        original_query_features.append(before);perturbed_query_features.append(after)
    from sklearn.feature_extraction import DictVectorizer
    from localization_baseline.localization import predict
    reference_ids=indices_for(loc_split["reference_mr_row_ids"])
    vec=DictVectorizer(sparse=True)
    ref_vectors=vec.fit_transform(wknn.fingerprint_features(data["rows"][i],config_features,.25) for i in reference_ids)
    original_vectors=vec.transform(original_query_features)
    perturbed_vectors=vec.transform(perturbed_query_features)
    assert (original_vectors != perturbed_vectors).nnz==0
    predicted_after,_,_,_=predict(ref_vectors,data["xyz"][reference_ids,:2],perturbed_vectors,k=5)
    check_close(predicted_after,[s["pred_xy"] for s in loc["samples"]])
    records=read_csv(args.output_dir/"localization"/"predictions.csv")
    errors=np.array([math.hypot(float(r["prediction_x_m"])-float(r["truth_x_m"]),float(r["prediction_y_m"])-float(r["truth_y_m"])) for r in records])
    check_close(errors.mean(),loc["metrics"]["mean_le_m"])
    check_close(np.sqrt(np.mean(errors**2)),loc["metrics"]["rmse_le_m"])
    check_close(np.percentile(errors,[50,90]),[loc["metrics"]["median_le_m"],loc["metrics"]["p90_le_m"]])
    positions=np.array(loc["positions"])
    refids=set(loc["reference_position_ids"])
    for sample in loc["samples"]:
        assert sample["position_id"] not in refids
        assert set(sample["reference_position_ids"]).issubset(refids)
        w=np.array(sample["weights"])
        check_close(w.sum(),1.)
        check_close(w@positions[sample["reference_position_ids"],:2],sample["pred_xy"])
        check_close(positions[sample["position_id"],:2],sample["truth_xy"])
    def blocks(ids):
        return set(map(tuple, np.floor(positions[ids, :2] / 20)))
    assert not blocks(loc_split["reference_position_ids"]) & blocks(loc_split["query_position_ids"])
    map_count = verify_map(args, data, summary, audit["map"])
    report={"passed":True,"run_id":summary["run_id"],"checks":["compressed payload equivalence","source hashes and common stable position IDs",
            "independent saved-prediction metric recomputation","all completion targets originally measured and predictions use only visible RSRP",
            "WKNN predictions equal weighted reference coordinates","localization and map test/reference block separation",
            f"query-position-label perturbation leaves completion inputs, WKNN features and all {len(loc['samples'])} location predictions unchanged",
            "RadSplatter validation checkpoint and disjoint train, validation and test blocks",
            "finite dBm means rebuilt from raw MR and checkpoint predictions matched to all measured test pairs",
            "nonnegative sparse APS refitted from Round 1 only",
            "Round 2 antenna projection and metrics" if channel["metrics"]["targets"] else "single round has no test scores"],
            "completion_samples":len(c["samples"]),"localization_samples":len(loc["samples"]),"map_samples":map_count,
            "channel_grids":channel["metrics"]["before_grids"],"channel_targets":channel["metrics"]["targets"]}
    save_json(args.output_dir/"verification.json",report)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=="__main__":main()
