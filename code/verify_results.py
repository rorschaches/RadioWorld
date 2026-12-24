"""Independently check saved metrics, masks, splits and browser result exports."""
import csv
import gzip
import json
import math
from pathlib import Path
import numpy as np
from common import parser, load_data, save_json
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


def main():
    args=parser(__doc__).parse_args()
    data=load_data(args.data_dir)
    summary=json.loads((args.output_dir/"summary.json").read_bytes())
    audit=json.loads((args.output_dir/"data_audit.json").read_bytes())
    assert audit["input_hashes"]==data["input_hashes"]
    assert audit["skipped_xyz_row_ids"]==data["skipped_xyz"]
    assert audit["mr_rows"]==len(data["rows"])
    demo={}
    for task in ("completion","localization","map"):
        path=args.demo_dir/f"{task}.json"
        raw=path.read_bytes()
        assert gzip.decompress(path.with_suffix(".json.gz").read_bytes())==raw
        demo[task]=json.loads(raw)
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
    mp=demo["map"]
    records=read_csv(args.output_dir/"map"/"predictions.csv")
    independent_power(records,mp["metrics"])
    for beam in mp["valid_beams"]:
        independent_power([r for r in records if int(r["beam"])==beam],mp["metrics"]["per_beam"][str(beam)])
    split=json.loads((args.output_dir/"map"/"split.json").read_text())
    dev=set(split["reference_position_ids"]);test=set(split["test_position_ids"])
    eligible=set(split["eligible_position_ids"])
    excluded=set(split["excluded_incomplete_position_ids"])
    assert not dev&test and dev|test==eligible and not eligible&excluded
    assert eligible|excluded==set(range(len(data["positions"])))
    pos=data["positions"]
    blocks=lambda ids:{tuple(np.floor(pos[i,:2]/20).astype(int)) for i in ids}
    assert not blocks(dev)&blocks(test)
    assert not blocks(loc_split["reference_position_ids"])&blocks(loc_split["query_position_ids"])
    refs=mp["references"]
    refp=np.array([pos[r["position_id"]] for r in refs]);refy=np.array([r["rsrp"] for r in refs])
    # Rebuild every published map label directly from MR using Python math.fsum.
    # This is separate from the NumPy accumulation used during generation.
    grouped={pid:{b:[] for b in mp["valid_beams"]} for pid in eligible}
    for row,pid in zip(data["rows"],data["position_ids"]):
        if int(pid) not in grouped:continue
        for b in mp["valid_beams"]:
            try:value=float(row.get(f"SSB Beam {b} RSRP(dBm)",""))
            except (TypeError,ValueError):continue
            if math.isfinite(value):grouped[int(pid)][b].append(10**(value/10))
    independent_labels={pid:[10*math.log10(math.fsum(beams[b])/len(beams[b])) for b in mp["valid_beams"]]
                        for pid,beams in grouped.items()}
    for r in refs:check_close(independent_labels[r["position_id"]],r["rsrp"],atol=1e-10)
    for s in mp["samples"]:check_close(independent_labels[s["position_id"]],s["truth"],atol=1e-10)
    selection=json.loads((args.output_dir/"map"/"validation_selection.json").read_text())
    assert selection["test_labels_used_for_selection"] is False
    assert selection["hyperparameter_selection_performed"] is False
    assert selection["selected_config"]==mp["metrics"]["selected_config"]
    # Independent distance-squared implementation, operating only on exported reference data.
    if selection["selected_config"]["method"]=="IDW":
        for s in mp["samples"]:
            squared=np.sum((refp-pos[s["position_id"]])**2,axis=1)
            n=np.argsort(squared,kind="stable")[:8]
            w=1/squared[n]
            check_close((refy[n]*w[:,None]).sum(axis=0)/w.sum(),s["prediction"])
    report={"passed":True,"run_id":summary["run_id"],"checks":["compressed payload equivalence","source hashes and common stable position IDs",
            "independent saved-prediction metric recomputation","all completion targets originally measured and predictions use only visible RSRP",
            "WKNN predictions equal weighted reference coordinates","localization and map test/reference block separation",
            f"query-position-label perturbation leaves completion inputs, WKNN features and all {len(loc['samples'])} location predictions unchanged",
            "map method and parameters fixed before this scene evaluation","all map labels independently aggregated from raw MR in linear power",
            "independent IDW reconstruction from exported references"],
            "completion_samples":len(c["samples"]),"localization_samples":len(loc["samples"]),"map_samples":len(mp["samples"])}
    save_json(args.output_dir/"verification.json",report)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=="__main__":main()
