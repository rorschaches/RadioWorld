"""Original mean baseline, unchanged sampling order, with per-target exports."""
# Direct execution from a task directory uses the shared runner in code/.
if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import random
from completion_baseline import rsrp_completion_mean_baseline as module
from common import flattened, power_metrics, save_json, save_csv, save_demo, demo_header, content_id


def run(data, output_dir, demo_dir, seed, run_id):
    rng = random.Random(seed)
    samples, beam_records, cell_records, masks = [], [], [], []
    beam_rows = cell_rows = 0
    for index, cells in enumerate(data["cells"]):
        i = int(data["row_ids"][index])
        position_id = int(data["position_ids"][index])
        bh, ch = [], []
        eligible = [pci for pci, beams in cells.items() if len(beams) >= 2]
        if eligible:
            pci = rng.choice(eligible)
            beam = rng.choice(sorted(cells[pci]))
            truth, pred = module.beam_prediction(cells, pci, beam)
            bh.append([pci, beam, truth, pred])
            beam_records.append([i, position_id, pci, beam, truth, pred, pred-truth])
            beam_rows += 1
        if len(cells) >= 2:
            pci = rng.choice(sorted(cells))
            predictions = module.cell_prediction(cells, pci)
            if predictions:
                cell_rows += 1
                for beam, truth, pred in predictions:
                    ch.append([pci, beam, truth, pred])
                    cell_records.append([i, position_id, pci, beam, truth, pred, pred-truth])
        masks.append({"mr_row_id":i,"beam_hidden":[r[:2] for r in bh],"cell_hidden":[r[:2] for r in ch]})
        samples.append({"mr_row_id":i,"position_id":position_id,
                        "observed":flattened(cells),"beam_hidden":bh,"cell_hidden":ch})
    if not beam_records or not cell_records:
        raise ValueError("Both completion tracks need valid originally observed targets")
    metrics = {"rows":len(data["rows"]), "beam":{"rows":beam_rows,**power_metrics([r[4] for r in beam_records],[r[5] for r in beam_records])},
               "cell":{"rows":cell_rows,**power_metrics([r[4] for r in cell_records],[r[5] for r in cell_records])},
               "training":"none", "evaluation":"All eligible MRs; no fitted model or train/test generalization claim"}
    check = module.evaluate_rows(data["rows"], seed=seed)
    for track in ("beam","cell"):
        for key in ("rows","targets","mae_db","rmse_db"):
            if abs(metrics[track][key]-check[track][key]) > 1e-10:
                raise AssertionError(f"Original baseline mismatch: {track}/{key}")
    split = {"task":"completion", "seed":seed,"evaluation":"all eligible original MR rows",
             "mr_row_ids_zero_based":data["row_ids"].tolist(),"mask_hash":content_id(masks)}
    split_id = content_id(split)
    out = output_dir / "completion"
    save_json(out/"metrics.json",metrics);save_json(out/"masks.json",masks)
    save_json(out/"split.json",{"split_id":split_id,**split})
    save_json(out/"original_equivalence.json",{"passed":True,"original_metrics":check,"comparison_atol":1e-10})
    fields=["mr_row_id","position_id","cell_pci","beam","truth_dbm","prediction_dbm","error_db"]
    save_csv(out/"beam_predictions.csv",fields,beam_records)
    save_csv(out/"cell_predictions.csv",fields,cell_records)
    payload=demo_header(data,"completion","Original same-cell / other-cell mean (dBm)",run_id,split_id,metrics,seed)
    payload["samples"]=samples
    save_demo(demo_dir,"completion",payload)
    return {"task_id":"completion","method":payload["method"],"split_id":split_id,"metrics":metrics,
            "original_difference":"Same algorithm, RNG order, seed and all-row scope; added stable IDs and exports only"}


if __name__ == "__main__":
    from run_all import main
    main("completion")
