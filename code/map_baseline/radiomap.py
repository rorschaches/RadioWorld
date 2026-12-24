"""Fixed IDW spatial interpolation, independent of RadCloudSplat."""
# Direct execution from a task directory uses the shared runner in code/.
if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from common import spatial_split, aggregate_labels, nearest, power_metrics, save_json, save_csv, save_demo, demo_header, content_id


def idw(reference_xyz, reference_labels, query_xyz, k=8):
    """Predict using reference signals and query geometry only."""
    distances,indices=nearest(reference_xyz,query_xyz,k)
    prediction=[]
    for ds,idx in zip(distances,indices):
        exact=ds<=1e-12
        w=exact.astype(float) if exact.any() else 1/ds**2
        prediction.append(np.average(reference_labels[idx],axis=0,weights=w))
    return np.asarray(prediction)


def run(data, output_dir, demo_dir, seed, run_id):
    positions=data["positions"]
    beams=data["valid_beams"]
    eligible=data["map_eligible_position_ids"]
    reference_indices,test_indices,outer=spatial_split(positions[eligible],seed=seed)
    dev,test=eligible[reference_indices],eligible[test_indices]
    chosen={"method":"IDW","k":8,"distance_power":2}
    selection={"selection_rule":"Method and parameters fixed before evaluating this scene. No data-driven method selection.",
               "outer_test_seed":seed,"block_m":20,"reference_positions":len(dev),
               "locked_test_positions":len(test),"test_labels_used_for_selection":False,
               "hyperparameter_selection_performed":False,"selected_config":chosen}
    out=output_dir/"map"
    save_json(out/"validation_selection.json",selection)
    selection_id=content_id(selection)
    # Only reference labels are aggregated before inference. Withheld targets are
    # aggregated afterwards and used solely for scoring and visual comparison.
    dev_y=aggregate_labels(data,dev,beams)
    prediction=idw(positions[dev],dev_y,positions[test],k=8)
    test_y=aggregate_labels(data,test,beams)
    if not np.isfinite(dev_y).all() or not np.isfinite(test_y).all():
        raise ValueError("Map-eligible positions must have each target beam")
    metrics={**power_metrics(test_y,prediction),"reference_positions":len(dev),"query_positions":len(test),
             "raw_rows":len(data["rows"]),"unique_positions":len(positions),"eligible_positions":len(eligible),
             "excluded_incomplete_positions":len(data["map_excluded_position_ids"]),"valid_beams":beams,
             "per_beam":{str(b):power_metrics(test_y[:,j],prediction[:,j]) for j,b in enumerate(beams)},
             "selected_config":chosen,"hyperparameter_selection_performed":False,
             "reference_mean":power_metrics(test_y,np.broadcast_to(dev_y.mean(axis=0),test_y.shape))}
    distances,_=nearest(positions[dev],positions[test],1)
    metrics["nearest_reference_distance_m_min_median_max"]=np.percentile(distances[:,0],[0,50,100]).tolist()
    split={**outer,"reference_position_ids":dev.tolist(),"test_position_ids":test.tolist(),
           "eligible_position_ids":eligible.tolist(),"excluded_incomplete_position_ids":data["map_excluded_position_ids"].tolist(),
           "eligibility_rule":"At least one finite measurement for every globally observed serving beam at this XYZ. Uses missingness only, not signal magnitudes.",
           "position_id_definition":"zero-based lexicographically sorted unique exact XYZ across all MR rows",
           "aggregation":"mean in linear power across exact XYZ duplicates, then dBm",
           "selection_id":selection_id,"model_fit":"Fixed IDW8 uses reference labels only"}
    split_id=content_id(split)
    save_json(out/"metrics.json",metrics);save_json(out/"split.json",{"split_id":split_id,**split})
    save_csv(out/"predictions.csv",["position_id","beam","truth_dbm","prediction_dbm","error_db"],
             [[int(pid),b,float(t[j]),float(p[j]),float(p[j]-t[j])] for pid,t,p in zip(test,test_y,prediction) for j,b in enumerate(beams)])
    save_csv(out/"reference_labels.csv",["position_id",*[f"beam_{b}_dbm" for b in beams]],
             [[int(pid),*row] for pid,row in zip(dev,dev_y)])
    method="Spatial IDW: k=8, inverse-square 3D distance, dBm averaging"
    payload=demo_header(data,"map",method,run_id,split_id,metrics,seed)
    payload.update({"samples":[{"position_id":int(pid),"truth":t.tolist(),"prediction":p.tolist()} for pid,t,p in zip(test,test_y,prediction)],
                    "references":[{"position_id":int(pid),"rsrp":v.tolist()} for pid,v in zip(dev,dev_y)],
                    "valid_beams":beams,"selection_id":selection_id,"eligible_position_ids":eligible.tolist(),
                    "excluded_incomplete_position_ids":data["map_excluded_position_ids"].tolist()})
    save_demo(demo_dir,"map",payload)
    return {"task_id":"map","method":method,"split_id":split_id,"metrics":metrics,
            "original_difference":"Fixed classical IDW8 baseline, not RadCloudSplat reproduction. No method selection on this scene. Point cloud and mesh are visualization backgrounds only."}


if __name__ == "__main__":
    from run_all import main
    main("map")
