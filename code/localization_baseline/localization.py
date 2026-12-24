"""Local XY estimation with RSRP fingerprints and serving/neighbor ep fields."""
# Direct execution from a task directory uses the shared runner in code/.
if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.neighbors import NearestNeighbors
from localization_baseline import rsrp_localization_wknn_baseline as module
from common import spatial_split, flattened, location_metrics, save_json, save_csv, save_demo, demo_header, content_id


def predict(reference_vectors, reference_xy, query_vectors, k=5):
    """Inference has no query locations or labels."""
    model=NearestNeighbors(n_neighbors=min(k,len(reference_xy)),metric="euclidean",algorithm="brute")
    model.fit(reference_vectors)
    distances, neighbors=model.kneighbors(query_vectors)
    predictions, weights=[],[]
    for ds,idx in zip(distances,neighbors):
        exact=ds <= 1e-12
        w=exact.astype(float) if exact.any() else 1/ds
        w/=w.sum()
        predictions.append(np.average(reference_xy[idx],axis=0,weights=w));weights.append(w)
    return np.asarray(predictions),neighbors,np.asarray(weights),distances


def run(data, output_dir, demo_dir, seed, run_id):
    eligible = np.array([i for i, cells in enumerate(data["cells"]) if cells], dtype=int)
    if not len(eligible):
        raise ValueError("No measured fingerprints for localization")
    ref, query, split = spatial_split(data["xyz"][eligible], seed=seed)
    ref, query = eligible[ref], eligible[query]
    cfg=module.build_config_features(data["catalogue"])
    def fingerprints(indices):
        for i in indices:
            yield module.fingerprint_features(data["rows"][i],cfg,ep_weight=.25)

    vectorizer=DictVectorizer(sparse=True)
    reference=vectorizer.fit_transform(fingerprints(ref))
    queries=vectorizer.transform(fingerprints(query))
    pred,neighbors,weights,distances=predict(reference,data["xyz"][ref,:2],queries,k=5)
    truth=data["xyz"][query,:2]
    errors=np.linalg.norm(pred-truth,axis=1)
    metrics={**location_metrics(truth,pred),"reference_rows":len(ref),"query_rows":len(query),
             "reference_positions":len(np.unique(data["position_ids"][ref])),
             "query_positions":len(np.unique(data["position_ids"][query])),
             "feature_dimensions":reference.shape[1],"k":min(5, len(ref)),"ep_weight":.25,
             "input_setting":"RSRP + all supplied ep fields; no a_matrix, point cloud, RSRQ/SINR or query location",
             "ep_fields_used":sorted({k for ep in data["catalogue"].values() for k in ep}),
             "reference_centroid":location_metrics(truth,np.broadcast_to(data["xyz"][ref,:2].mean(axis=0),pred.shape))}
    row_ids=data["row_ids"]
    split.update({"reference_mr_row_ids":row_ids[ref].tolist(),"query_mr_row_ids":row_ids[query].tolist(),
                  "reference_position_ids":np.unique(data["position_ids"][ref]).tolist(),
                  "query_position_ids":np.unique(data["position_ids"][query]).tolist(),
                  "coordinate_system":"local XY, metres; Z is excluded from location targets"})
    split_id=content_id(split)
    samples=[]
    for n,i in enumerate(query):
        samples.append({"mr_row_id":int(row_ids[i]),"position_id":int(data["position_ids"][i]),
                        "truth_xy":truth[n].tolist(),"pred_xy":pred[n].tolist(),"error_m":float(errors[n]),
                        "reference_position_ids":data["position_ids"][ref[neighbors[n]]].tolist(),
                        "weights":weights[n].tolist(),"fingerprint":flattened(data["cells"][i])})
    out=output_dir/"localization"
    save_json(out/"metrics.json",metrics);save_json(out/"split.json",{"split_id":split_id,**split})
    save_json(out/"vocabulary.json",vectorizer.get_feature_names_out().tolist())
    save_csv(out/"predictions.csv",["mr_row_id","position_id","truth_x_m","truth_y_m","prediction_x_m","prediction_y_m","error_m"],
             [[int(row_ids[i]),int(data["position_ids"][i]),*t,*p,float(e)] for i,t,p,e in zip(query,truth,pred,errors)])
    save_json(out/"neighbors.json",[{"mr_row_id":int(row_ids[i]),"reference_mr_row_ids":row_ids[ref[n]].tolist(),"distances":d.tolist(),"weights":w.tolist()}
                                    for i,n,d,w in zip(query,neighbors,distances,weights)])
    payload=demo_header(data,"localization","WKNN: RSRP + supplied ep, k=5",run_id,split_id,metrics,seed)
    payload.update({"samples":samples,"reference_position_ids":split["reference_position_ids"],"target_dimensions":2})
    save_demo(demo_dir,"localization",payload)
    return {"task_id":"localization","method":payload["method"],"split_id":split_id,"metrics":metrics,
            "original_difference":"The full scene uses all eligible local fingerprints and a saved NumPy block split. The standalone example samples up to 200 rows per scene."}


if __name__ == "__main__":
    from run_all import main
    main("localization")
