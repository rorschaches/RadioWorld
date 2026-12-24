"""Run RSRP completion, user localization, radio map construction and channel modeling."""
from __future__ import annotations
import importlib.metadata
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from common import parser, load_data, save_json, sha256, content_id
from channel_modeling.measurements import input_hashes, load_pair
from importlib import import_module


TASKS = {
    "completion": "completion_baseline.baseline_xgb_gzs",
    "localization": "localization_baseline.baseline_knn_loc",
    "map": "map_baseline.radiomap",
    "channel_modeling": "channel_modeling.wnomp",
}


def main(only=None):
    if only in ("map", "channel_modeling"):
        return import_module(TASKS[only]).main()
    args=parser(__doc__, channel=only is None, radio_map=only is None,
                completion=only in (None, "completion")).parse_args()
    start=time.perf_counter()
    started=datetime.now(timezone.utc).isoformat()
    data=load_data(args.data_dir)
    code_root=Path(__file__).resolve().parent
    hashes={p.relative_to(code_root).as_posix():sha256(p) for p in sorted(code_root.rglob("*"))
            if p.is_file() and (p.suffix in {".py", ".yml"} or p.name.startswith("requirements"))}
    inputs = dict(data["input_hashes"])
    dependencies = ["numpy", "scipy", "scikit-learn"]
    channel_args = ""
    dependencies.extend(["torch", "tqdm"])
    completion_options = {}
    if only in (None, "completion"):
        dependencies.append("xgboost")
        completion_options = {"trees": args.xgb_trees, "mode": args.mask_mode, "ratios": args.mask_ratios}
        channel_args += f" --xgb-trees {args.xgb_trees} --mask-mode {args.mask_mode} --mask-ratios "
        channel_args += " ".join(map(str, args.mask_ratios))
    map_options = {}
    las = None
    if only is None:
        from map_baseline.radiomap import geometry
        if data["frame"] != "local XYZ":
            raise ValueError("Use a local XYZ scene for four tasks. The standalone baselines also accept geographic input.")
        dependencies.extend(["pandas", "PyYAML", "laspy"])
        las = geometry(args)
        if las is not None:
            inputs["map_las_sha256"] = sha256(las)
        map_options = {"iterations": args.map_iterations, "points": args.map_points, "gpu": args.map_gpu}
        channel_args += f" --map-iterations {args.map_iterations} --map-points {args.map_points} --map-gpu {args.map_gpu}"
        if args.map_las is not None:
            channel_args += " --map-las /path/to/scene.las"
        before, after = load_pair(args.before_cell_dir or args.data_dir, args.after_cell_dir)
        inputs["channel_modeling"] = input_hashes(before, after)
        if before.frame == "EPSG:32650":
            dependencies.append("pyproj")
        if args.before_cell_dir:
            channel_args += " --before-cell-dir /path/to/round1"
        if args.after_cell_dir:
            channel_args += " --after-cell-dir /path/to/round2"
    run_id=data["scene_id"]+"-"+content_id({"inputs":inputs,"code":hashes,"seed":args.seed,"map":map_options,"completion":completion_options})[:16]
    versions={name:importlib.metadata.version(name) for name in dependencies}
    audit={"scene_id":data["scene_id"],"mr_rows":len(data["rows"]),"unique_xyz":len(data["positions"]),"unique_xy":len(np_unique_xy(data)),"position_id_definition":"zero-based lexicographic exact XYZ",
           "raw_mr_rows":len(data["rows"])+len(data["skipped_xyz"]),
           "skipped_xyz_rows":len(data["skipped_xyz"]),"skipped_xyz_row_ids":data["skipped_xyz"],
           "mr_row_id_definition":"zero-based source MR record index, excluding the header",
           "source_mr_sha256":data["source_mr_sha256"],"input_hashes":data["input_hashes"],"valid_serving_beam_counts":{},
           "observed_pci_count":len({pci for cells in data["cells"] for pci in cells}),"catalogue_pci_count":len(data["catalogue"]),
           "coordinate_convention": data["frame"],
           "point_cloud_used_by_baselines": las is not None, "mesh_used_by_baselines": False}
    from common import number
    import numpy as np
    for b in range(8):
        audit["valid_serving_beam_counts"][str(b)]=sum(np.isfinite(number(r.get(f"SSB Beam {b} RSRP(dBm)"))) for r in data["rows"])
        audit["valid_serving_beam_counts"][str(b)]=int(audit["valid_serving_beam_counts"][str(b)])
    if only is None:
        audit["map"] = {**map_options, "geometry": "las" if las else "training_positions",
                        "las_sha256": inputs.get("map_las_sha256")}
        audit["channel_modeling"] = {"frame": before.frame, "input_hashes": inputs["channel_modeling"]}
    save_json(args.output_dir/("data_audit.json" if only is None else f"data_audit_{only}.json"),audit)
    results={}
    for task, module_name in TASKS.items():
        if only and task != only:
            continue
        run = import_module(module_name).run
        t=time.perf_counter()
        if task == "channel_modeling":
            results[task] = run(before, after, args.output_dir)
        elif task == "map":
            results[task] = run(args)
        else:
            results[task] = run(data, args, run_id)
        results[task]["elapsed_seconds"]=time.perf_counter()-t
        print(task,results[task]["metrics"],flush=True)
    summary={"schema_version":1,"run_id":run_id,"seed":args.seed,"source_mr_sha256":data["source_mr_sha256"],
             "scene_id":data["scene_id"],"started_utc":started,"tasks":results,"scope":"Reference implementations with task-specific inputs and evaluation splits",
             "demo_policy":"Precomputed evaluation/display assets; completion and localization samples included without selection by error, ground truth is not a model input"}
    save_json(args.output_dir/("summary.json" if only is None else f"summary_{only}.json"),summary)
    entry = TASKS[only].replace(".", "/") if only else "run_all"
    record={"run_id":run_id,"started_utc":started,"completed_utc":datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds":time.perf_counter()-start,"python":platform.python_version(),"implementation":platform.python_implementation(),
            "platform":platform.system(),"architecture":platform.machine(),"device":results.get("map", {}).get("device", "cpu"),"dependencies":versions,
            "command_portable":f"python code/{entry}.py --data-dir /path/to/scene --output-dir results --demo-dir demo/data --seed {args.seed}{channel_args}",
            "actual_argv":sys.argv,"code_sha256":hashes,"input_sha256":inputs,
            "map_checkpoint_selection":"Minimum validation MAE" if "map" in results else None}
    save_json(args.output_dir/("run_record.json" if only is None else f"run_record_{only}.json"),record)
    print("run_id",run_id,"elapsed_seconds",round(record["elapsed_seconds"],3),flush=True)


def np_unique_xy(data):
    import numpy as np
    return np.unique(data["positions"][:, :2], axis=0)


if __name__=="__main__":main()
