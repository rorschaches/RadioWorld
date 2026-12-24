# RadioWorld setup and evaluation

[Dataset overview](../README.md) · [RSRP completion](completion_baseline/) · [User localization](localization_baseline/) · [Radio map construction](map_baseline/) · [Channel modeling](channel_modeling/)

## Installation

Run the commands from the repository root with Python 3.10 or later. A CUDA-enabled PyTorch installation is recommended for RadSplatter. For a CPU run, add `--map-gpu -1` to `run_all.py`.

<details>
<summary><strong>Create a virtual environment</strong></summary>

**Linux or macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

</details>

Install the [dependencies](requirements.txt) in the active environment. For the versions used in the reference environment, see [requirements-tested.txt](requirements-tested.txt).

```bash
python -m pip install -r code/requirements.txt
```

## Scene layout

Use an anonymized NR scene with local coordinates in metres for the four-task runner. Replace `NR/002` with your scene directory.

```text
NR/002/
├── MR.csv             # Local XYZ and RSRP measurements in dBm
├── ep.json            # Serving cell parameters and antenna response
├── 002.las            # Optional aligned point cloud
└── neighbor/
    └── <pci>-ep.json  # One configuration per observed neighbor
```

Within each scene, the loader identifies cells by `ep.pci`. WNOMP requires the serving cell's `a_matrix`. RadSplatter reads `<scene>.las` when present. Without it, RadSplatter initializes its geometry from training positions. Use `--map-las` to specify a different aligned point cloud and pass the same path to both the runner and verifier.

## Run all four tasks

### Single round

```bash
python code/run_all.py --data-dir NR/002 --seed 42 --xgb-trees 10 --map-iterations 5
python code/verify_results.py --data-dir NR/002
```

The example uses 10 trees per XGBoost regressor and five RadSplatter optimization steps for a short first run. Omit both options to use the default 800 trees and 20,000 steps.

Completion, localization and map construction report prediction errors. WNOMP estimates an angular power spectrum (APS) for each 10 m grid square with valid measurements. Evaluating the resulting RSRP predictions requires a second round of measurements.

### Paired rounds for channel modeling

Use measurements of the same cell before and after antenna adjustment. WNOMP estimates the APS from Round 1 and predicts Round 2 RSRP in matching grid squares. The other three tasks continue to use the scene specified by `--data-dir`. See the [paired input format](channel_modeling/README.md#inputs).

```bash
python code/run_all.py --data-dir NR/002 --before-cell-dir NR/551 --after-cell-dir NR_post_tuning/551 --seed 42 --xgb-trees 10 --map-iterations 5
python code/verify_results.py --data-dir NR/002 --before-cell-dir NR/551 --after-cell-dir NR_post_tuning/551
```

## Evaluation protocols

| Task | Evaluation |
| :--- | :--- |
| [RSRP completion](completion_baseline/TASK.md) | Hold out spatial blocks and mask measured beams or cells. The task guide includes the 20%–80% cell masking sweep. |
| [User localization](localization_baseline/TASK.md) | Randomly select 10% of eligible reports as reference fingerprints. Evaluate the remaining 90%. |
| [Radio map construction](map_baseline/) | Train, validate and test on separate spatial blocks. Select the checkpoint by validation MAE. |
| [Channel modeling](channel_modeling/) | Compare predictions with measured Round 2 beam powers at matched locations. |

The single-scene examples use their own data splits. For comparisons with the paper, match the study's cell selection, training data, split and training schedule.

## Results and verification

The runner writes task outputs to `results/completion/`, `results/localization/`, `results/map/` and `results/channel_modeling/`.

| File | Contents |
| :--- | :--- |
| `results/summary.json` | Methods, split identifiers and metrics for all four tasks |
| `results/data_audit.json` | Measurement counts, skipped coordinates and input hashes |
| `results/run_record.json` | Command, dependencies and code hashes |
| `results/verification.json` | Verification results, including `"passed": true` after a successful check |

Keep `results/` and `demo/data/` until verification finishes. The verifier reloads saved regressors and map weights, checks held-out observations, repeats localization with perturbed query coordinates and recomputes metrics from predictions. If you change `--output-dir` or `--demo-dir`, pass the same options to both commands.

Use separate output directories for runs you want to keep. Measurement files, model weights and per-record outputs should stay local.
