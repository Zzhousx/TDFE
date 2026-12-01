# TDFE

Reproducibility package for *Deployment-Faithful Evaluation of Test Prioritization for Automated Driving Systems*.

- `code/`: evaluation, replay, and tests.
- `results/`: CSV and JSON outputs grouped by research question.
- `inputs/`: six prepared benchmark arrays.
- `splits/`: 78 named holdouts and 30 random splits, with zero-based row indices.
- `INPUTS.json`: SHA-256 checksums for the six prepared arrays.

Use Python 3.12. Clone this repository; the `inputs/` directory contains the six prepared arrays. The arrays use [SensoDat](https://zenodo.org/records/10307480), [DeepScenario](https://zenodo.org/records/7714194), and [TRAVEL](https://zenodo.org/records/5911161).

For cost and boundary evaluation, download the [SDC-Prioritizer source](https://github.com/christianbirchler-org/sdc-scissor/tree/3781a0ce77a941f4de0e0ef871f410d8b3e05043/sdc_scissor/sdc_prioritizer) and set `TDFE_ARTIFACT` to its `datasets/fullroad` directory. Keep the full `testPrioritization/` directory (including `run.py`, `problem/TestPrioritizationMultiObjectiveProblem.py`, `crossover/PMX.py`, and `mutation/HybridMut.py`) in the same checkout, next to the `datasets/` tree. Cost and boundary commands that use the artifact require `TDFE_ARTIFACT`.

Note on dependencies: `pymoo==0.5.0` is pinned for compatibility with the upstream SDC-Prioritizer implementation (installing it on Python 3.12 without a prebuilt wheel requires a C/C++ build toolchain plus `setuptools` and `cython`); `matplotlib==3.11.2` is required when invoking the upstream entry in `code/audits/released_entry.py`.

```sh
python -m pip install -r requirements.txt
python run.py stage
python run.py test
python run.py all --workers 4
```

Run `ranking` before `boundary` or `feedback` when selecting stages individually. Outputs are written under `code/results/`. The boundary stage also runs the released entry at 200 and 2,000 generations.

For the additional open-source tool audits (`SDC-Scissor` and `Coverage-Guided Road Selection and Prioritization`), clone [christianbirchler-org/sdc-scissor](https://github.com/christianbirchler-org/sdc-scissor/tree/3781a0ce77a941f4de0e0ef871f410d8b3e05043) (commit `3781a0ce77a941f4de0e0ef871f410d8b3e05043`) and [lakhanqurban/prioritization](https://github.com/lakhanqurban/prioritization/tree/bb988653472e19914f09b99c1fadd1cad1690bbf) (commit `bb988653472e19914f09b99c1fadd1cad1690bbf`), set `TDFE_SDC_SCISSOR` and `TDFE_PRIORITIZATION` to their respective repository roots, and run `python run.py external-tools`. The script invokes upstream classes directly without modifying repository files (injecting standard 3-point discrete curvature and polyline length externally for `utils/road_utils.py`, which is omitted from the upstream `lakhanqurban/prioritization` checkout) and writes `results/rq1_boundary/external_tools_audit.json` and `external_tools_summary.csv`.

Recompute the label crossing counts and 20,000 paired bootstrap draws directly from the packaged results with `python code/label_uncertainty.py results/rq3_labels`.
