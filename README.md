# CCF Scheduler

> **Converging Computing Framework (CCF)** — companion code for the manuscript
> *"A Converging Scheduling Framework of Intelligent Computing and
> Supercomputing for Computing Power Networks"* (CCF Transactions on High
> Performance Computing, under review).

![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

This repository ships the authors' complete working code tree: the trace-driven
simulator with the pre-registered machine-failure model, the CCF policy and four
security-aware internal controls, two literature-inspired adapted heuristics
(Rubick-style, Espresso-style), the ablation runner, the Alibaba trace data
pipeline, independent audit and analysis tools, experiment orchestration
scripts, regression tests, and the experiment record.

---

## Verification status (2026-12-11)

- The **42 supplementary method–scenario runs** reported in the manuscript
  (5% / 15% pre-registered outages, label seeds 1 / 2, the medium
  trusted-capacity scenario, and the doubled arrival rate) were re-executed
  with exactly this code on the authors' server between 2026-12-08 and
  2026-12-11. Every cell passed the programmatic audit of capacity, trust, and
  accounting invariants (`probe/check_case.py`).
- **Six cells were verified byte-identical under full re-execution**: the 0%
  outage runs of CCF, secure load, Rubick-style, and Espresso-style;
  `m66_05/ours`; and `e1_medium/secure_first_fit`.
- The nine core files below have SHA-256 hashes **identical to the
  `code_hashes` recorded in the re-execution protocols**:

| File | SHA-256 |
| --- | --- |
| `src/ccf/experiments/run_single_method_parallel.py` | `b161333bc4286fbd2c2b5ddf6c5eda9db1e82a8b10c31e91adc64a6ebd23b61d` |
| `src/ccf/experiments/run_continuous_pilot.py` | `9e61045c32274b61e2bc38a119ca6cfe50ec2680a8278e52ecf1e71a837a4f59` |
| `src/ccf/data/continuous_fused_input.py` | `93b6c59df8a4295004b54a8392f43c6198db7f8380b437c7da417935c92bee8b` |
| `src/ccf/scheduling/ccf_replay_v2.py` | `6bfbbd082491dac334bbf3e7e38dd1056a39427416910d8a37cb309063aa69a8` |
| `src/ccf/scheduling/fused_scheduler.py` | `32ecc2995aacb00fe7ec1f3770868a081d2d10950ddde1743039aaae79b5dc81` |
| `src/ccf/scheduling/task_resource_graph.py` | `4f55282ffd9374da3288435edcbafe32539c4feceba09b3d68c30e92a6a34c56` |
| `src/ccf/analysis/audit_fused_scheduler.py` | `f11df15e45681bb0e1ae673e48da892acf614fc74fa37a2c3f90d6faa4e79e79` |
| `src/ccf/models/behavior_models.py` | `093502f1a2bcbe8b2181fc5915b65beca05d94e4baad1a0b84a237ac73f7741a` |
| `src/ccf/models/behavior_gnn_numpy.py` | `fc623b192838bde16d17bf491c40681f351c1e9045d3433058e878f8d8d3d3af` |

- On 2026-12-11 a `disable_machine_load` flag was added to
  `src/ccf/scheduling/fused_scheduler.py` and a `no_machine_load` variant to
  `src/ccf/experiments/ablation_experiment.py` to ablate the machine-load term
  (manuscript Table 12). The flag defaults to off, so all previously reported
  runs are unaffected. The table above pins the code used by the 2026-12-08–11
  re-run campaign; the two extended files now carry:
  `fused_scheduler.py` = `3a05ea7a72647f6e1c44fa6e7747cd24b1d8c9ad2bf1ce19c228c141581bf40a`,
  `ablation_experiment.py` = `163c674ffcb8fed8ff287441639f4d4661fcb71dee0e800e72fd3fe0aea63c64`.
  The machine-load ablation case (388,133 tasks, 126 min) passed the same
  programmatic audit.
- The primary three-window comparison tables were generated before this
  packaging. For the four methods listed above, re-execution with this code
  reproduces the reported primary-window assignments bit-identically (the 0%
  outage verification). The remaining primary-window cells carry audit and
  hash self-consistency evidence; the evidence tiers are documented in
  `EXPERIMENT_RECORD.md` §4.
- The raw trace, derived datasets, and result files are **not** shipped; the
  data pipeline below rebuilds the inputs from the public trace.

---

## Project layout

```text
├── src/ccf/
│   ├── core/          # Protocol fingerprints and path infrastructure
│   ├── scheduling/    # Simulator, task-resource graph, replay, failure model
│   ├── models/        # Workload behavior / duration models
│   ├── baselines/     # Adapted literature heuristics and other controls
│   ├── data/          # Alibaba trace cleaning and experiment input builders
│   ├── experiments/   # Runners: single method, SOTA, multi-window, ablation
│   ├── analysis/      # Independent audits, diagnostics, result analysis
│   ├── tables/        # Paper table generation and manuscript checks
│   └── handover/      # Offline handover and asset audit tools
├── tests/             # unittest regression suite (142 tests)
├── scripts/           # Shell launchers for experiment suites
├── probe/             # Orchestration queues, per-case validation, diagnostics
├── EXPERIMENT_RECORD.md  # Full re-run campaign log and evidence tiers (Chinese)
└── pyproject.toml
```

The `data/` and `results/` directories are created locally as needed and are
excluded from version control.

## Installation

Use Python 3.9 or later. From the repository root:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
```

## Data preparation

Download the Alibaba GPU cluster trace v2020 from the
[official clusterdata repository](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-gpu-v2020)
and place these seven archives together in `data/raw/`:

- `pai_job_table.tar.gz`
- `pai_task_table.tar.gz`
- `pai_instance_table.tar.gz`
- `pai_group_tag_table.tar.gz`
- `pai_machine_spec.tar.gz`
- `pai_machine_metric.tar.gz`
- `pai_sensor_table.tar.gz`

Keep the original archive names and CSV member names. The pipeline streams the
archives, constructs a SQLite database, enriches it, and exports chronological
training and evaluation windows:

```sh
python -m ccf.data.clean_alibaba_v2020 --raw-dir data/raw --output-dir data/cleaned
python -m ccf.data.enrich_alibaba_v2020 --db data/cleaned/ccf_v2020.sqlite
python -m ccf.data.build_paper_v2_inputs --db data/cleaned/ccf_v2020.sqlite \
  --output-dir data/inputs --windows 8 --full-evaluation
python -m ccf.data.select_windows --inputs data/inputs --output data/windows \
  --windows 00 03 07
```

The exporter places the training cutoff at 20% of the trace's valid arrival
time span, selects up to 10,000 eligible earlier training records by default,
and splits the remaining span into eight time windows. Its manifest records the
selection and row counts. Processing the complete trace requires substantial
disk space and memory.

Security labels, trust, logical cabins and deadlines are derived or simulated;
they are not measurements of security hardware in the Alibaba trace. Network
and TEE costs are simulation parameters, not measured communication or TEE
overheads. Task instances are replayed independently rather than recovering
unobserved dependencies. Consult the source and generated manifest for the
specific transformations and assumptions.

Please acknowledge the dataset source and cite: Q. Weng et al., "MLaaS in
the Wild: Workload Analysis and Scheduling in Large-Scale Heterogeneous GPU
Clusters," USENIX NSDI, 2022. Dataset use is subject to its source terms.

## Experiments

### CCF and the internal controls (all stress axes)

```sh
python -m ccf.experiments.run_single_method_parallel \
  --root data/windows/window_00_only --output results/m66_05/ours --method ours \
  --scenario high --seed 0 \
  --failure-seed 1 --failure-fraction 0.05 --failure-start 0.3 --failure-end 0.6
```

Methods: `ours` (CCF), `secure_load`, `secure_first_fit`, `secure_random_fit`,
`secure_locality`. Axis flags:

- **Pre-registered outages**: `--failure-seed 1 --failure-fraction 0.05`
  (or `0.15`) `--failure-start 0.3 --failure-end 0.6`. Machines go down at 30%
  of the evaluation horizon and recover at 60%; the failing set is fixed by a
  seed namespace independent of the label draws, and the 15% set is a strict
  superset of the 5% set. Semantics are crash-and-requeue.
- **Label draws**: `--seed 1` / `--seed 2` (label counts stay fixed).
- **Medium trusted-capacity scenario**: `--scenario medium`.
- **Doubled arrival rate**: `--arrival-scale 0.5` (release timestamps are
  multiplied by this factor, halving inter-arrival times).

### Adapted literature-inspired heuristics

```sh
python -m ccf.experiments.run_sota_baselines \
  --inputs data/windows/window_00_only --output results/m66_05/sota \
  --methods rubick espresso \
  --failure-seed 1 --failure-fraction 0.05 --failure-start 0.3 --failure-end 0.6
```

The same axis flags apply. These two implementations are **adaptations** of
the published placement rules to this simulator, not the authors' original
systems; consult `src/ccf/baselines/sota_baselines.py` for their implemented
assumptions.

### Multi-window comparison and ablation

```sh
python -m ccf.experiments.run_multi_window --window window_00 \
  --data-dir data/windows/window_00_only --output-base results/comparison \
  --workers 7

python -m ccf.experiments.ablation_experiment supervise --root data/windows \
  --output results/ablation --workers 18
```

Ablation variants: `full`, `no_graph`, `no_behavior`, `no_cabin_pressure`,
`no_communication_score`, `no_trusted_sharing_protection`. The ablations change
scheduling decisions while the simulator continues to account for modeled
security and communication costs. For a small pipeline check use `--limit 100`;
limited runs are pilots, not the full-window experiments.

### Per-case validation

```sh
python probe/check_case.py results/m66_05/ours
```

Each completed case carries an independent audit, input and code hashes, and
metrics; `check_case.py` re-validates capacity, trust, and accounting
invariants against the recorded assignments. Full-window runs can take
significant time and resources (the doubled-arrival-rate CCF cell required
roughly 21–24 hours on the authors' server).

## Testing

```sh
python -m unittest discover -s tests -v
```

The tests cover scheduler constraints and event replay, the failure model,
task-resource graph updates, ablation switches, independent audits, and source
provenance.

## Experiment record

`EXPERIMENT_RECORD.md` (Chinese) documents the full 2026-12 re-run campaign:
the 42-cell supplementary grid, the byte-identical double-run evidence, the
incident log, and the evidence tiers behind every reported number.

## License

[MIT](LICENSE) © 2026 Wingspeg.