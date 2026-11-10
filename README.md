# CCF Scheduler

> **Converging Computing Framework (CCF)** for coordinated scheduling in
> computing power networks.
>
> Companion code for *"A Converging Computing Framework of Coordinating and
> Scheduling for Computing Power Networks"*.

![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

---

## What is CCF?

CCF schedules trace-driven workloads across heterogeneous computing resources.
The simulator maintains a task-resource graph and selects feasible placements
using resource load, historical workload-duration statistics, cabin pressure,
modeled communication cost, and the opportunity cost of consuming resources
needed by waiting tasks. Duration estimates use historical workload medians;
an empirical 90th percentile contributes to sharing-risk estimation. The
scheduler also models trusted-resource reservation and sharing for
security-sensitive tasks.

The repository includes the scheduling simulator, trace preparation,
baseline comparisons, and paired ablations. It does not contain the raw trace,
derived datasets, or experimental results.

### Internal baselines

| Method | Description |
| --- | --- |
| `ours` | CCF scheduling with graph, behavior, cabin and communication terms. |
| `secure_load` | Security-aware placement based on projected resource load. |
| `secure_first_fit` | Security-aware first feasible placement. |
| `secure_random_fit` | Seeded random selection among feasible placements. |
| `secure_locality` | Security-aware placement prioritizing job locality. |

### Literature-inspired comparisons

| Method | Description |
| --- | --- |
| `rubick` | Simulator adaptation inspired by Rubick. |
| `espresso` | Simulator adaptation inspired by Espresso. |

These two implementations are adapted heuristics in this simulator, not the
authors' original systems.

### Ablation variants

| Variant | Change from the full method |
| --- | --- |
| `full` | All modeled components enabled. |
| `no_graph` | Remove the graph opportunity-loss score. |
| `no_behavior` | Disable the behavior score and graph duration estimates. |
| `no_cabin_pressure` | Remove the cabin-pressure score. |
| `no_communication_score` | Remove communication from placement scoring. |
| `no_trusted_sharing_protection` | Disable reservation and sharing-risk protection. |

The ablations change scheduling decisions, while the simulator continues to
account for modeled security and communication costs.

---

## Project layout

```text
ccf/
├── src/ccf/
│   ├── baselines/                # Literature-inspired baseline implementations
│   │   └── sota_baselines.py
│   ├── data/                     # Trace processing and experiment inputs
│   │   ├── clean_alibaba_v2020.py
│   │   ├── enrich_alibaba_v2020.py
│   │   ├── build_paper_v2_inputs.py
│   │   ├── continuous_fused_input.py
│   │   └── select_windows.py
│   ├── experiments/              # Comparison and ablation runners
│   │   ├── ablation_experiment.py
│   │   ├── provenance.py
│   │   ├── run_multi_window.py
│   │   ├── run_single_method_parallel.py
│   │   ├── run_sota_baselines.py
│   │   ├── run_continuous_full.py
│   │   ├── run_continuous_pilot.py
│   │   └── run_fused_suite.py
│   ├── models/                   # Workload behavior models
│   └── scheduling/               # Scheduler, graph, replay and audit
├── tests/                        # Unit tests
├── pyproject.toml                # Package configuration and dependencies
├── LICENSE                       # MIT license terms
└── README.md
```

The `data/` and `results/` directories are created locally as needed and are
excluded from version control.

---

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
selection and row counts. `select_windows` copies the common inputs and one
window into each independent directory; it requires additional disk space.
Processing the complete trace requires substantial disk space and memory.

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

The evaluation uses windows 00, 03 and 07. Run the proposed method, four
internal baselines, and two literature-inspired adaptations on a single window:

```sh
python -m ccf.experiments.run_multi_window --window window_00 \
  --data-dir data/windows/window_00_only --output-base results/comparison \
  --workers 7
```

The Rubick and Espresso implementations are adaptations to this simulator,
not the authors' original code. Consult `src/ccf/baselines/sota_baselines.py` for their
implemented assumptions. Run the command separately for each window. The
multi-method runner launches up to seven methods concurrently and writes each
method's assignments, metrics, and summary under the output directory. Each
method has a two-hour timeout; full-window runs may require a longer timeout or
separate execution.

Run the full method and five ablations on windows 00, 03 and 07:

```sh
python -m ccf.experiments.ablation_experiment supervise --root data/windows \
  --output results/ablation --workers 18
```

The output directory must not already exist. For a small pipeline check, use
`--limit 100`; limited runs are pilots, not the full-window experiments.
During execution, `status.json` and per-case `progress.json` record progress;
worker logs and automatic retries help diagnose failures. Each completed case
includes an independent audit, input and code hashes, and metrics. Full-scale
runs can take significant time and resources.

The released scheduler uses the same corrected core as the paired ablation
snapshot. The manuscript's reported comparison tables were generated with
earlier scheduler snapshots, so these commands are not verified to reproduce
those exact table values. The comparison and ablation runners use the
parameters specified in their respective source files. Full-scale experiments
have not been rerun as part of packaging this repository.

---

## Testing

```sh
python -m unittest discover -s tests -v
```

The tests cover scheduler constraints and event replay, task-resource graph
updates, ablation switches, independent audits, and source provenance.

---

## License

[MIT](LICENSE) © 2026 Wingspeg.
