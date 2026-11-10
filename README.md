# Coordinated Computing Scheduling Experiments

This repository contains the trace preparation, scheduling simulation, baseline
comparison and ablation code for the coordinated computing framework (CCF).
It does not contain the raw trace, derived datasets, or experimental results.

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

Run the proposed method, four scheduling baselines, and two literature-inspired
adaptations on a single window:

```sh
python -m ccf.experiments.run_multi_window --window window_00 \
  --data-dir data/windows/window_00_only --output-base results/comparison \
  --workers 7
```

The Rubick and Espresso implementations are adaptations to this simulator,
not the authors' original code. Consult `src/ccf/baselines/sota_baselines.py` for their
implemented assumptions. Run the command separately for each window. The
multi-method runner launches the seven methods concurrently and writes each
method's assignments, metrics, and summary under the output directory.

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

The comparison and ablation runners use the parameters specified in their
respective source files. The ablation uses a corrected shared scheduler
snapshot; numerical identity with results produced by a different snapshot is
not assumed. Dataset preparation and full-scale experiments have not been
re-executed as part of packaging this repository.

## Project Structure

```text
.
├── src/ccf/
│   ├── baselines/    # Literature-inspired baseline implementations
│   ├── data/         # Trace processing and experiment input preparation
│   ├── experiments/  # Comparison and ablation runners, provenance tracking
│   ├── models/       # Workload behavior models
│   └── scheduling/   # Scheduler, resource graph, replay and audit
├── tests/            # Scheduler, graph, ablation and provenance tests
├── pyproject.toml    # Package configuration and dependencies
├── LICENSE           # MIT license terms
└── README.md
```

The `data/` and `results/` directories are created locally as needed and are
excluded from version control.

## License

[MIT](LICENSE) © 2026 Wingspeg.
