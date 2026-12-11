# m66_05 / ours — provenance note

## What was wrong

`protocol.json` recorded `model` as `{graph_weight: 1, behavior_weight: 1,
cabin_weight: 1}`, which is `pilot_model()`. The replay actually ran with
`improved_ours_model()` (`{2.0, 0.5, 2.0}`).

Cause: `run_single_method_parallel.py` built the protocol dict before it
selected the model, so the recorded field was a fixed placeholder. The script
was fixed to choose the model first; this case ran before that fix, as its
recorded `code_hashes.run_single_method_parallel.py` shows.

The defect was in the *record*, not in the run.

## How it was verified

The case was re-run with the fixed script into
`~/ccf-repro-20261208/verify_m66_05_ours/ours/` under identical options.

- `assignments.csv` sha256
  `efcae58db90a2ba6491ad5ee2bd0602b14fd4b1d685a76e17c5de70fd7a1f235`
  in both runs — byte-identical.
- The re-run's protocol records the correct model.
- Every other protocol field matches, including all input hashes, the seed,
  the scenario and the failure spec.

## What changed here

`protocol.json` was replaced with the re-run's copy. `protocol.json.pre-model-fix`
holds the original. No result file was touched.
