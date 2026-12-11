"""Shared frozen-model scoring; uncertainty is across windows, not rows/seeds."""

import math
import statistics
from collections import defaultdict

from ccf.models.behavior_models import MODELS, make_model
from ccf.experiments.run_paper_v2_fast import stats


def score(rows, predictions, model):
    if not rows or len(rows) != len(predictions):
        raise ValueError('nonempty matching rows and predictions required')
    actual = [float(r['duration']) for r in rows]
    if any(not math.isfinite(v) or v <= 0 for v in actual):
        raise ValueError('duration labels must be finite and positive')
    if any(not math.isfinite(p) or p <= 0 for p in predictions):
        raise ValueError('predictions must be finite and positive')
    errors = [p-y for p, y in zip(predictions, actual)]
    log_errors = [math.log1p(p)-math.log1p(y) for p, y in zip(predictions, actual)]
    base_mae = statistics.mean(abs(model.fallback-y) for y in actual)
    base_log = statistics.mean(abs(math.log1p(model.fallback)-math.log1p(y)) for y in actual)
    mae, log_mae = statistics.mean(abs(e) for e in errors), statistics.mean(abs(e) for e in log_errors)
    return dict(rows=len(rows), actual_median=statistics.median(actual),
                prediction_median=statistics.median(predictions), mae=mae,
                rmse=math.sqrt(statistics.mean(e*e for e in errors)), log_mae=log_mae,
                median_ae=statistics.median(abs(e) for e in errors),
                mean_absolute_percentage=statistics.mean(abs(p-y)/max(y, 1) for p, y in zip(predictions, actual)),
                baseline_mae=base_mae, baseline_log_mae=base_log,
                mae_ratio_vs_median=mae/max(base_mae, 1e-12),
                log_mae_ratio_vs_median=log_mae/max(base_log, 1e-12))


def grouped_scores(rows, predictions, model, field):
    groups = defaultdict(list)
    for row, prediction in zip(rows, predictions):
        groups[str(row.get(field) or '__empty__')].append((row, prediction))
    return {key: score([r for r, _ in items], [p for _, p in items], model)
            for key, items in sorted(groups.items())}


def evaluate_suite(training, windows, names=MODELS):
    if not windows or len(set(names)) != len(names):
        raise ValueError('nonempty windows and unique model names required')
    results = {}
    for name in names:
        model = make_model(name, training)
        reports = []
        for window, rows in windows:
            predictions = [model.predict(row) for row in rows]
            reports.append(dict(window=window, **score(rows, predictions, model),
                                by_workload=grouped_scores(rows, predictions, model, 'workload'),
                                by_task_type=grouped_scores(rows, predictions, model, 'task_name')))
        results[name] = dict(diagnostics=model.diagnostics(), windows=reports)
    comparisons = {}
    if 'median' in results:
        base = {r['window']: r for r in results['median']['windows']}
        for name, result in results.items():
            comparisons[name] = {metric: stats([r[metric]-base[r['window']][metric]
                                                for r in result['windows']])
                                 for metric in ('mae', 'log_mae')}
    return dict(models=results, paired_deltas_vs_workload_median=comparisons,
                update_policy='frozen; identical historical rows; no evaluation-label updates',
                statistical_unit='chronological window; CI descriptive; temporal dependence possible',
                delta_direction='model minus workload median; smaller error is better',
                limitations='fixed typed graph propagation plus Ridge; no trainable GCN or GRU; workload availability assumed')
