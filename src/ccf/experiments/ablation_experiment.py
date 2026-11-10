"""Paired ablation experiment with independently monitored worker processes."""
import argparse
import csv
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import threading
import time
import traceback

import numpy
from ccf.scheduling.audit_fused_scheduler import audit
from ccf.scheduling.ccf_replay_v2 import load_csv
from ccf.data.continuous_fused_input import prepare_continuous
from ccf.scheduling.fused_scheduler import FusedReplay, Model
from ccf.experiments.provenance import source_hashes

VARIANTS = {
    'full': {},
    'no_graph': {'graph_weight': 0},
    'no_behavior': {'behavior_weight': 0, 'disable_graph_behavior': True},
    'no_cabin_pressure': {'cabin_weight': 0},
    'no_communication_score': {'disable_communication_score': True},
    'no_trusted_sharing_protection': {'disable_reservation': True, 'disable_share_risk': True},
}
WINDOWS = ('00', '03', '07')

def model_for(name):
    params = dict(max_wait=300, tee_time_factor=1.1, tee_memory_extra=1,
                  intra_pair_time=0.1, inter_pair_time=1, shared_time_scale=300,
                  static_reserve=0.5, graph_weight=2, behavior_weight=0.5, cabin_weight=2)
    params.update(VARIANTS[name])
    return Model(**params)

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def write_json(path, data):
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    os.replace(temp, path)

def worker(root, case, variant, limit):
    case.mkdir(parents=True, exist_ok=False)
    started = time.time()
    state = dict(pid=os.getpid(), stage='loading', started=started, updated=started,
                 last_progress=started, arrived=0, decided=0, waiting=0, running=0)
    lock = threading.Lock()
    stop = threading.Event()
    def update(**kw):
        with lock:
            state.update(kw, updated=time.time())
            write_json(case / 'progress.json', state)
    def heartbeat():
        while not stop.wait(15):
            update()
    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    try:
        manifest = json.loads((root / 'manifest.json').read_text())
        cutoff = float(manifest['training_cutoff'])
        if not manifest.get('full_evaluation') or manifest.get('gpu_request_type_source') != 'groups.gpu_type_spec' or float(manifest['windows'][0]['bin_start']) < cutoff:
            raise ValueError('input provenance or training cutoff invalid')
        training = load_csv(root / 'training.csv')
        if not training or any(float(t['completed_at']) >= cutoff or float(t['release']) >= cutoff for t in training):
            raise ValueError('training overlaps evaluation')
        tasks, machines = prepare_continuous(root, scenario='high', seed=0, max_tasks=limit)
        expected = min(limit, sum(int(w['rows']) for w in manifest['windows'])) if limit else sum(int(w['rows']) for w in manifest['windows'])
        if len(tasks) != expected or len(machines) != int(manifest['machines']):
            raise ValueError('input count mismatch')
        model = model_for(variant)
        files = [root / n for n in ('manifest.json', 'machines.csv', 'training.csv')]
        files += [root / w['file'] for w in manifest['windows']]
        write_json(case / 'protocol.json', dict(variant=variant, model=asdict(model), policy='ours',
                   policy_seed=0, scenario='high', seed=0, initial_state='empty',
                   machine_fraction=1, arrival_scale=1, limit=limit, tasks=len(tasks),
                   machines=len(machines), python=sys.version, numpy=numpy.__version__,
                   host=platform.node(), input_sha256={p.name: sha(p) for p in files},
                   code_sha256=source_hashes()))
        update(stage='replay', total=len(tasks), last_progress=time.time())
        last = [0.0, -1]
        def progress(arrived, decided, waiting, running):
            now = time.time()
            if now - last[0] >= 10:
                changed = now if decided != last[1] else state['last_progress']
                update(arrived=arrived, decided=decided, waiting=waiting, running=running, last_progress=changed)
                last[:] = [now, decided]
        rows = FusedReplay(tasks, machines, training, model, policy='ours', policy_seed=0).run(progress=progress)
        update(stage='audit', decided=len(rows), last_progress=time.time())
        metrics = audit(tasks, machines, rows, model)
        update(stage='writing', last_progress=time.time())
        result = case / 'assignments.csv'
        with result.open('x', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=sorted({k for row in rows for k in row}))
            writer.writeheader()
            writer.writerows(rows)
        ordinary_trusted = sum(r['status'] == 'scheduled' and not r['high_security'] and r['trusted'] for r in rows)
        write_json(case / 'complete.json', dict(variant=variant, tasks=len(rows), machines=len(machines),
                   audit='passed', metrics=metrics, ordinary_on_trusted=ordinary_trusted,
                   assignments_sha256=sha(result), elapsed_seconds=time.time()-started))
        update(stage='complete', last_progress=time.time())
    except BaseException:
        error = traceback.format_exc()
        (case / 'error.log').write_text(error)
        update(stage='failed', error=error, last_progress=time.time())
        raise
    finally:
        stop.set()
        thread.join()

def supervise(root, output, workers, limit):
    output.mkdir(parents=True, exist_ok=False)
    queue = [(w, v, 0) for w in WINDOWS for v in VARIANTS]
    processes, results = {}, {}
    write_json(output / 'experiment.json', dict(windows=WINDOWS, variants=VARIANTS, workers=workers,
               limit=limit, purpose='pilot only' if limit else 'paired full-window ablation',
               started=time.time(), supervisor_pid=os.getpid()))
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONUNBUFFERED='1')
    while queue or processes:
        while queue and len(processes) < workers:
            w, v, attempt = queue.pop(0)
            key = f'{w}/{v}'
            case_name = v if attempt == 0 else f'{v}_retry{attempt}'
            (output / w).mkdir(exist_ok=True)
            log = (output / w / (case_name + '.log')).open('w')
            cmd = [sys.executable, '-X', 'faulthandler', '-m', 'ccf.experiments.ablation_experiment', 'worker', '--root', str(root / ('window_' + w + '_only')),
                   '--output', str(output / w / case_name), '--variant', v]
            if limit: cmd += ['--limit', str(limit)]
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
            processes[key] = (proc, log, attempt, case_name)
        now = time.time()
        active = {}
        for key, (proc, log, attempt, case_name) in list(processes.items()):
            rc = proc.poll()
            if rc is not None:
                log.close()
                w, v = key.split('/')
                complete = output / w / case_name / 'complete.json'
                if rc == 0 and complete.exists():
                    results[key] = {'status': 'succeeded', 'exit_code': rc, 'attempt': attempt, 'path': f'{w}/{case_name}'}
                elif attempt < 2:
                    with (output / 'retries.log').open('a') as f:
                        f.write(f'{time.time()} {key} attempt={attempt} exit={rc}; retry scheduled\n')
                    queue.append((w, v, attempt + 1))
                else:
                    results[key] = {'status': 'failed', 'exit_code': rc, 'attempt': attempt, 'path': f'{w}/{case_name}'}
                del processes[key]
                continue
            try:
                state = json.loads((output / key.split('/')[0] / case_name / 'progress.json').read_text())
                state['status'] = 'stalled' if now - state['updated'] > 120 or (state['stage'] == 'replay' and now - state['last_progress'] > 900) else 'running'
                state['attempt'] = attempt
                active[key] = state
            except (FileNotFoundError, json.JSONDecodeError):
                active[key] = {'status': 'starting', 'pid': proc.pid}
        try:
            memory = Path('/proc/meminfo').read_text().splitlines()
            available = next(x for x in memory if x.startswith('MemAvailable:'))
        except (OSError, StopIteration): available = 'unavailable'
        write_json(output / 'status.json', dict(updated=now, supervisor_pid=os.getpid(),
                   queued=[f'{w}/{v} (attempt {attempt})' for w,v,attempt in queue], active=active, results=results,
                   load_average=os.getloadavg(), memory_available=available))
        time.sleep(5)
    success = len(results) == len(WINDOWS)*len(VARIANTS) and all(r['status'] == 'succeeded' for r in results.values())
    if success:
        table = []
        try:
            for w in WINDOWS:
                baseline = None
                for v in VARIANTS:
                    case = output / results[f'{w}/{v}']['path']
                    complete = json.loads((case / 'complete.json').read_text())
                    protocol = json.loads((case / 'protocol.json').read_text())
                    if complete['audit'] != 'passed' or complete['variant'] != v or sha(case / 'assignments.csv') != complete['assignments_sha256']:
                        raise ValueError(f'invalid result {w}/{v}')
                    hashes = (protocol['input_sha256'], protocol['code_sha256'])
                    if baseline is None: baseline = hashes
                    elif hashes != baseline: raise ValueError(f'input or code mismatch in {w}/{v}')
                    m = complete['metrics']
                    table.append([w, v, complete['tasks'], m['all']['rejected'], m['sensitive']['rejected'],
                                  m['ordinary']['rejected'], m['all']['mean_accepted_wait'], m['all']['p95_accepted_wait'],
                                  m['modeled_communication_time'], complete['ordinary_on_trusted']])
            with (output / 'paper_metrics.csv').open('w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['window', 'variant', 'tasks', 'rejected', 'sensitive_rejected', 'ordinary_rejected', 'mean_wait', 'p95_wait', 'communication', 'ordinary_on_trusted'])
                writer.writerows(table)
        except Exception as e:
            success = False
            results['verification'] = {'status': 'failed', 'error': repr(e)}
    write_json(output / 'summary.json', dict(success=success, results=results, finished=time.time()))
    if not success: raise SystemExit('one or more cases failed')

def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['supervise', 'worker'])
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--workers', type=int, default=18)
    p.add_argument('--variant', choices=VARIANTS)
    p.add_argument('--limit', type=int)
    a = p.parse_args()
    if a.mode == 'worker': worker(a.root, a.output, a.variant, a.limit)
    else: supervise(a.root, a.output, a.workers, a.limit)

if __name__ == '__main__': main()
