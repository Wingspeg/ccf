import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[1] / "src"
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))
import unittest
from unittest.mock import patch
from ccf.experiments.ablation_experiment import VARIANTS, model_for
from ccf.scheduling.fused_scheduler import FusedReplay
from test_fused_scheduler import machine, task

class AblationTests(unittest.TestCase):
    def test_switches_preserve_simulated_communication_and_security(self):
        for name in VARIANTS:
            m = model_for(name)
            self.assertEqual((m.intra_pair_time, m.inter_pair_time), (0.1, 1))
            self.assertEqual(m.tee_time_factor, 1.1)
        self.assertTrue(model_for('no_communication_score').disable_communication_score)
        self.assertTrue(model_for('no_behavior').disable_graph_behavior)
        self.assertTrue(model_for('no_trusted_sharing_protection').disable_reservation)
        self.assertTrue(model_for('no_trusted_sharing_protection').disable_share_risk)

    def test_graph_receives_current_demand_and_uniform_behavior(self):
        current = task('a'); current['cpu'] = 0.5
        waiting = task('b', high=True); waiting['cpu'] = 1
        replay = FusedReplay([current, waiting], [machine('m', True, cpu=2, memory=3)],
                             [dict(workload='w', duration=7)], model_for('no_behavior'), policy='ours')
        original = replay.graph.opportunity_loss
        with patch.object(replay.graph, 'opportunity_loss', wraps=original) as call:
            replay._choose(current, [waiting], 0)
        self.assertEqual(call.call_args.args[0]['cpu'], 0.5)
        self.assertEqual(call.call_args.kwargs['predicted_durations'], {'b': 1.0})

    def test_communication_score_switch_keeps_accounting(self):
        tasks = [task('a', job='j'), task('b', release=3, job='j')]
        for name in ('full', 'no_communication_score'):
            replay = FusedReplay(tasks, [machine('m', True, cpu=2, memory=3)],
                                 [dict(workload='w', duration=7)], model_for(name), policy='ours')
            rows = replay.run()
            second = next(r for r in rows if r['worker_name'] == 'b')
            self.assertAlmostEqual(second['communication_time'], 0.1)
            self.assertAlmostEqual(second['finish_time'], 5.1)

if __name__ == '__main__': unittest.main()
