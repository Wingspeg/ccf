import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[1] / "src"
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))
import unittest

from ccf.analysis.audit_fused_scheduler import audit
from ccf.experiments.ablation_experiment import VARIANTS, model_for
from ccf.scheduling.fused_scheduler import FusedReplay
from test_fused_scheduler import machine, task, model


class NoMachineLoadTests(unittest.TestCase):
    def test_variant_only_disables_machine_load(self):
        self.assertIn('no_machine_load', VARIANTS)
        full = model_for('full')
        variant = model_for('no_machine_load')
        self.assertTrue(variant.disable_machine_load)
        self.assertFalse(full.disable_machine_load)
        for field in ('max_wait', 'tee_time_factor', 'tee_memory_extra',
                      'intra_pair_time', 'inter_pair_time', 'shared_time_scale',
                      'static_reserve', 'graph_weight', 'behavior_weight', 'cabin_weight',
                      'disable_reservation', 'disable_share_risk',
                      'disable_communication_score', 'disable_graph_behavior'):
            self.assertEqual(getattr(full, field), getattr(variant, field))

    def replay(self, disable_load):
        tasks = [task('t1'), task('t2')]
        machines = [machine('m_a', True, cpu=4, memory=4), machine('m_b', True, cpu=4, memory=4)]
        training = [dict(workload='w', duration=2)]
        m = model(graph_weight=2, behavior_weight=0.5, cabin_weight=2,
                  disable_machine_load=disable_load)
        replay = FusedReplay(tasks, machines, training, m, policy='ours', policy_seed=0)
        rows = replay.run()
        audit(tasks, machines, rows, m)
        return {r['worker_name']: r['assigned_machine'] for r in rows}

    def test_load_term_decides_placement_and_flag_removes_it(self):
        # t1 takes m_a by identifier tie-break; t2 then sees m_a loaded.
        # Full score prefers the empty m_b; without the load term all candidates
        # tie and the identifier tie-break keeps t2 on m_a.
        self.assertEqual(self.replay(False)['t2'], 'm_b')
        self.assertEqual(self.replay(True)['t2'], 'm_a')

    def test_flag_default_preserves_existing_behavior(self):
        tasks = [task('t1'), task('t2')]
        machines = [machine('m_a', True, cpu=4, memory=4), machine('m_b', True, cpu=4, memory=4)]
        training = [dict(workload='w', duration=2)]
        m = model(graph_weight=2, behavior_weight=0.5, cabin_weight=2)
        rows = FusedReplay(tasks, machines, training, m, policy='ours', policy_seed=0).run()
        explicit = FusedReplay(tasks, machines, training,
                               model(graph_weight=2, behavior_weight=0.5, cabin_weight=2,
                                     disable_machine_load=False),
                               policy='ours', policy_seed=0).run()
        self.assertEqual(rows, explicit)


if __name__ == '__main__':
    unittest.main()