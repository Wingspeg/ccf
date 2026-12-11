
import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[1] / "src"
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))
import copy
import json
import tempfile
import unittest
from pathlib import Path
from ccf.tables.make_single_dataset_tables import validated


class TableIntegrityTests(unittest.TestCase):
    def fixture(self, directory):
        source={'commit':'frozen','clean':True}
        cfg=dict(queue='historical',reserve=False,signal='resource_time',fraction=.1,
                 arrival=.1,privacy='high',factor=1.,model='median',methods=['ccf_full'])
        protocol=dict(source=source,matrices={'candidate_historical':cfg},windows=['w'],expected_cases=1)
        metrics={k:v for k,v in dict(queue_policy='historical',reserve_scarce=False,
            behavior_signal='resource_time',machine_fraction=.1,arrival_scale=.1,
            privacy_scenario='high',deadline_factor=1.,behavior_model='median',guard_margin=.01,method='ccf_full').items()}
        records=[dict(matrix='candidate_historical',window='w',metrics=metrics)]
        for name,value in [('frozen_protocol',protocol),('case_metrics',records),
                           ('acceptance',dict(status='passed',source=source,cases=1)),
                           ('audit',dict(status='passed',failures=[],cases_audited=1))]:
            (directory/(name+'.json')).write_text(json.dumps(value))
        return records

    def test_complete_suite_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);self.fixture(p);self.assertEqual(len(validated(p)[1]),1)

    def test_duplicate_or_missing_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);records=self.fixture(p)
            for rows in [[],records+records]:
                (p/'case_metrics.json').write_text(json.dumps(rows))
                with self.assertRaises(ValueError):validated(p)

    def test_scenario_substitution_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);records=self.fixture(p)
            records[0]['metrics']['queue_policy']='oracle'
            (p/'case_metrics.json').write_text(json.dumps(records))
            with self.assertRaises(ValueError):validated(p)


if __name__=='__main__':unittest.main()
