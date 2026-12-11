
import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[1] / "src"
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))
import unittest
from ccf.analysis.analyze_paper_assignments import common_communication


class CommonCommunicationTests(unittest.TestCase):
    def test_common_pairs_have_fixed_denominator_and_known_cost(self):
        model=dict(enabled=True,bytes_per_pair=10,intra_cabin_bytes_per_s=10,inter_cabin_bytes_per_s=1)
        local=[dict(job_name='j',assigned_cabin='a'),dict(job_name='j',assigned_cabin='a'),dict(job_name='other',assigned_cabin='b')]
        remote=[dict(r) for r in local];remote[1]['assigned_cabin']='b'
        self.assertEqual(common_communication(local,model),(1,1))
        self.assertEqual(common_communication(remote,model),(1,10))


if __name__=='__main__':unittest.main()
