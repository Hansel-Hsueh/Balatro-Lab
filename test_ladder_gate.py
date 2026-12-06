import unittest,json
from test_ladder_store import Ladder
from ladder_store import encode,put
class GateGuardTests(unittest.TestCase):
    def setUp(self):
        self.f=Ladder(); self.f.setUp(); self.addCleanup(self.f.doCleanups)
    def evidence(self,n):
        r=self.f.begin(n);d=self.f.s.stage(4);put(d/'gate-result.json',encode(r));return self.f.s,self.f.h,d
    def test_native_fails_closed_at_26(self):
        s,h,d=self.evidence(26);self.assertEqual(s.gate_count(4,h),26)
        with self.assertRaises(ValueError):s.authorize_native(4,h)
        self.assertFalse((d/'frozen').exists())
    def test_no_reuse_after_archive(self):
        s,h,d=self.evidence(25);dest=s.retire_failed(4,h);self.assertTrue((dest/'gate-result.json').is_file())
        with self.assertRaises(ValueError):s.start(4,b'first candidate')
        p=s.start(4,b'materially improved candidate');self.assertNotEqual(h,p['candidate_sha256'])
    def test_passing_cannot_archive_or_skip_live(self):
        s,h,d=self.evidence(29);self.assertTrue(s.authorize_native(4,h))
        with self.assertRaises(ValueError):s.retire_failed(4,h)
        self.assertFalse((d/'frozen').exists())
        with self.assertRaises(ValueError):s.authorize_native(4,'0'*64)
if __name__=='__main__':unittest.main()
