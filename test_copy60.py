import copy,json,unittest
from test_ladder_store import Ladder
from ladder_store import Store,encode,put
class Sixty(unittest.TestCase):
 def setUp(self):
  self.f=Ladder();self.f.setUp();self.addCleanup(self.f.doCleanups)
  self.s=Store(self.f.src,self.f.lab)
 def prep(self,n):
  rep=self.f.begin(n);put(self.s.stage(4)/'gate-result.json',encode(rep));return rep,self.f.h
 def test_excludes_23(self):
  r,h=self.prep(23);self.assertEqual(self.s.gate_count(4,h),23)
  with self.assertRaises(ValueError):self.s.authorize_native(4,h)
 def test_24_but_still_needs_native(self):
  r,h=self.prep(24);self.assertTrue(self.s.authorize_native(4,h))
  with self.assertRaises((ValueError,FileNotFoundError)):self.s.freeze(4,r)
  self.f.finish_live();receipt=self.s.freeze(4,r);self.assertEqual((24,[1,2]),(receipt['wins'],receipt['counts']))
 def test_threshold_converts_without_replacing_a_panel(self):
  r,h=self.prep(26);old=Store(self.f.src,self.f.lab,minimum=28)
  with self.assertRaises(ValueError):old.authorize_native(4,h)
  self.assertEqual(old.gate_count(4,h),self.s.gate_count(4,h));self.assertTrue(self.s.authorize_native(4,h))
if __name__=='__main__':unittest.main()
