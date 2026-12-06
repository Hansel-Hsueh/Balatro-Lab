import unittest
from lab_trace import append_point, append_block, upgrade_blocks


class Trends(unittest.TestCase):
    def test_complete_training_coverage(self):
        cp={}
        for g in range(1,30168):append_block(cp,g,g,3)
        rows=cp['blocks'];self.assertLessEqual(len(rows),256)
        self.assertEqual((rows[0]['start'],rows[-1]['end'],cp['pending']['n']),(1,30100,67))
        self.assertTrue(all(a['end']+1==b['start'] for a,b in zip(rows,rows[1:])))
        for r in rows:self.assertEqual(r['reward'],(r['start']+r['end'])/2)

    def test_first_point_and_old_partial_resume(self):
        cp={}
        for i in range(1,100):append_block(cp,i,i,1)
        self.assertFalse(cp.get('blocks'));append_block(cp,100,100,1)
        self.assertEqual(cp['blocks'][0]['reward'],50.5);self.assertIsNone(cp['pending'])
        cp=dict(history=[dict(games=i,reward=i,ante=1) for i in range(1,78)],pending=dict(start=1,n=77,reward=sum(range(1,78)),ante=77))
        for i in range(78,101):append_block(cp,i,i,1)
        self.assertEqual([(r['end'],r['reward']) for r in cp['blocks']],[(100,50.5)])
        self.assertIsNone(cp['pending'])

    def test_legacy_fifty_points_merge_only_within_stage_and_carry_last_half(self):
        def row(start,stage,reward):
            return dict(start=start,end=start+49,stage=stage,reward=reward,ante=1.)
        cp=dict(block_size=50,stage=1,blocks=[row(1,0,1),row(51,1,2),row(101,1,4),row(151,1,6)],
                pending=dict(start=201,n=20,reward=140.,ante=20.))
        upgrade_blocks(cp)
        self.assertEqual([(r['start'],r['end'],r['reward']) for r in cp['blocks']],[(1,50,1),(51,150,3)])
        self.assertEqual(cp['pending'],dict(start=151,n=70,reward=440.,ante=70.))
        for i in range(221,251):append_block(cp,i,2,1)
        self.assertEqual((cp['blocks'][-1]['end'],cp['blocks'][-1]['reward']),(250,5.))
        self.assertIsNone(cp['pending'])

    def test_incomplete_legacy_history_not_fabricated(self):
        cp=dict(pending=dict(start=101,n=69,reward=138.,ante=69.))
        append_block(cp,170,7,2)
        self.assertFalse(cp.get('blocks'))
        self.assertEqual(cp['pending'],dict(start=101,n=70,reward=145.,ante=71.))

    def test_validation_uses_seed_count(self):
        rows=[];total=0
        for g in range(1000):
            n=g%8+1;total+=g*n
            rows=append_point(rows,dict(games=g,n=n,wins=1,ante=3,reward=g))
        self.assertLessEqual(len(rows),256);self.assertEqual(rows[0]['start'],0)
        self.assertEqual(rows[-1]['games'],999);self.assertEqual(sum(r['wins'] for r in rows),1000)
        self.assertAlmostEqual(sum(r['reward']*r['n'] for r in rows),total)
