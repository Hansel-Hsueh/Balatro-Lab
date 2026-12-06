import unittest, math
from test_reward import view
from reward_v2 import AnteRewards


class FrontierTests(unittest.TestCase):
    def test_single_vs_two(self):
        r=AnteRewards();q=view(b='SMALL')
        self.assertEqual(r.step(q,'play',view(b='SMALL',chips=450)).surplus,0)
        self.assertEqual(r.step(view(b='SMALL',chips=450),'play',view(b='SMALL',chips=900)).surplus,0)
        self.assertAlmostEqual(AnteRewards().step(q,'play',view(chips=900)).surplus,.001*math.log2(1.5))
    def test_shared_frontier(self):
        r=AnteRewards();s=r.step(view(b='SMALL'),'play',view(chips=1200))
        self.assertEqual((s.progress,s.surplus),(.005,.001))
        s=r.step(view(b='BIG',target=900),'play',view(chips=1800));self.assertEqual((s.progress,s.surplus),(0,0))
        s=r.step(view(target=1200),'play',view(a=2,chips=9999999,state='ROUND_EVAL'));self.assertEqual((s.boss,s.progress,s.surplus),(.04,0,.001))
        self.assertEqual(r.step(view(target=1200),'play',view(chips=9999999,state='ROUND_EVAL')),(0,0,0,0))
    def test_budget_and_final(self):
        r=AnteRewards();s=[0]*4
        for a in range(1,9):
            for b in ('SMALL','BIG','BOSS'):
                f=r.step(view(a,b),'play',view(a+int(b=='BOSS'),b,10**8,state='ROUND_EVAL',won=(a==8 and b=='BOSS')))
                s=[x+y for x,y in zip(s,f)]
        for x,y in zip(s,(1,.28,.04,.016)):self.assertAlmostEqual(x,y)
        f=AnteRewards().step(view(8),'play',view(9,chips=10000,won=True,state='ROUND_EVAL'));self.assertEqual((f.win,f.boss,f.surplus),(1.,0.,0.))
        self.assertEqual(r.boss_onehand,r.boss_seen)
    def test_game_over_flag_does_not_pay(self):
        f=AnteRewards().step(view(8,target=1_200_000),'play',view(8,chips=511735,won=True,state='GAME_OVER'))
        self.assertEqual((f.win,f.boss,f.surplus),(0.,0.,0.))
        f=AnteRewards().step(view(8,target=400000),'play',view(9,chips=416126,won=True,state='ROUND_EVAL'))
        self.assertEqual(f.win,1.)
        a=view(8,target=400000);a['jokers']=[{'key':'j_mr_bones'}]
        b=view(9,chips=120000,won=True,state='ROUND_EVAL')
        self.assertEqual(AnteRewards().step(a,'play',b).win,1.)
        self.assertEqual(AnteRewards().step(view(8,target=400000),'play',b).win,0.)
    def test_no_reward_on_skips_or_cross_blind(self):
        r=AnteRewards()
        for m in ('skip','discard','cash_out','buy','reroll','select'):
            self.assertEqual(r.step(view(b='BIG'),'{}'.format(m),view(chips=10**8)),(0,0,0,0))
        self.assertFalse(r.boss_seen)

if __name__=='__main__':unittest.main()
