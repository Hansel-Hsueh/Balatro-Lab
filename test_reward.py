import unittest
from train import Reward,seed_for
from agent import visible
def view(a=1,b='BOSS',chips=0,target=600,state='SELECTING_HAND',won=False):
    return dict(ante_num=a,round={'chips':chips},state=state,won=won,blinds={'active':dict(type=b,status=('DEFEATED' if state=='ROUND_EVAL' else 'CURRENT'),score=target)})
class RewardTests(unittest.TestCase):
    def test_score_credits_only_new_progress(self):
        f=Reward();p=view()
        self.assertAlmostEqual(f.step(p,'play',view(chips=150))[2],.005/4)
        self.assertEqual(f.step(p,'play',view(chips=150))[2],0)
        self.assertAlmostEqual(f.step(view(chips=150),'play',view(chips=60000,state='ROUND_EVAL'))[2],.005*3/4)
        self.assertEqual(f.step(p,'play',view(chips=60001,state='ROUND_EVAL')),(0,0,0))
    def test_no_free_points(self):
        f=Reward()
        for action in ('select','skip','rearrange','cash_out','discard','reroll','buy'):
            self.assertEqual(f.step(view(),'{}'.format(action),view(chips=900)),(0,0,0))
        self.assertEqual(f.step(view(),'play',view(state='GAME_OVER')),(0,0,0))
    def test_whole_budget_and_final_once(self):
        f=Reward();s=[0,0,0]
        for a in range(1,9):
            for b in ('SMALL','BIG','BOSS'):
                w=a==8 and b=='BOSS'
                # The after-state can already be the next ante and a different target.
                parts=f.step(view(a,b),'play',view(a+int(b=='BOSS'),b,9000,target=1e20,state='ROUND_EVAL',won=w))
                s=[x+y for x,y in zip(s,parts)]
        for x,y in zip(s,(1,.28,.12)):self.assertAlmostEqual(x,y)
        self.assertEqual(f.step(view(8),'play',view(8,chips=90000,state='GAME_OVER',won=True)),(0,0,0))
    def test_hidden_info(self):
        d={'state':'SELECTING_HAND','cards':{'cards':[{'key':'future'}]},'seed':'secret','hand':{'cards':[{'state':{'hidden':True},'key':'S_A','value':{'suit':'S','rank':'A'}}]}}
        s=visible(d);d['cards']={};d['seed']='another';d['hand']['cards'][0].update(key='H_3',value={'suit':'H','rank':'3'})
        self.assertEqual(s,visible(d));self.assertNotIn('seed',s);self.assertNotIn('cards',s)
    def test_disjoint_panels(self):
        t={seed_for('TRAIN',i) for i in range(1152)};h={seed_for('HOLDOUT',i) for i in range(256)}
        self.assertEqual((len(t),len(h)),(1152,256));self.assertFalse(t&h)
if __name__=='__main__':unittest.main()
