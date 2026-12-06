import copy
import unittest
from unittest.mock import patch
import numpy as np
import torch
from jackdaw.core import Game
from jackdaw.engine.actions import SelectBlind
from lab_experiment import DEFAULT,Bill,config
from opening_assist import basic_score,eligible,play_scores
from opening_pretrain import teacher_loss
from player_actions import moves
from player_attention import fresh_model
from player_observation import project
from player_runner import episode


class OpeningAssistTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);g=Game.new('b_black',1,'HSU5VBJG');g.step(SelectBlind());self.v=project(g.player_view(81))

    def test_plain_hand_ranking_uses_only_scoring_cards(self):
        v=self.v;actions=moves(v);scores=play_scores(v,actions);self.assertTrue(scores)
        self.assertEqual(max(scores.values()),280)
        cards=[dict(rank=r,suit=s) for r,s in [('Ace','Hearts'),('Ace','Spades'),('3','Diamonds'),('7','Clubs'),('King','Hearts')]]
        self.assertEqual(basic_score(cards,v['hands'],range(5)),64)
        cards=[dict(rank=r,suit='Clubs') for r in ('Ace','2','3','4','5')]
        self.assertEqual(basic_score(cards,v['hands'],range(5)),(100+11+2+3+4+5)*8)

    def test_fails_closed_on_hidden_modified_or_out_of_scope(self):
        for key,val in [('hidden',True),('perma_bonus',1),('key','m_stone'),('seal','Red'),('debuff',True)]:
            v=copy.deepcopy(self.v);v['hand'][0][key]=val;self.assertIsNone(play_scores(v,moves(v)))
        for change in [dict(jokers=[{}]),dict(ante_num=2),dict(deck='b_plasma'),dict(state='SHOP')]:self.assertFalse(eligible(self.v|change))
        v=copy.deepcopy(self.v);v['blinds']['Small']['status']='DEFEATED';self.assertFalse(eligible(v))

    def test_same_scoring_pair_with_or_without_kickers_are_both_best(self):
        g=Game.new('b_black',1,'KICKERT1');g.step(SelectBlind())
        g.debug_set_hand([g.debug_add(key) for key in ('S_K','H_K','C_2','D_4','C_7','D_8','S_J','H_9')])
        v=project(g.player_view(17));actions=moves(v);scores=play_scores(v,actions)
        self.assertEqual(max(scores.values()),60)
        for ix in ((0,1),(0,1,2,3,4)):
            i=next(i for i in scores if tuple(t for _,t in actions[i].targets)==ix)
            clone=g.clone();clone.step(actions[i].engine())
            self.assertEqual(clone.chips-g.chips,60);self.assertEqual(scores[i],60)

    def test_supervision_only_compares_plays(self):
        x=torch.zeros(5,dtype=torch.double,requires_grad=True)
        scores={0:1,2:3,4:3}
        teacher_loss(x,scores).backward()
        self.assertTrue(torch.allclose(x.grad,torch.tensor([1/3,0,-1/6,0,-1/6],dtype=torch.double)))

    def test_ties_constrain_total_mass_not_how_it_is_split(self):
        scores={0:16,1:60,2:60}
        def loss(weights):return teacher_loss(torch.tensor(weights,dtype=torch.double).log(),scores).item()
        self.assertAlmostEqual(loss([1,1,7]),loss([1,4,4]))
        self.assertAlmostEqual(loss([1,7,1]),-np.log(8/9))
        self.assertGreater(loss([4,2,3]),loss([1,1,7]))
        x=torch.tensor([3.,0.,-2.],requires_grad=True)
        no_signal=teacher_loss(x,{0:60,1:60,2:60});no_signal.backward()
        self.assertEqual(no_signal.item(),0.);self.assertTrue(torch.equal(x.grad,torch.zeros_like(x)))

    def test_legacy_off_bool_and_validation_never_assisted(self):
        self.assertIs(config({k:v for k,v in DEFAULT.items() if k!='opening_assist'})['opening_assist'],False)
        with self.assertRaises(ValueError):config(DEFAULT|{'opening_assist':1})
        with patch('opening_pretrain.play_scores',side_effect=AssertionError('normal play called teacher')):
            for training in (False,True):
                episode(fresh_model(),'VTEST123',np.random.default_rng(2),back='b_black',stake=1,bill=Bill(DEFAULT|{'opening_assist':True}),training=training)

if __name__=='__main__':unittest.main()
