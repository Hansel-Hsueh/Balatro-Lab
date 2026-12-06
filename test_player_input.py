"""Metamorphic and end-to-end tests on disposable simulator games; no live saves."""
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np
import torch
from jackdaw.core import Game
from jackdaw.engine.actions import SelectBlind, PlayHand, CashOut, OpenBooster, SwapJokersRight
import lab_experiment as lab
from player_actions import Move, moves
from player_attention import encode, fresh_model, dump, restore
from player_observation import project, tokens
from player_runner import episode, apply_update
from lab_trace import Tape


def deal():
    g=Game.new('b_red',1,'OBSDEMO1');g.step(SelectBlind());return g

def inputs(p):
    v=project(p);cat,num,refs=encode(v)
    return tokens(v),moves(v),cat.tolist(),num.tolist(),refs

class VisibleInputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_same_information_set_different_real_hidden_state(self):
        # Snapshots only in this test, to construct two genuinely different worlds.
        d=deal().to_dict();d['areas']['hand'][0]['facing']='back';d['areas']['hand'][1]['facing']='back'
        g=Game.from_dict(d);a=g.player_view(17)
        d['areas']['hand'][0],d['areas']['hand'][1]=d['areas']['hand'][1],d['areas']['hand'][0]
        d['areas']['deck'].reverse();h=Game.from_dict(d);b=h.player_view(123456)
        self.assertNotEqual(g.state_hash(),h.state_hash());self.assertNotEqual(a['hand'][2]['id'],b['hand'][2]['id'])
        self.assertEqual(inputs(a),inputs(b));self.assertEqual(project(a)['hand'][0],dict(hidden=True,forced=False))
        # Same nontrivial logits too, not just equal outputs of the zero-initialized head.
        m=fresh_model();v=project(a);w=project(b)
        with torch.no_grad():
            m.head[-1].weight.fill_(.123);self.assertTrue(torch.equal(m(v,moves(v)),m(w,moves(w))))

    def test_no_incidental_or_future_fields(self):
        p=deal().player_view(23);p['hand'][0]['face_down']=True;before=inputs(p)
        p['seed']='private';p['rng']=[1,42];p['draw_order']=['S_A'];p['shop']={'jokers':[{'face_down':False,'key':'j_blueprint'}]}
        p['hand'][0].update(key='m_glass',suit='Diamonds',seal='Red',cost=999,ability={'mult':999},id=123,stickers={'rental':True})
        p['deck'].reverse();p['deck'][0]['remaining']=not p['deck'][0]['remaining']
        p['current_round']['idol_card']={'rank':'Ace','suit':'Diamonds'};p['hands']['Flush Five']['mult']=333
        p['hand'][1]['ability']['peek_next_roll']=57
        self.assertEqual(inputs(p),before)
        p['hand'].append({'face_down':True});self.assertNotEqual(inputs(p),before)  # slot is not padding

    def test_seal_stickers_growth_target_slots_reach_tensors(self):
        g=deal();g.debug_add('j_green_joker',rental=True,perishable=4);g.debug_add('j_ancient')
        p=g.player_view(21);v=project(p);cat,num,_=encode(v)
        self.assertTrue(v['jokers'][0]['rental']);self.assertEqual(v['jokers'][0]['perish_tally'],4)
        self.assertEqual(v['jokers'][1]['target_suit'],p['current_round']['ancient_card']['suit'])
        for zone,idx,attr,val in [('hand',0,'seal','Red'),('jokers',0,'edition','negative')]:
            q=copy.deepcopy(p);q[zone][idx][attr]=val;self.assertFalse(torch.equal(encode(project(q))[0],cat))
        q=copy.deepcopy(p);q['jokers'][0]['ability']['mult']+=7;self.assertFalse(torch.equal(encode(project(q))[1],num))
        self.assertIn(Move('SwapJokersRight',(('jokers',0),)),moves(v));g.step(SwapJokersRight(0));self.assertNotEqual(tokens(v),tokens(project(g.player_view(21))))

    def test_public_deck_and_stone(self):
        g=deal();g.debug_add('H_3',enhancement='m_stone',seal='Blue');p=g.player_view(17);v=project(p)
        self.assertEqual(sum(x['count'] for x in v['catalog']),53);self.assertEqual(sum(x['remaining'] for x in v['catalog']),p['deck_size'])
        self.assertTrue(all('rank' not in x and 'suit' not in x for x in v['catalog']+v['hand'] if x.get('key')=='m_stone'))
        a=inputs(p);p['deck'].reverse();self.assertEqual(a,inputs(p))

    def test_catalogue_phase_history_and_slots(self):
        g=deal();g.debug_add('c_empress');v=project(g.player_view(1));self.assertIn(Move('UseConsumable',(('consumables',0),('hand',1),('hand',4))),moves(v))
        g.debug_set(chips=9999,money=100);g.step(PlayHand((0,)));g.step(CashOut());v=project(g.player_view(1));self.assertTrue(v['shop']);self.assertTrue(v['packs']);self.assertFalse(v['pack']);self.assertTrue(all('cost' in c for c in v['shop']))
        g.step(OpenBooster(0));v=project(g.player_view(1));self.assertFalse(v['shop']);self.assertTrue(v['pack']);self.assertGreater(v['opened']['choices_remaining'],0)
        p=g.player_view(2);p['hands']['Pair']['played_this_round']=2;p['vouchers']=['v_clearance_sale'];p['tags']=['tag_double'];p['blind']={'eye_hands':['Pair'],'mouth_hand':'Pair'};v=project(p)
        self.assertEqual(v['hands']['Pair']['played_this_round'],2);self.assertEqual(v['current']['mouth_hand'],'Pair');self.assertTrue(v['hands']['Pair']['eye_used']);self.assertIn(('tag',{'key':'tag_double','slot':0}),tokens(v));self.assertIn(('redeemed',{'key':'v_clearance_sale'}),tokens(v))

    def test_policy_gradient_and_safe_roundtrip(self):
        # Local diagnostic only: an in-memory gradient/serialization check.
        m=fresh_model();v=project(deal().player_view(2));a=moves(v);self.assertEqual(m(v,a).detach().unique().numel(),1)
        b=lab.Bill(lab.DEFAULT);r,u=episode(m,'PUBTEST1',np.random.default_rng(4),back='b_blue',stake=2,bill=b,training=True)
        self.assertGreater(b.chips,0);apply_update(m,u,.02);got=m(v,a).detach();self.assertGreater(got.std().item(),0)
        self.assertTrue(torch.equal(restore(dump(m))(v,a).detach(),got))
        with self.assertRaises(ValueError):restore({'architecture':'other','f32':'AA=='})

    def test_workbench_validation_is_read_only_and_trace_is_public(self):
        with TemporaryDirectory() as d,patch.object(lab,'DATA',Path(d)):
            dest=lab.selection('b_red',1);cp=lab.checkpoint('b_red',1);cp['config']['size']=1;lab.save(dest/'latest.json',cp)
            lab.run('b_red',1,'main','validate',1);after=lab.checkpoint('b_red',1);self.assertEqual(after['games'],0);self.assertIsNone(after['network'])
            rows=json.loads((dest/'validation.json').read_text(encoding='utf8'))['rows'];self.assertTrue(rows[0]['last_input']);self.assertNotIn('"seed"',json.dumps(rows[0]['last_input']))
            with self.assertRaises(ValueError):lab.clean_checkpoint(cp|{'format':'balatro-neutral/2'})

if __name__=='__main__':unittest.main()
