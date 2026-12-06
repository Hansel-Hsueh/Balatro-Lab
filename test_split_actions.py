"""Split rankings and action-bound ordering, on public views and disposable games."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from jackdaw.core import Game, IllegalActionError
from jackdaw.engine.actions import SelectBlind

import lab_experiment as lab
import lab_server as server
import opening_pretrain as teacher
from player_actions import Move, moves
from player_attention import fresh_model, dump, restore, ORDERED_HEAD, SPLIT_HEAD
from player_choice import families, joint_logits, choose
from player_observation import project
from player_order import order_groups, choose_order, submit_ordered
from player_runner import episode


def game(keys=()):
    g=Game.new('b_black',1,'SPLIT123');g.step(SelectBlind())
    if keys:g.debug_set_hand([g.debug_add(k) for k in keys])
    return g


def play(*cards):return Move('PlayHand',tuple(('hand',i) for i in cards))


class SplitActions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_teacher_changes_only_play_ranking_and_not_family_mass(self):
        m=fresh_model();self.assertEqual(m.head_kind,SPLIT_HEAD)
        g=game();v=project(g.player_view(7));g.debug_add('j_four_fingers');w=project(g.player_view(7))
        with torch.no_grad():
            m.discard_head[-1].weight.fill_(.11);m.family_gate.weight.mul_(0).add_(.02)
            m.family_gate.bias.copy_(torch.tensor([-.2,.1,.4]))
        def inspect(view):
            a=moves(view);p=m(view,a).softmax(0)
            dis=[i for i,x in enumerate(a) if x.op=='Discard'];pl=[i for i,x in enumerate(a) if x.op=='PlayHand']
            return p[pl]/p[pl].sum(),p[dis],torch.stack([p[ix].sum() for _,ix in families(a)])
        with torch.no_grad():before=[inspect(s) for s in (v,w)]
        old={k:p.detach().clone() for k,p in m.named_parameters() if not k.startswith('head.')}
        with patch.object(teacher,'PROBES',2):
            self.assertTrue(teacher.warmup(m,'b_black',1,None,lambda:False,lambda _:None,total=32,batch=4))
        for k,p in m.named_parameters():
            if k in old:self.assertTrue(torch.equal(old[k],p),k)
        with torch.no_grad():
            for s,(p0,d0,mass0) in zip((v,w),before):
                p,d,mass=inspect(s)
                self.assertGreater((p-p0).abs().max().item(),1e-6)
                torch.testing.assert_close(d,d0,atol=1e-7,rtol=1e-6)
                torch.testing.assert_close(mass,mass0,atol=1e-6,rtol=1e-6)

    def test_hierarchical_sampling_logp_and_greedy_after_rejection(self):
        actions=[play(0),Move('Discard'),play(1),play(2),Move('UseConsumable')]
        raw=torch.tensor([.4,1.,.4,.4,-100.],requires_grad=True);gate=torch.tensor([.1,0.,-.3],requires_grad=True)
        rng=np.random.default_rng(7)
        for keep in ([0,1,2,3,4],[0,2,3,4],[1,4],[4]):
            rows=families([actions[i] for i in keep]);flat=joint_logits(raw[keep],gate,rows).log_softmax(0)
            for _ in range(12):
                j,lp=choose(raw[keep],gate,rows,True,rng)
                if len(keep)==1:self.assertIsNone(lp);continue
                torch.testing.assert_close(lp,flat[j])
                kwargs=dict(retain_graph=True,allow_unused=True,materialize_grads=True)  # a singleton family has zero within-family gradient
                for a,b in zip(torch.autograd.grad(lp,(raw,gate),**kwargs),torch.autograd.grad(flat[j],(raw,gate),**kwargs)):
                    torch.testing.assert_close(a,b)
        # Joint MAP would be discard; our greedy policy chooses the type first.
        j,_=choose(raw,gate,families(actions),False,rng);self.assertEqual(actions[j].op,'PlayHand')

    def test_public_groups_and_physical_scoring_order(self):
        g=game(('H_A','D_2','S_A','C_2'));v=project(g.player_view(7));move=play(0,1,2,3)
        self.assertFalse(any(a.op=='SwapHandRight' for a in moves(v)))
        self.assertTrue(any(a.op=='SwapHandRight' for a in moves(v,legacy_hand_swap=True)))
        self.assertFalse(order_groups(v,move));self.assertFalse(order_groups(v,Move('Discard',move.targets)))
        g.debug_add('j_hanging_chad');v=project(g.player_view(7));groups=order_groups(v,move)
        self.assertEqual(groups,((0,1,2,3),))
        p=torch.tensor([1.,2.,0.,-.5]);layout,_=choose_order(p,groups,False,None)
        self.assertEqual(layout,(1,0,2,3))
        for order,expected in [((),136),(layout,100)]:
            h=g.clone();real,info=submit_ordered(h,move,order);self.assertEqual(h.chips,expected)
            self.assertEqual(real.trace()[1]['cards'],list(order or range(4)))
            self.assertEqual(info.get('order_swaps',0),int(bool(order)))

    def test_held_order_and_death(self):
        g=game(('H_A','S_K','C_Q','D_7'));g.debug_add('j_baron');g.debug_add('j_shoot_the_moon')
        v=project(g.player_view(7));self.assertIn(Move('SwapJokersRight',(('jokers',0),)),moves(v));self.assertEqual(order_groups(v,play(0)),((1,2,3),))
        for layout,chips in [((),232),((0,2,1,3),336)]:
            h=g.clone();submit_ordered(h,play(0),layout);self.assertEqual(h.chips,chips)
        g=game(('H_A','C_2','D_K','S_7'));g.debug_add('c_death');target=Move('UseConsumable',(('consumables',0),('hand',0),('hand',1)))
        self.assertEqual(order_groups(project(g.player_view(7)),target),((0,1),))
        for layout,rank in [((),'2'),((1,0,2,3),'Ace')]:
            h=g.clone();real,_=submit_ordered(h,target,layout)
            self.assertEqual([c['rank'] for c in project(h.player_view(7))['hand'][:2]],[rank,rank]);self.assertEqual(real.targets[0],('consumables',0))

    def test_order_log_probability_and_rl_credit_are_real(self):
        p=torch.tensor([.7,-.3,1.2,.1],requires_grad=True);rng=np.random.default_rng(8)
        layout,lp=choose_order(p,((0,2),(1,3)),True,rng);layout=layout or tuple(range(4))
        ref=sum(p[list(g)].log_softmax(0)[g.index(layout[g[0]])] for g in ((0,2),(1,3)))
        torch.testing.assert_close(lp,ref);torch.testing.assert_close(torch.autograd.grad(lp,p)[0],torch.autograd.grad(ref,p)[0])
        g=game(('H_A','D_2','S_A','C_2'));g.debug_add('j_hanging_chad');g.debug_set(hands=1)
        m=fresh_model();seen=[]
        with patch('player_runner.Game.new',return_value=g),patch('player_runner.moves',return_value=[play(0,1,2,3)]):
            stats,u=episode(m,'TEST',rng,back='b_black',stake=1,training=True,bill=lab.Bill(lab.DEFAULT),observe=lambda *step:seen.append(step))
        self.assertEqual((len(seen),stats['steps'],seen[0][1]),(1,1,'play'))
        grads=dict(zip(dict(m.named_parameters()),u));self.assertGreater(grads['order_head.2.weight'].abs().sum().item(),0.)

    def test_refused_partial_order_is_restored_before_original_action(self):
        class World:
            def __init__(self):self.slots=list(range(3));self.count=0;self.play=None
            def step(self,a):
                if a[0]=='SwapHandRight':
                    self.count+=1
                    if self.count==2:raise IllegalActionError('blocked')
                    j=a[1];self.slots[j],self.slots[j+1]=self.slots[j+1],self.slots[j]
                else:self.play=[self.slots[j] for j in a[1]]
        world=World();move=play(0,1,2);real,info=submit_ordered(world,move,(2,1,0))
        self.assertEqual((real,world.play,world.slots),(move,[0,1,2],[0,1,2]));self.assertEqual(info['order_fallback'],'rejected')

    def test_explicit_upgrade_preserves_old_checkpoint_and_branch_semantics(self):
        g=game();v=project(g.player_view(7));a=[x for x in moves(v) if x.op=='PlayHand']
        old=fresh_model(head_kind=ORDERED_HEAD)
        with torch.no_grad():old.head[-1].weight.fill_(.12);before=old(v,a)
        with TemporaryDirectory() as tmp,patch.object(lab,'DATA',Path(tmp)),patch.object(server,'EXP',None):
            ident=dict(back='b_black',stake=1,slot='migrate');d=lab.selection(**ident)
            cp=lab.blank_checkpoint(**ident,cfg=lab.DEFAULT,spec=old.spec);cp.update(network=dump(old),games=25,stage=3);lab.save(d/'latest.json',cp)
            rev=server.slot_revision(d);source=lab.read_json(d/'latest.json')
            with self.assertRaises(ValueError):server.experiment_action('upgrade_split',ident)
            server.experiment_action('upgrade_split',ident|dict(confirm_upgrade=ident|dict(revision=rev)))
            new=lab.checkpoint(**ident);m=restore(new['network']);self.assertEqual((new['games'],new['stage'],m.head_kind),(25,4,SPLIT_HEAD))
            self.assertEqual(lab.read_json(next(d.glob('before-split-*.json'))),source)
            with torch.no_grad():torch.testing.assert_close(m(v,a),before,atol=0,rtol=0)
            self.assertEqual(dump(restore(cp['network'])),cp['network'])


if __name__=='__main__':unittest.main()
