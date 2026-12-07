"""Regression tests for full-episode credit and reusable public policy inputs."""
import unittest
from unittest.mock import patch

import numpy as np
import torch
from jackdaw.core import Game
from jackdaw.engine.actions import SelectBlind
from player_actions import Move, moves
from player_attention import ORDERED_HEAD, PlayerAttention, encode, fresh_model, _cached_layout
from player_observation import project
from player_runner import apply_update, episode


class TrainingFastPath(unittest.TestCase):
    def test_terminal_reward_reaches_every_choice_even_before_trace_window(self):
        # Long synthetic run with no intermediate reward and a forced final step.
        length=130
        class World:
            def __init__(self):self.actions=[]
            def player_view(self,key):
                i=len(self.actions)
                return dict(deck='b_black',stake=1,ante_num=1,round_num=1,hand=[],jokers=[],won=False,
                            tick=i,state='GAME_OVER' if i==length else 'SELECTING_HAND')
            def step(self,a):self.actions.append(a[0])
        class Policy(torch.nn.Module):
            def __init__(self):super().__init__();self.theta=torch.nn.Parameter(torch.zeros(length))
            def forward(self,v,a):
                x=self.theta[v['tick']];return torch.stack((x,0*x))[:len(a)]
        world=World();policy=Policy();acts=[Move('SelectBlind'),Move('SkipBlind')]
        def choices(v,allow_swap):return acts if v['tick']<length-1 else acts[:1]
        with patch('player_runner.Game.new',return_value=world),patch('player_runner.project',side_effect=lambda v:v),patch('player_runner.moves',side_effect=choices):
            stats,[update]=episode(policy,'TEST1234',np.random.default_rng(4),back='b_black',stake=1,
                                    training=True,bill=lambda v,m,n:float(n['state']=='GAME_OVER'))
        expected=[.5 if a=='SelectBlind' else -.5 for a in world.actions[:-1]]+[0.]
        self.assertEqual(stats['steps'],length);self.assertTrue(torch.equal(update,torch.tensor(expected)))

    def test_layout_from_inference_can_be_reused_for_training(self):
        torch.set_num_threads(1);g=Game.new('b_red',1,'LAYOUT01');g.step(SelectBlind());v=project(g.player_view(11));model=fresh_model();acts=moves(v)
        _cached_layout.cache_clear()
        with torch.inference_mode():model.eval()(v,acts)
        model.train()(v,acts).sum().backward();self.assertGreater(_cached_layout.cache_info().hits,0)

    def test_layout_matches_public_refs_for_each_candidate(self):
        g=Game.new('b_magic',1,'LAYOUT02');g.step(SelectBlind());v=project(g.player_view(1));acts=moves(v)
        from player_attention import AREAS, OPS
        _,_,refs=encode(v);starts=tuple(1+refs.get((zone,0),-1) for zone in AREAS)
        ids,p,n,size=PlayerAttention.action_layout(starts,acts)
        for a,op,row,count,scaled in zip(acts,ids.tolist(),p.tolist(),n.tolist(),size.tolist()):
            ix=[1+refs[pos] for pos in a.targets]
            if a.op.startswith('Swap'):
                zone,i=a.targets[0];ix.append(1+refs[zone,i+1])
            self.assertEqual(OPS[op],a.op);self.assertEqual([q for q in row if q],ix)
            self.assertEqual(count[0],max(1,len(ix)));self.assertAlmostEqual(scaled[0],len(ix)/5)

    def test_all_target_slots_and_order_reach_the_candidate_score(self):
        from player_attention import TARGET_SLOTS
        m=fresh_model();d=m.spec.width
        # Rows 1..5 hold distinct scalar features. Swapping any two non-first
        # targets preserves both the first target and the mean (the old summary).
        table=torch.zeros(6,d);table[:,0]=torch.arange(6)*.01
        rows=[[1,2,3,4,5],[1,3,2,4,5],[1,2,4,3,5],[1,2,3,5,4]]
        p=torch.tensor(rows);n=torch.full((4,1),5);ids=torch.zeros(4,dtype=torch.long)
        with torch.no_grad():
            lin=m.head[0];lin.weight.zero_();lin.bias.zero_();m.head[-1].weight[0,0]=1
            for i in range(TARGET_SLOTS):lin.weight[0,(2+i)*d]=i+1
        scores=m._head(table,table[:1],ids,p,n,n/5)
        self.assertTrue(torch.all(scores[1:]<scores[0]))
        table.requires_grad_();m._head(table,table[:1],ids,p,n,n/5)[0].backward()
        self.assertTrue(torch.all(table.grad[1:,0]>0))

    def test_factored_head_and_clipped_update_match_reference(self):
        torch.set_num_threads(1);g=Game.new('b_black',1,'HEADREF1');g.step(SelectBlind());v=project(g.player_view(3));acts=moves(v)
        from attention_spec import AttentionSpec
        from player_attention import AREAS
        m=fresh_model(AttentionSpec(2,4,64),head_kind=ORDERED_HEAD)
        with torch.no_grad():
            m.head[-1].weight.normal_(0,.15);m.head[-1].bias.fill_(.03)
        params=list(m.parameters())
        cat,num,refs=encode(v);x=m.norm((m.symbol(cat)*m.field).sum(1)+m.num(num));z=m.attn(x[None])[0]
        starts=tuple(1+refs.get((zone,0),-1) for zone in AREAS);ids,p,counts,size=PlayerAttention.action_layout(starts,acts)
        pool=torch.cat((z.new_zeros(1,m.spec.width),z))[p]
        ref=m.head(torch.cat((z[0].expand(len(ids),-1),m.ops(ids),pool.flatten(1),size),dim=1)).squeeze(-1)
        got=m(v,acts);self.assertTrue(torch.allclose(got,ref,atol=1e-5,rtol=1e-5))
        g_ref=torch.autograd.grad(ref.log_softmax(0)[5],params);g_got=torch.autograd.grad(got.log_softmax(0)[5],params)
        for a,b in zip(g_got,g_ref):self.assertTrue(torch.allclose(a,b,atol=1e-5,rtol=1e-5))
        # Verify apply_update norm clipping and non-finite rejection.
        m2=fresh_model(AttentionSpec(2,4,64),head_kind=ORDERED_HEAD);m2.load_state_dict(m.state_dict())
        big=[u*500. for u in g_got];big_ref=[u.clone() for u in big]
        apply_update(m,big,.05)
        p2=list(m2.parameters())
        for prm,u in zip(p2,big_ref):prm.grad=u
        torch.nn.utils.clip_grad_norm_(p2,1.,error_if_nonfinite=True)
        with torch.no_grad():torch._foreach_add_(p2,big_ref,alpha=.05)
        for a,b in zip(m.parameters(),m2.parameters()):self.assertTrue(torch.allclose(a,b,atol=1e-6,rtol=1e-6))
        with self.assertRaises(RuntimeError):apply_update(m,[torch.full_like(p,float('nan')) for p in params],.01)

    def test_parallel_minibatch_matches_single_process_minibatch_exactly(self):
        import os
        from pathlib import Path
        from tempfile import TemporaryDirectory
        import lab_experiment as lab
        cfg=lab.DEFAULT|dict(every=6,size=4)
        results=[]
        for workers in (1,4):
            with TemporaryDirectory() as tmp,patch.object(lab,'DATA',Path(tmp)),patch.dict(os.environ,{'BALATRO_LAB_WORKERS':str(workers),'BALATRO_LAB_MINIBATCH':'4','BALATRO_LAB_TORCH_THREADS':'1'}):
                d=lab.selection('b_black',1,'mp')
                lab.save(d/'latest.json',lab.blank_checkpoint('b_black',1,'mp',cfg,lab.DEFAULT_SPEC))
                lab.run('b_black',1,'mp','batch',6)
                cp=lab.checkpoint('b_black',1,'mp')
                results.append(cp)
        a,b=results
        self.assertEqual(a['games'],6);self.assertEqual(a['games'],b['games'])
        self.assertEqual(a['network'],b['network'])
        self.assertEqual(a['history'],b['history'])
        self.assertEqual(a['validation'],b['validation'])

if __name__=='__main__':unittest.main()
