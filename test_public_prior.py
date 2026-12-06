"""Public information, local supervision, gate, and prior workbench lifecycle. No real saves."""
from copy import deepcopy
from math import comb
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch
from jackdaw.core import Game
from jackdaw.engine.actions import SelectBlind

import lab_experiment as lab
import lab_server as server
import opening_mastery as course
from opening_pretrain import opening
from player_actions import moves,Move
from player_attention import fresh_model,restore,dump,PRIOR_HEAD,SPLIT_HEAD,parameter_count
from player_choice import families
from player_observation import project
from player_order import order_groups
from player_preview import PublicHints,next_plain_opportunity
from player_runner import episode,apply_update
from train import seed_for


def model():return fresh_model(head_kind=PRIOR_HEAD)

def play(*ix):return Move('PlayHand',tuple(('hand',i) for i in ix))

def fixed_game(keys,jokers=()):
    g=Game.new('b_red',1,'PRIOR123');g.step(SelectBlind())
    g.debug_set_hand([g.debug_add(key,enhancement=enh) if enh else g.debug_add(key) for key,enh in keys])
    for j in jokers:g.debug_add(j)
    return g


class PublicPriorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_public_panel_matches_actual_scoring_faces_including_passive_rules(self):
        # Jackdaw is an independent referee here only, never a preview oracle at decision time.
        for i in range(16):
            jokers=[j for bit,j in enumerate(('j_four_fingers','j_shortcut','j_smeared','j_splash')) if i&(1<<bit)]
            g=fixed_game([('H_A','m_wild'),('C_A','m_stone'),('H_2',None),('H_4',None),('C_5',None),('D_4',None),('S_K',None),('C_8',None)],jokers)
            v=project(g.player_view(7));ph=PublicHints(v);tested=0
            for a in moves(v):
                if a.op!='PlayHand':continue
                ix=tuple(p for _,p in a.targets);hint=ph.play(ix)
                if hint is None:continue
                kind,scored=g.scoring_cards(ix)
                self.assertEqual((hint.kind,hint.rank_chips),(kind,sum(ph.nom[j] for j in scored)))
                self.assertEqual((hint.chips,hint.mult),(v['hands'][kind]['chips'],v['hands'][kind]['mult']));tested+=1
            self.assertGreater(tested,200)

    def test_draw_odds_are_public_and_hidden_inputs_fail_closed(self):
        _,_,v,_=opening('b_anaglyph',5,'T1N8C3U3');hint=PublicHints(v)
        keep=[i for i,c in enumerate(v['hand']) if c['suit']!='Hearts']
        self.assertEqual(len(keep),4);row=hint.discard(keep)
        from player_preview import SUITS
        i=1+3*SUITS.index('Hearts');self.assertEqual(row[0],1)
        self.assertAlmostEqual(row[i+2],1-comb(35,4)/comb(44,4))
        g=Game.new('b_blue',1,'TESTHIDE');g.step(SelectBlind());p=g.player_view(42);p['hand'][0]['face_down']=True
        w=project(p);h=PublicHints(w);self.assertIsNone(h.play((0,1)))
        self.assertEqual(h.discard((2,4))[0],0.);self.assertIsNone(next_plain_opportunity(w))
        p['hand'][0].update(rank='King',suit='Spades',seal='Red');p['deck'].reverse()
        other=project(p);self.assertEqual(w,other)
        m=model().eval();a=moves(w)
        with torch.no_grad(),patch.object(Game,'scoring_cards',side_effect=AssertionError('private preview')),patch.object(Game,'clone',side_effect=AssertionError('trial play')):
            self.assertTrue(torch.equal(m(w,a),m(other,a)))

    def test_real_mastery_is_local_and_policy_can_override_immediate_score(self):
        m=model();old={k:p.detach().clone() for k,p in m.named_parameters()};state={}
        self.assertTrue(course.warmup(m,None,lambda:False,state.update,batch=8));self.assertEqual(course.clean_progress(state),state)
        changed={k for k,p in m.named_parameters() if not torch.equal(p.detach(),old[k])}
        self.assertEqual(changed,{'forecast.calibrate.weight'})
        _,_,v,a=opening('b_anaglyph',5,'AP7UWD5G')
        with torch.no_grad():
            rank,pred=m.mastery_outputs(v,a);j=int(rank.argmax());hint=PublicHints(v).play(tuple(i for _,i in a[j].targets))
            self.assertEqual(hint.kind,'Flush');self.assertAlmostEqual(float(pred[j].expm1()),308,places=2)
            self.assertTrue(torch.equal(rank,m(v,a)));self.assertTrue(torch.equal(rank,restore(dump(m))(v,a)))
            m.play_weight.bias.fill_(-1.)  # policy tradeoff, NOT a different chip forecast
            altrank,altpred=m.mastery_outputs(v,a);self.assertNotEqual(int(altrank.argmax()),j);self.assertTrue(torch.equal(pred,altpred))

    def test_per_role_attention_and_masked_category_gate(self):
        m=model();g=fixed_game([('H_A',None),('D_A',None),('H_2',None),('C_2',None)],['j_joker','j_hanging_chad']);g.debug_add('c_death')
        v=project(g.player_view(7));ac=moves(v);ctx=m.board_context(v);raw,gate,groups=m.decision_scores(ctx,ac,True)
        self.assertEqual([k for k,_ in groups],[0,1,2,3]);self.assertEqual(groups,families(ac,separate_items=True))
        self.assertTrue(all(ac[j].op=='UseConsumable' for j in groups[2][1]))
        self.assertGreater(len(ctx.discard_memory),len(ctx.play_memory));self.assertEqual(gate.shape,(4,))
        for excluded in ('Discard','UseConsumable'):
            keep=[a for a in ac if a.op!=excluded];probs=m(v,keep).softmax(0);gg=families(keep,separate_items=True)
            np.testing.assert_allclose([probs[ix].sum().item() for _,ix in gg],1/len(gg),atol=1e-6)
        # Gate compares branches but doesn't differentiate through their proposals.
        self.assertIsNone(torch.autograd.grad(gate.sum(),m.discard.query.weight,allow_unused=True)[0])
        # Shop / non-hand phases do not get any fixed price/rarity or category priority.
        shop=[Move('NextRound'),Move('Reroll')];raw,gate,_=m.decision_scores(ctx,shop,False);self.assertIsNone(gate);self.assertEqual(raw.tolist(),[0.,0.])

    def test_score_and_draw_labels_have_no_actor_or_reward_gradient(self):
        for joker in (False,True):
            m=model();g=fixed_game([('S_A',None),('D_2',None),('C_3',None),('H_4',None)],['j_joker'] if joker else [])
            g.debug_set(hands=1);seen=[]
            def only(v,allow_swap):
                if not joker and v['round']['discards_used']==0:return [Move('Discard',(('hand',1),))]
                return [play(1 if joker else 0)]
            with patch('player_runner.Game.new',return_value=g),patch('player_runner.moves',only):
                _,u=episode(m,'IGNORED',np.random.default_rng(8),back='b_red',stake=1,bill=lambda *_:0.,training=True,observe=lambda v,op,a,n,r:seen.append((op,a,r)))
            changed=[k for (k,_),grad in zip(m.named_parameters(),u) if grad.abs().max().item()>0]
            self.assertTrue(changed);self.assertTrue(all(k.startswith('forecast.effect.' if joker else 'draw_forecast.') for k in changed),changed)
            self.assertTrue(all(r==0 for _,_,r in seen));last=seen[-1][1];self.assertIn('forecast_chips',last)
            if joker:self.assertGreater(last['actual_chips'],last['forecast_chips'])
            else:self.assertIn('next_plain_best',seen[0][1]);self.assertEqual(last['hand_hint']['kind'],'High Card')

    def test_state_baseline_subtracts_only_from_actor_return(self):
        def update(baseline):
            m=model();m.value[-1].bias.data.fill_(baseline);g=fixed_game([('C_2',None),('S_A',None)]);g.debug_set(hands=1)
            with patch('player_runner.Game.new',return_value=g),patch('player_runner.moves',return_value=[play(0),play(1)]):
                _,u=episode(m,'IGNORED',np.random.default_rng(1),back='b_red',stake=1,bill=lambda *_:1.,training=True)
            return dict(zip(dict(m.named_parameters()),u))
        uncentered,centered=update(0),update(.5);key='play.utility.weight'
        self.assertGreater(uncentered[key].norm(),0);torch.testing.assert_close(centered[key],uncentered[key]*.5)
        self.assertGreater(centered['value.2.bias'].item(),0.)

    def test_accepted_order_forecast_uses_reordered_public_board(self):
        g=fixed_game([('H_A',None),('D_2',None),('S_A',None),('C_2',None)],['j_hanging_chad'])
        v=project(g.player_view(5));move=play(0,1,2,3);layout=(1,0,2,3);m=model().eval()
        with torch.no_grad():
            m.order_switch.bias.fill_(8.);m.forecast.effect.out.weight.fill_(1.)
            alt=m.board_context(dict(v,hand=[v['hand'][i] for i in layout]))
            expected=m.play_outputs(alt,[move])[1][0].expm1().item()
        rows=[]
        class Finished(Exception):pass
        def stop(v,op,args,n,r):rows.append(args);raise Finished
        with (patch('player_runner.Game.new',return_value=g),patch('player_runner.moves',return_value=[move,play(1)]),
              patch('player_runner.choose',return_value=(0,None)),patch.object(m,'order_priority',return_value=torch.tensor([0.,1.,-1.,-2.])),
              patch.object(m,'_play_features',wraps=m._play_features) as features,self.assertRaises(Finished)):
            episode(m,'IGNORED',np.random.default_rng(8),back='b_red',stake=1,bill=lambda *_:0.,observe=stop)
        self.assertEqual(rows[0]['hand_order'],list(layout));self.assertAlmostEqual(rows[0]['forecast_chips'],expected,delta=.006)
        self.assertEqual(rows[0]['actual_chips'],g.chips)
        self.assertEqual([len(c.args[1]) for c in features.call_args_list],[2,1])  # no replay re-encoding

    def test_unobserved_validation_does_not_build_unused_context_or_labels(self):
        g=fixed_game([('H_2',None),('C_3',None)]);g.debug_set(hands=1);m=model()
        with (patch('player_runner.Game.new',return_value=g),patch('player_runner.moves',return_value=[play(0)]),
              patch.object(m,'board_context',side_effect=AssertionError('no validation context needed')),
              patch('prior_feedback.settled',side_effect=AssertionError('no replay or supervision'))):
            result,updates=episode(m,'IGNORED',np.random.default_rng(8),back='b_red',stake=1,bill=lambda *_:0.)
        self.assertEqual(result['steps'],1);self.assertEqual(updates,[])

    def test_local_outlier_cannot_clip_or_partially_update_actor(self):
        m=model();p=dict(m.named_parameters());u={k:torch.zeros_like(t) for k,t in p.items()}
        actor='play.utility.bias';local='forecast.effect.out.bias'
        u[actor].fill_(.5);u[local].fill_(1000.)
        apply_update(m,list(u.values()),.1)
        self.assertAlmostEqual(p[actor].item(),.05);self.assertAlmostEqual(p[local].item(),.02)
        saved=dump(m);u[actor].fill_(float('nan'))
        with self.assertRaises(RuntimeError):apply_update(m,list(u.values()),.1)
        self.assertEqual(dump(m),saved)

    def test_stay_is_an_option_without_banning_useful_order(self):
        _,_,v,_=opening('b_red',1,'ORDPRIOR');p=play(0,1,2,3,4)
        for boss in ('bl_club','bl_psychic'):
            w=deepcopy(v);w['blinds']['Boss'].update(status='CURRENT',key=boss)
            self.assertFalse(order_groups(w,p,verified_neutral=True));self.assertTrue(order_groups(w,p))
        g=fixed_game([('H_A',None),('C_2',None),('D_A',None),('S_2',None)],['j_hanging_chad']);w=project(g.player_view(9));p=play(0,1,2,3)
        self.assertTrue(order_groups(w,p,verified_neutral=True));m=model();ctx=m.board_context(w)
        order=(1,0,2,3);alt=m.board_context(dict(w,hand=[w['hand'][i] for i in order]));rng=np.random.default_rng(4)
        self.assertFalse(m.decide_order(ctx,alt,p,order,False,rng)[0]);m.order_switch.bias.data.fill_(4.)
        self.assertTrue(m.decide_order(ctx,alt,p,order,False,rng)[0])

    def test_failed_gate_does_not_start_rollouts_even_on_restart(self):
        ident=dict(back='b_blue',stake=2,slot='gated')
        cfg=lab.config(lab.DEFAULT|dict(opening_assist=False,opening_samples=1,every=0,size=1))
        with TemporaryDirectory() as tmp,patch.object(lab,'DATA',Path(tmp)),patch.dict(os.environ,BALATRO_LAB_WORKERS='1'),patch.object(course,'MAX_EPOCHS',1),patch.object(course,'_passed',return_value=False),patch('player_runner.episode',side_effect=AssertionError('cannot enter RL')):
            p=lab.selection(**ident)/'latest.json';lab.save(p,server.new_prior(**ident,cfg=cfg,spec=lab.DEFAULT_SPEC))
            lab.run(**ident,mode='batch',count=1);st=lab.read_json(p);self.assertEqual(st['opening_mastery']['status'],'limited')
            lab.run(**ident,mode='batch',count=1);self.assertEqual(lab.read_json(p),st);self.assertEqual(st['games'],0)

    def test_distinct_slot_mandatory_gate_resume_import_and_spawn_rl(self):
        with TemporaryDirectory() as tmp,patch.object(lab,'DATA',Path(tmp)),patch.object(server,'EXP',None),patch.dict(os.environ,BALATRO_LAB_WORKERS='2',BALATRO_LAB_MINIBATCH='4',BALATRO_LAB_TORCH_THREADS='1'):
            ident=dict(back='b_red',stake=1,slot='source');cfg=lab.config(lab.DEFAULT|dict(opening_assist=False,opening_samples=1,every=0,size=1))
            cp=lab.blank_checkpoint(**ident,cfg=cfg,spec=lab.DEFAULT_SPEC);cp['network']=dump(fresh_model());d=lab.selection(**ident);lab.save(d/'latest.json',cp)
            args=dict(**ident,config=cfg,dest='prior');server.experiment_action('new_prior',args)
            ident['slot']='prior';p=lab.selection(**ident)/'latest.json';load=lambda:lab.read_json(p)
            self.assertEqual(restore(load()['network']).head_kind,PRIOR_HEAD)
            self.assertEqual(server.experiment_state(**ident)['parameters'],parameter_count(lab.DEFAULT_SPEC,PRIOR_HEAD))
            with self.assertRaises(ValueError):server.experiment_action('new_prior',args)
            lab.run(**ident,mode='validate',count=1);self.assertNotIn('opening_mastery',load())
            validation,best=p.with_name('validation.json'),p.with_name('best.json')
            self.assertTrue(validation.is_file());self.assertTrue(lab.current_best(load(),p.parent))
            self.assertTrue(lab.validation_replays(load(),p.parent)['rows'])
            pulse=lab.TrainingPulse.mastery
            def pause(self,progress,size):
                pulse(self,progress,size)
                if progress['samples']>=4:(lab.DATA/'pause').touch()
            with patch.object(lab.TrainingPulse,'mastery',pause),patch.object(lab,'save',wraps=lab.save) as save:
                lab.run(**ident,mode='batch',count=4)
                self.assertEqual(sum(c.args[0]==p for c in save.call_args_list),1)
            paused=load()
            self.assertEqual((paused['games'],paused['opening_mastery']['samples'],paused['stage']),(0,4,1))
            self.assertTrue(paused['validation']);self.assertEqual(paused['valid_samples'],[])
            self.assertFalse(validation.exists());self.assertFalse(best.exists())
            self.assertEqual(lab.validation_replays(paused,p.parent),{'rows':[]})
            (lab.DATA/'pause').unlink();lab.run(**ident,mode='batch',count=4);done=load()
            self.assertEqual((done['games'],done['opening_mastery']['status']),(4,'done'))
            imported=lab.clean_checkpoint(done);self.assertEqual(imported['opening_mastery'],done['opening_mastery'])
            self.assertEqual(lab.read_json(d/'latest.json'),cp);self.assertEqual(restore(cp['network']).head_kind,SPLIT_HEAD)
            with patch.object(course,'warmup',side_effect=AssertionError('no repeated course')):
                lab.run(**ident,mode='batch',count=1)


if __name__=='__main__':unittest.main()
