from pathlib import Path
from tempfile import TemporaryDirectory
import os
import unittest
from unittest.mock import patch

import torch

import lab_experiment as lab
import opening_pretrain as pre
from attention_spec import DEFAULT_SPEC
from player_attention import dump, fresh_model


class OpeningPretrainTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_paused_batch_resumes_without_repeating_committed_samples(self):
        states=[];running=fresh_model();reference=fresh_model()
        score=pre.play_scores
        calls=0
        def scored(*args):
            nonlocal calls
            calls+=1
            return score(*args)
        def commit(p):states.append(dict(p))
        with patch.object(pre,'PROBES',2),patch.object(pre,'play_scores',side_effect=scored):
            with patch.object(pre,'probe',wraps=pre.probe) as probe:
                self.assertFalse(pre.warmup(running,'b_black',1,None,lambda:calls==3,commit,total=6,batch=2))
                self.assertEqual(probe.call_count,1)
            self.assertEqual(len(states),1)
            self.assertEqual((states[-1]['samples'],states[-1]['attempts']),(2,2))
            self.assertTrue(pre.warmup(running,'b_black',1,states[-1],lambda:False,commit,total=6,batch=2))
            self.assertTrue(pre.warmup(reference,'b_black',1,None,lambda:False,lambda _:None,total=6,batch=2))
            self.assertEqual(len(states),2)
            self.assertEqual(pre.clean_progress(states[-1]),states[-1])
            self.assertEqual(states[-1]['status'],'done')
            self.assertEqual(dump(running),dump(reference))

    def test_worker_gate_keeps_games_and_resumes_pure_rollouts(self):
        back,stake,slot='b_black',1,'teacher'
        cfg=lab.DEFAULT|dict(opening_assist=True,opening_samples=4,every=0,size=1)
        with TemporaryDirectory() as tmp,patch.object(lab,'DATA',Path(tmp)),patch.object(pre,'PROBES',2),patch.dict(os.environ,BALATRO_LAB_WORKERS='1',BALATRO_LAB_MINIBATCH='2'):
            dest=lab.selection(back,stake,slot)
            initial=lab.blank_checkpoint(back,stake,slot,cfg,DEFAULT_SPEC)
            initial.update(network=dump(fresh_model()),games=10,history=[dict(games=10,reward=0,ante=1)])
            lab.save(dest/'latest.json',initial)
            original_pulse=lab.TrainingPulse.pretraining
            def pulse(self,state,total):
                original_pulse(self,state,total)
                if state['samples']==2:(lab.DATA/'pause').touch()
            with patch.object(lab.TrainingPulse,'pretraining',pulse),patch.object(lab,'save',wraps=lab.save) as save:
                lab.run(back,stake,slot,'batch',1)
            self.assertEqual(sum(c.args[0]==dest/'latest.json' for c in save.call_args_list),1)
            paused=lab.checkpoint(back,stake,slot)
            self.assertEqual((paused['games'],paused['history']), (10,initial['history']))
            self.assertEqual(paused['opening_pretrain']['samples'],2)
            self.assertEqual(lab.clean_checkpoint(paused)['opening_pretrain'],paused['opening_pretrain'])
            self.assertEqual(lab.read_json(lab.DATA/'live.json')['phase'],'pretrain')
            (lab.DATA/'pause').unlink()
            with patch.object(pre,'warmup',side_effect=AssertionError('validation must not run teacher')):
                lab.run(back,stake,slot,'validate',1)
            with patch.object(lab,'save',wraps=lab.save) as save:
                lab.run(back,stake,slot,'batch',1)
            self.assertEqual(sum(c.args[0]==dest/'latest.json' for c in save.call_args_list),2)  # one warm-up, one RL
            done=lab.checkpoint(back,stake,slot)
            self.assertEqual((done['games'],done['opening_pretrain']['status']),(11,'done'))
            with patch.object(pre,'warmup',side_effect=AssertionError('already completed')):
                lab.run(back,stake,slot,'batch',1)
            self.assertEqual(lab.checkpoint(back,stake,slot)['games'],12)

    def test_increasing_or_lowering_budget_never_reuses_accepted_seeds(self):
        model=fresh_model();states=[]
        def commit(state):states.append(dict(state))
        with patch.object(pre,'PROBES',2):
            pre.warmup(model,'b_black',1,None,lambda:False,commit,total=4,batch=2)
            self.assertFalse(pre.needs_warmup('b_black',states[-1],2))
            original=states[-1]
            pre.warmup(model,'b_black',1,original,lambda:False,commit,total=6,batch=2)
            self.assertEqual(len(states),2)
            self.assertEqual(states[-1]['attempts'],original['attempts']+2)
            self.assertEqual(states[-1]['before'],original['before'])
            self.assertEqual((states[-1]['samples'],states[-1]['status']),(6,'done'))

    def test_spawn_pool_matches_local_opening_and_reuses_pool_for_rl(self):
        from lab_workers import EpisodePool
        serial=fresh_model();parallel=fresh_model();a=[];b=[]
        with patch.object(pre,'PROBES',2), EpisodePool(2,parallel,lab.DEFAULT,'b_black',1,opening=True) as pool:
            self.assertEqual(pool.opening_train(parallel,range(0),lambda:False),(0,None))
            self.assertIsNone(pool.opening_train(parallel,range(4),lambda:True))
            self.assertIsNone(pool.opening_probe(parallel,range(4),lambda:True))
            pre.warmup(serial,'b_black',1,None,lambda:False,lambda s:a.append(dict(s)),total=6,batch=4)
            pre.warmup(parallel,'b_black',1,None,lambda:False,lambda s:b.append(dict(s)),total=6,batch=4,pool=pool)
            self.assertEqual(a,b)
            for x,y in zip(serial.parameters(),parallel.parameters()):torch.testing.assert_close(x,y,atol=1e-8,rtol=1e-6)
            rows,update=pool.train_batch(parallel,[(0,'POOLAB01',True)])
            self.assertEqual(rows[0][0],0);self.assertEqual(len(update),len(list(parallel.parameters())))

    def test_validation_replays_expose_only_committed_samples(self):
        with TemporaryDirectory() as tmp:
            d=Path(tmp);old=dict(id='v1-0');current=dict(id='v2-0')
            lab.save(d/'validation.json',dict(rows=[old]))
            self.assertEqual(lab.validation_replays(dict(valid_samples=[]),d),dict(rows=[]))
            self.assertEqual(lab.validation_replays(dict(valid_samples=[current]),d),dict(rows=[]))
            lab.save(d/'validation.json',dict(rows=[old,current]))
            self.assertEqual(lab.validation_replays(dict(valid_samples=[current]),d),dict(rows=[current]))

    def test_plasma_and_finished_are_noops(self):
        with patch.object(pre,'opening',side_effect=AssertionError('unexpected opening')):
            self.assertTrue(pre.warmup(None,'b_plasma',1,None,lambda:False,None))
            self.assertTrue(pre.warmup(None,'b_black',1,dict(status='done',total=pre.DEFAULT_SAMPLES),lambda:False,None))


if __name__=='__main__': unittest.main()
