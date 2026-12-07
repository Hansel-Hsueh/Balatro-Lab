"""Workbench v2 BC: game-boundary events, fixed eval and optimizer continuation."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import bc_game_schedule as schedule
import lab_clone_pretrain as clone
import lab_experiment as lab
from lab_files import read_json
from test_black_white_bc import PublicFixture, tape


class GameScheduleTests(PublicFixture, unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory();self.addCleanup(tmp.cleanup)
        root=Path(tmp.name).resolve();p=patch.object(lab,'ROOT',root);p.start();self.addCleanup(p.stop)
        self.source=root/'runs/bc-data/train-test';self.source.mkdir(parents=True)
        for i in range(3):tape(self.source/f'{i}.jsonl.gz',self.view,f'TRAIN00{i}',action=['PlayHand',[0,2]])
        self.job=root/'job';self.job.mkdir();self.other=root/'other';self.other.mkdir()
        self.s=dict(source='train-test',episodes=3,rounds=2,rate=.0003,seed=13,batch_size=2,threads=1,
                    model_spec=dict(layers=1,heads=1,width=8),**clone.game_options(dict(verify_every=4,verify_games=2,save_every=2)))

    def test_fixed_frequency_pause_resume_and_non_improving_best(self):
        seen=[]
        def validate(model,seeds,**kwargs):
            seen.append(tuple(seeds));self.assertEqual(kwargs,dict(back='b_black',stake=1,step_cap=1200))
            return dict(n=2,wins=0,mean_ante=1.,mean_reward=len(seen)*.1)
        with patch.object(schedule.BCLanes,'validate',side_effect=validate):
            result=clone.run(self.other,self.s,resume=False)
            self.assertEqual([r['games'] for r in result['validations']],[4,6])
            self.assertEqual(result['best']['games'],4)
            self.assertGreater(result['steps_s'],0)
            (self.job/'pause').touch();(self.job/'save').touch();(self.job/'verify').touch()
            status=clone.run(self.job,self.s,resume=False)
            self.assertEqual((status['status'],status['latest_games'],status['round']),('paused',1,0))
            latest=self.job/'model/latest.json';best=self.job/'model/best.json'
            initial=read_json(latest);self.assertEqual(initial,read_json(best))
            self.assertEqual(initial['behavior_clone']['train_seeds'],['TRAIN000','TRAIN001','TRAIN002'])
            self.assertEqual(set(initial['behavior_clone']['validation_seeds']),set(seen[0]))
            self.assertFalse((self.job/'save').exists());self.assertFalse((self.job/'verify').exists())
            (self.job/'pause').unlink()
            result=clone.run(self.job,self.s,resume=True)
        self.assertEqual(len(set(seen)),1)
        self.assertEqual([r['games'] for r in result['validations']],[1,4,6])
        self.assertEqual((result['status'],result['games'],result['latest_games']),('done',6,6))
        final=read_json(latest);direct=read_json(self.other/'model/latest.json')
        self.assertEqual(read_json(best),initial)
        self.assertEqual(final['network'],direct['network'])
        self.assertEqual(final['bc_cursor']['optimizer_sha256'],direct['bc_cursor']['optimizer_sha256'])
        self.assertEqual(final['behavior_clone']['updates'],6)
        self.assertEqual(lab.clean_checkpoint(initial)['games'],0)
        self.assertLessEqual(len(list(best.parent.glob('optimizer-*.npz'))),2)

    def test_invalid_panel_does_not_rank_or_repeat_a_training_game(self):
        s=self.s|dict(episodes=1,rounds=1)
        with patch.object(schedule.BCLanes,'validate',side_effect=RuntimeError('step limit')):
            with self.assertRaisesRegex(RuntimeError,'step limit'):clone.run(self.job,s,resume=False)
        latest=self.job/'model/latest.json';best=self.job/'model/best.json';before=read_json(latest)
        self.assertTrue(before['bc_cursor']['pending_validation']);self.assertFalse(best.exists())
        with patch.object(schedule.BCLanes,'validate',return_value=dict(n=2,wins=1,mean_ante=4.,mean_reward=.6)), \
             patch.object(schedule.BCLanes,'train_batch',side_effect=AssertionError('retrained a committed game')):
            after=clone.run(self.job,s,resume=True)
        self.assertEqual(after['best']['wins'],1);self.assertEqual(read_json(best)['network'],before['network'])

    def test_no_automatic_validation_and_strict_improvement(self):
        s=self.s|dict(episodes=1,rounds=1,verify_every=0,save_every=0)
        with patch.object(schedule.BCLanes,'validate',side_effect=AssertionError('automatic validation was disabled')):
            result=clone.run(self.job,s,resume=False)
        self.assertEqual(result['latest_games'],1);self.assertFalse((self.job/'model/best.json').exists())
        wins=iter([0,2,1]);s.update(episodes=3,verify_every=1)
        with patch.object(schedule.BCLanes,'validate',side_effect=lambda *a,**kw:dict(n=2,wins=next(wins),mean_ante=1.,mean_reward=0.)):
            result=clone.run(self.other,s,resume=False)
        self.assertEqual((result['best']['games'],result['latest_games']),(2,3))
        with self.assertRaises(ValueError):clone.game_options(dict(lanes=True))
        with self.assertRaises(ValueError):clone.game_options(dict(verify_games=0))

    def test_tuning_requires_exact_cursor_and_never_rewrites_original_settings(self):
        from bc_tuning import effective, request_change, REQUEST
        from lab_files import save_json
        s=self.s|dict(verify_every=0)
        save_json(self.job/'settings.json',s)
        (self.job/'pause').touch()
        status=clone.run(self.job,s,resume=False)
        self.assertEqual(status['games'],1)
        pin=(self.job/'selection.json').read_bytes()
        latest=self.job/'model/latest.json'; before=read_json(latest)
        with self.assertRaises(ValueError):request_change(self.job,65,1)
        req=request_change(self.job,4,1)
        save_json(self.job/REQUEST,req|dict(after_games=req['after_games']+1))
        with self.assertRaisesRegex(ValueError,'stale'):effective(self.job,read_json(latest),s)
        self.assertEqual(read_json(latest),before)
        save_json(self.job/REQUEST,req)
        new=dict(batch_size=4,lanes=1)
        self.assertEqual(effective(self.job,read_json(latest),s),new)
        changed=read_json(latest)
        phases=changed['bc_cursor'].pop('performance_phases')
        self.assertEqual((phases,changed),([req],before))
        save_json(self.job/REQUEST,req)  # crash after snapshot write, before request removal
        self.assertEqual(effective(self.job,read_json(latest),s),new)
        self.assertEqual(read_json(latest)['bc_cursor']['performance_phases'],[req])
        (self.job/'pause').unlink()
        resumed=clone.run(self.job,s,resume=True)
        self.assertEqual((resumed['status'],resumed['performance'],resumed['games']),('done',new,6))
        self.assertEqual((self.job/'selection.json').read_bytes(),pin)
        self.assertEqual(read_json(self.job/'settings.json'),s)

    def test_validation_seed_overlap_is_rejected_before_learning(self):
        tape(self.source/'0.jsonl.gz',self.view,schedule.panel(self.s['verify_seed'],1)[0],action=['PlayHand',[0,2]])
        with self.assertRaisesRegex(ValueError,'overlap'):clone.run(self.job,self.s,resume=False)
        self.assertFalse((self.job/'model/latest.json').exists())

if __name__=='__main__':unittest.main()
