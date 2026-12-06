"""Overwrite behavior: exercise real worker/HTTP action helpers only in temporary slots."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import lab_experiment as lab
import lab_server as srv
from lab_files import read_json
from lab_trace import append_point


class InPlace(unittest.TestCase):
    def setUp(self):
        temp=TemporaryDirectory();self.addCleanup(temp.cleanup)
        for obj,key,value in [(lab,'DATA',Path(temp.name)),(srv,'EXP',None)]:
            p=patch.object(obj,key,value);p.start();self.addCleanup(p.stop)
        self.cfg=lab.DEFAULT|dict(size=1,every=1);self.base=dict(back='b_red',stake=1,slot='main',config=self.cfg)
        self.d=lab.selection('b_red',1);srv.experiment_action('config',self.base)
        lab.run('b_red',1,'main','batch',1);self.old=self.cp()

    def cp(self):return lab.checkpoint('b_red',1)

    def test_change_assist_reward_lr_and_resume_same_weight(self):
        cfg=self.cfg|dict(opening_assist=True,ante_rewards=[[.05,.15,.65]]+self.cfg['ante_rewards'][1:],rate=3.,size=2)
        srv.experiment_action('config',self.base|dict(config=cfg));c=self.cp()
        self.assertEqual(c['network'],self.old['network']);self.assertEqual(c['games'],1);self.assertEqual(c['wins'],self.old['wins'])
        self.assertEqual(c['history'],self.old['history']);self.assertEqual(c['validation'],self.old['validation']);self.assertIsNone(c['pending']);self.assertEqual(c['stage_start'],1)
        self.assertEqual(c['config'],cfg);self.assertFalse(lab.current_best(c,self.d));self.assertFalse((self.d/'best.json').exists())
        lab.run('b_red',1,'main','batch',1);c=self.cp();self.assertEqual(c['games'],2);self.assertEqual(c['validation'][-1]['n'],2)
        self.assertEqual(c['pending']['start'],2);self.assertEqual(c['history'][-1]['stage'],1)
        self.assertTrue(lab.current_best(c,self.d));self.assertEqual(read_json(self.d/'best.json')['config'],cfg)
        self.assertEqual(len(list(self.d.parent.glob('exp-*'))),1)

    def test_flat_reward_to_budget_preserves_history_but_starts_new_stage(self):
        legacy=lab.TRAIN_DEFAULT|lab.LEGACY_REWARD_DEFAULT
        path=self.d/'latest.json';lab.save(path,self.old|dict(config=legacy));old=path.read_bytes()
        self.assertTrue(lab.current_best(lab.checkpoint('b_red',1),self.d))
        self.assertEqual(path.read_bytes(),old)
        srv.experiment_action('config',self.base)
        c=self.cp()
        for key in ('network','games','wins','history','validation','model_spec'):
            self.assertEqual(c[key],self.old[key])
        self.assertEqual((c['stage'],c['stage_start'],c['pending'],c['valid_samples']),(1,1,None,[]))
        self.assertFalse(lab.current_best(c,self.d))
        self.assertEqual(c['config'],self.cfg)

    def test_discard_penalty_default_is_noop_but_enabling_starts_new_stage(self):
        path=self.d/'latest.json'
        previous={k:v for k,v in self.old['config'].items() if k!='loss_discard_penalty'}
        lab.save(path,self.old|dict(config=previous))
        self.assertEqual(self.cp(),self.old)
        best=(self.d/'best.json').read_bytes()
        srv.experiment_action('config',self.base)
        self.assertEqual(self.cp(),self.old)
        self.assertEqual((self.d/'best.json').read_bytes(),best)
        srv.experiment_action('config',self.base|dict(config=self.cfg|dict(loss_discard_penalty=.05)))
        c=self.cp()
        self.assertEqual((c['stage'],c['stage_start'],c['pending']),(1,1,None))
        self.assertEqual((c['network'],c['history']),(self.old['network'],self.old['history']))
        self.assertEqual(lab.workbench_defaults()['config']['loss_discard_penalty'],.05)

    def test_change_only_schedule_or_noop_keeps_best(self):
        before=(self.d/'best.json').read_bytes();srv.experiment_action('config',self.base|dict(config=self.cfg|{'every':500}))
        self.assertEqual(self.cp()['pending'],self.old['pending']);self.assertTrue(lab.current_best(self.cp(),self.d));self.assertEqual((self.d/'best.json').read_bytes(),before)

    def test_destructive_reset_must_confirm_exact_slot_shape_and_progress(self):
        old=self.old;new=dict(layers=2,heads=4,width=32);obj=self.base|dict(model_spec=new)
        token=dict(back='b_red',stake=1,slot='main',old=old['model_spec'],new=new,games=1,stage=0)
        for bad in [None,True,token|dict(games=0),token|dict(slot='wrong')]:
            with self.assertRaises(ValueError):srv.experiment_action('config',obj|dict(confirm_reset=bad))
            self.assertEqual(self.cp(),old)
        with self.assertRaises(ValueError):srv.experiment_action('batch',obj|dict(confirm_reset=token,count=0))
        self.assertEqual(self.cp(),old)
        srv.experiment_action('config',obj|dict(confirm_reset=token));c=self.cp()
        self.assertEqual((c['network'],c['games'],c['wins'],c['model_spec'],c['history'],c['validation']),(None,0,0,new,[],[]));self.assertEqual(set(p.name for p in self.d.iterdir()),{'latest.json'})

    def test_random_reinitialization_is_explicit_local_and_really_random(self):
        args=self.base;old=self.old;prefs=lab.workbench_defaults()
        other=lab.selection('b_blue',1,'other');lab.save(other/'latest.json',{'marker':True})
        def confirm():
            return {k:args[k] for k in ('back','stake','slot')}|{'revision':srv.slot_revision(self.d)}
        with self.assertRaises(ValueError):srv.experiment_action('reinitialize',args)
        token=confirm()
        with patch.object(srv,'busy',return_value=True),self.assertRaises(ValueError):
            srv.experiment_action('reinitialize',args|dict(confirm_reinit=token))
        self.assertEqual(self.cp(),old)
        srv.experiment_action('reinitialize',args|dict(confirm_reinit=token));a=self.cp()
        self.assertEqual(set(p.name for p in self.d.iterdir()),{'latest.json'})
        self.assertEqual((a['games'],a['wins'],a['history'],a['validation']),(0,0,[],[]))
        self.assertEqual((a['config'],a['model_spec']),(old['config'],old['model_spec']))
        self.assertNotEqual(a['network'],old['network']);self.assertEqual(lab.clean_checkpoint(a)['init_seed'],a['init_seed'])
        with self.assertRaises(ValueError):srv.experiment_action('reinitialize',args|dict(confirm_reinit=token))
        from player_attention import fresh_model,dump
        self.assertEqual(dump(fresh_model(lab.checkpoint_spec(a),seed=a['init_seed'])),a['network'])
        srv.experiment_action('reinitialize',args|dict(confirm_reinit=confirm()));b=self.cp()
        self.assertNotEqual(a['network'],b['network']);self.assertEqual(lab.workbench_defaults(),prefs)
        self.assertEqual(read_json(other/'latest.json'),{'marker':True})

    def test_no_compression_across_configs(self):
        rows=[]
        for i in range(400):rows=append_point(rows,dict(stage=int(i>=27),start=i*100+1,end=(i+1)*100,reward=int(i>=27),ante=1))
        self.assertLessEqual(len(rows),256);self.assertTrue(all(r['reward']==r['stage'] for r in rows))

if __name__=='__main__':unittest.main()
