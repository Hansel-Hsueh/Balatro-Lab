"""Workspace preferences persist independently of experiment checkpoints."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import lab_experiment as lab
import lab_server as srv
from attention_spec import AttentionSpec,DEFAULT_SPEC

class DefaultsTests(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        for obj,key,value in [(lab,'DATA',Path(tmp.name)),(srv,'EXP',None)]:
            p=patch.object(obj,key,value);p.start();self.addCleanup(p.stop)
        self.a=dict(back='b_black',stake=1,slot='a');self.b=dict(back='b_red',stake=1,slot='b');self.cfg=lab.DEFAULT|dict(win_total=2.71,opening_assist=True,every=323,size=2,rate=.012)
        self.shape=AttentionSpec(2,4,64)

    def test_switch_restart_and_edit_one_field(self):
        # An existing different model (and its old recipe) must remain untouched on GET.
        original=lab.blank_checkpoint(**self.b,cfg=lab.DEFAULT.copy(),spec=DEFAULT_SPEC);original['validation']=[dict(n=1,wins=0,ante=1,games=0)]
        path=lab.selection(**self.b)/'latest.json';lab.save(path,original);raw=path.read_bytes()
        srv.experiment_action('config',self.a|dict(config=self.cfg,model_spec=self.shape.to_dict(),count=37));before=lab.workbench_defaults()
        srv_state=srv.experiment_state(**self.b)
        self.assertEqual(srv_state['checkpoint']['model_spec'],DEFAULT_SPEC.to_dict());self.assertEqual(srv_state['defaults'],before);self.assertEqual(path.read_bytes(),raw)
        lab.initialize_defaults();self.assertEqual(lab.workbench_defaults(),before)  # simulated restart
        fresh=lab.checkpoint('b_blue',2,'new');self.assertEqual(fresh['config'],self.cfg);self.assertEqual(fresh['model_spec'],self.shape.to_dict())
        acp=(lab.selection(**self.a)/'latest.json').read_bytes()
        cfg=self.cfg|dict(ante_rewards=[[.1,1.75,.7]]+self.cfg['ante_rewards'][1:])
        args=self.b|dict(config=cfg,model_spec=original['model_spec'],default_model_spec=self.shape.to_dict(),defaults_revision=before['revision'],count=37)
        srv.experiment_action('config',args);p=lab.workbench_defaults();self.assertEqual(p['config'],cfg);self.assertEqual(p['count'],37);self.assertEqual(p['model_spec'],self.shape.to_dict());self.assertEqual(lab.checkpoint(**self.b)['model_spec'],DEFAULT_SPEC.to_dict());self.assertEqual(acp,(lab.selection(**self.a)/'latest.json').read_bytes())
        with self.assertRaises(ValueError):srv.experiment_action('config',args|dict(config=lab.DEFAULT))
        self.assertEqual(lab.workbench_defaults(),p)

    def test_learning_rate_has_no_fixed_range(self):
        for rate in (1e-8,3,1e50):
            with self.subTest(rate=rate):
                cfg=self.cfg|dict(rate=rate)
                srv.experiment_action('config',self.a|dict(config=cfg))
                self.assertEqual(lab.checkpoint(**self.a)['config']['rate'],rate)
                self.assertEqual(lab.workbench_defaults()['config']['rate'],rate)
                legacy=lab.TRAIN_DEFAULT|lab.LEGACY_REWARD_DEFAULT|dict(rate=rate)
                self.assertEqual(lab.default_config(legacy)['rate'],rate)
        before=lab.workbench_defaults();checkpoint=lab.checkpoint(**self.a)
        for rate in (0,-1,True,'0.1',None,float('nan'),float('inf'),10**400):
            with self.subTest(rate=rate),self.assertRaisesRegex(ValueError,'学习率须为有限正数'):
                srv.experiment_action('config',self.a|dict(config=self.cfg|dict(rate=rate)))
        self.assertEqual(lab.checkpoint(**self.a),checkpoint)
        self.assertEqual(lab.workbench_defaults(),before)

    def test_rejected_or_read_only_actions_do_not_replace_defaults(self):
        srv.experiment_action('config',self.a|dict(config=self.cfg,count=29));before=lab.workbench_defaults()
        srv.experiment_state(**self.b);srv.experiment_action('pause',self.a)
        with self.assertRaises(ValueError):srv.experiment_action('config',self.b|dict(config=self.cfg,count=0))
        imported=lab.blank_checkpoint(**self.b,cfg=lab.DEFAULT.copy(),spec=self.shape);srv.experiment_action('import',self.b|dict(checkpoint=imported))
        self.assertEqual(lab.workbench_defaults(),before)

    def test_threads_are_global_and_do_not_touch_checkpoints_or_recipe_revision(self):
        srv.experiment_action('config',self.a|dict(config=self.cfg,count=29))
        path=lab.selection(**self.a)/'latest.json';raw=path.read_bytes();before=lab.workbench_defaults()
        with patch.object(srv,'busy',return_value=True):
            srv.experiment_action('threads',{'threads':4})  # can configure the next job while one is running
        self.assertEqual(lab.workbench_defaults(),before|{'threads':4})
        self.assertEqual(srv.experiment_state(**self.b)['defaults']['threads'],4)
        self.assertEqual(path.read_bytes(),raw)
        with self.assertRaises(ValueError):srv.experiment_action('threads',{'threads':True})
        srv.experiment_action('config',self.a|dict(config=self.cfg,count=41,defaults_revision=before['revision']))
        lab.initialize_defaults()
        self.assertEqual(lab.workbench_defaults()['threads'],4)

    def test_launch_snapshots_the_saved_threads_for_training_and_validation(self):
        for mode in ('batch','continuous','validate'):
            with self.subTest(mode=mode),patch.object(srv,'EXP',None),patch.object(srv,'EXP_INFO',None),patch.object(srv.subprocess,'Popen') as spawn:
                srv.experiment_action('threads',{'threads':3,'workers':6,'minibatch':12})
                srv.experiment_action(mode,self.a|dict(config=self.cfg,count=2))
                env=spawn.call_args.kwargs['env']
                self.assertEqual((env['BALATRO_LAB_TORCH_THREADS'],env['BALATRO_LAB_WORKERS'],env['BALATRO_LAB_MINIBATCH']),('3','6','12'))
                active=lab.read_json(lab.DATA/'active.json')
                self.assertEqual((active['threads'],active['workers'],active['minibatch']),(3,6,12))
                srv.experiment_action('threads',{'threads':6,'workers':2,'minibatch':4})
                self.assertEqual((srv.EXP_INFO['threads'],srv.EXP_INFO['workers'],srv.EXP_INFO['minibatch']),(3,6,12))  # already-started jobs keep the previous value

    def test_opening_budget_round_trips_without_changing_stage(self):
        srv.experiment_action('config',self.a|dict(config=self.cfg))
        cp=lab.checkpoint(**self.a);cp.update(games=4,stage=8);lab.save(lab.selection(**self.a)/'latest.json',cp)
        prefs=lab.workbench_defaults();args=self.a|dict(config=prefs['config']|dict(opening_samples=12000))
        srv.experiment_action('config',args)
        self.assertEqual(lab.workbench_defaults()['config']['opening_samples'],12000)
        self.assertEqual(lab.checkpoint(**self.a)['stage'],8)
        self.assertEqual(lab.config({k:v for k,v in lab.DEFAULT.items() if k!='opening_samples'})['opening_samples'],4096)
        for bad in (0,100001,3.5,True):
            with self.assertRaises(ValueError):srv.experiment_action('config',args|dict(config=args['config']|dict(opening_samples=bad)))

    def test_upgrade_flat_workspace_prefs_without_rewriting_model_files(self):
        legacy=lab.TRAIN_DEFAULT|lab.LEGACY_REWARD_DEFAULT|dict(opening_assist=True,rate=.0008,size=32,every=0)
        path=lab.DATA/'workbench-defaults.json'
        saved=dict(config=legacy,model_spec=self.shape.to_dict(),count=47,threads=3,workers=5,minibatch=7,revision='old')
        lab.save(path,saved)
        cp=lab.blank_checkpoint(**self.a,cfg=legacy,spec=self.shape);cp.update(games=5,stage=3)
        model=lab.selection(**self.a)/'latest.json';lab.save(model,cp);raw=model.read_bytes()
        lab.initialize_defaults()
        p=lab.workbench_defaults()
        self.assertNotEqual(p['revision'],'old')
        self.assertEqual(p,saved|dict(revision=p['revision'],config=lab.default_config(legacy)))
        self.assertEqual(model.read_bytes(),raw)
        self.assertEqual(lab.checkpoint(**self.a)['config'],legacy)
        self.assertEqual(lab.checkpoint(**self.a)['stage'],3)
        lab.initialize_defaults()
        self.assertEqual(lab.workbench_defaults(),p)
        with self.assertRaises(ValueError):
            srv.experiment_action('config',self.a|dict(config=legacy))
        with self.assertRaises(ValueError):
            srv.experiment_action('config',self.a|dict(config=p['config']|dict(win_total=.99)))
        self.assertEqual(model.read_bytes(),raw)
        self.assertEqual(lab.workbench_defaults(),p)

    def test_existing_budget_gets_only_the_new_zero_default(self):
        c={k:v for k,v in self.cfg.items() if k!='loss_discard_penalty'}
        path=lab.DATA/'workbench-defaults.json'
        saved=dict(config=c,model_spec=self.shape.to_dict(),count=47,threads=3,workers=5,minibatch=7,revision='old')
        lab.save(path,saved)
        lab.initialize_defaults()
        p=lab.read_json(path)
        self.assertNotEqual(p['revision'],'old')
        self.assertEqual(p,saved|dict(config=c|dict(loss_discard_penalty=0.),revision=p['revision']))
        lab.initialize_defaults()
        self.assertEqual(lab.read_json(path),p)

    def test_migrate_once_without_touching_model_files(self):
        cp=lab.blank_checkpoint(**self.a,cfg=self.cfg,spec=self.shape);p=lab.selection(**self.a)/'latest.json';lab.save(p,cp);raw=p.read_bytes();lab.save(lab.DATA/'active.json',self.a|dict(count=47))
        lab.initialize_defaults();out=lab.workbench_defaults();self.assertEqual((out['config'],out['count'],out['model_spec']),(self.cfg,47,self.shape.to_dict()));self.assertEqual(raw,p.read_bytes())
        lab.save(lab.DATA/'active.json',self.b|dict(count=2));lab.initialize_defaults();self.assertEqual(lab.workbench_defaults(),out)

if __name__=='__main__':unittest.main()
