"""Group apply vs. run semantics; never mutate unrelated experiment/default fields."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import lab_experiment as lab
import lab_server as srv


class ConfigGroups(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        self.ident=dict(back='b_blue',stake=3,slot='existing')
        for obj,key,value in [(lab,'DATA',Path(tmp.name)),(srv,'EXP',None),(srv,'EXP_INFO',{})]:
            p=patch.object(obj,key,value);p.start();self.addCleanup(p.stop)
        lab.initialize_defaults()
        self.d=lab.selection(**self.ident);self.file=self.d/'latest.json'
        self.legacy=lab.TRAIN_DEFAULT|lab.LEGACY_REWARD_DEFAULT|dict(rate=.005,every=17)
        cp=lab.blank_checkpoint(**self.ident,cfg=self.legacy,spec=lab.DEFAULT_SPEC)
        cp.update(games=11,stage=2,count=7,validation=[],history=[]);lab.save(self.file,cp)

    def apply(self,group,values,**extra):
        args=self.ident|dict(group=group,values=values,defaults_revision=lab.workbench_defaults()['revision'],revision=srv.slot_revision(self.d))
        return srv.experiment_action('apply_group',args|extra)

    def test_only_edited_group_is_merged_and_reward_migrates_only_explicitly(self):
        before=self.file.read_bytes()
        shape=dict(layers=2,heads=2,width=16)
        self.apply('model',shape)
        self.assertEqual(self.file.read_bytes(),before);self.assertEqual(lab.workbench_defaults()['model_spec'],shape)
        self.apply('validation',dict(every=33,size=4));cp=lab.checkpoint(**self.ident)
        self.assertEqual(cp['config'],self.legacy|dict(every=33,size=4));self.assertEqual(cp['count'],7)
        prefs=lab.workbench_defaults();self.assertEqual(prefs['config'],lab.DEFAULT|dict(every=33,size=4));self.assertEqual(prefs['count'],10)
        training={k:cp['config'][k] for k in lab.TRAIN_DEFAULT if k not in ('every','size')}
        self.apply('training',training|dict(count=9,gamma=.8,sample_steps=4,entropy_coef=.02))
        cp=lab.checkpoint(**self.ident);self.assertNotIn('ante_rewards',cp['config']);self.assertEqual(cp['config']['rate'],.005)
        self.assertEqual(cp['count'],9);self.assertEqual(lab.workbench_defaults()['config']['win_total'],1.)
        reward=lab.first_ante_rewards()|dict(win_total=2.5)
        self.apply('reward',reward);cp=lab.checkpoint(**self.ident)
        self.assertNotIn('small',cp['config']);self.assertEqual(cp['config']['win_total'],2.5)
        self.assertEqual(cp['config']['gamma'],.8);self.assertEqual(cp['games'],11);self.assertEqual(cp['model_spec'],lab.DEFAULT_SPEC.to_dict())
        new=lab.checkpoint('b_black',1,'new');self.assertEqual(new['model_spec'],shape);self.assertEqual(new['config'],cp['config'])

    def test_invalid_stale_or_cross_group_payload_cannot_write(self):
        before=self.file.read_bytes(),lab.workbench_defaults()
        for group,vals,extra in [('reward',dict(gamma=.2),{}),('validation',dict(every=1,size=0),{}),
                                 ('model',dict(width=30,heads=4,layers=1),{}),('validation',dict(every=1,size=2),{'revision':None}),
                                 ('validation',dict(every=1,size=2),{'defaults_revision':'stale'})]:
            with self.subTest(group=group),self.assertRaises(ValueError):self.apply(group,vals,**extra)
            self.assertEqual((self.file.read_bytes(),lab.workbench_defaults()),before)

    def test_saved_run_ignores_draft_and_uses_slot_count_not_latest_global_count(self):
        before=self.file.read_bytes(),lab.workbench_defaults()
        with patch.object(srv,'launch_experiment') as launch:
            srv.experiment_action('batch',self.ident|dict(use_saved=True,revision=srv.slot_revision(self.d),config={'rate':0},count=13))
            _,_,_,mode,count,cp,prefs=launch.call_args.args
            self.assertEqual((mode,count,prefs['count']),('batch',7,10));self.assertEqual(cp['config'],self.legacy)
        self.assertEqual((self.file.read_bytes(),lab.workbench_defaults()),before)


if __name__=='__main__':unittest.main()
