"""Cross-deck warm-starts in temporary slots only."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import lab_experiment as lab
import lab_server as server

class DeckTransferTests(unittest.TestCase):
    def setUp(self):
        td=TemporaryDirectory();self.addCleanup(td.cleanup)
        for obj,k,v in [(lab,'DATA',Path(td.name)),(server,'EXP',None)]:
            p=patch.object(obj,k,v);p.start();self.addCleanup(p.stop)
        self.src=dict(back='b_black',stake=1,slot='test');self.dst=dict(back='b_red',stake=2,slot='main')
        self.source=lab.selection(**self.src);self.target=lab.selection(**self.dst)
        c=lab.checkpoint(**self.src)
        c['config'].update(ante_rewards=[[.25,.1,.6]]+c['config']['ante_rewards'][1:],size=1,every=1)
        lab.save(self.source/'latest.json',c);lab.run('b_black',1,'test','batch',2)

    def test_latest_and_best_cross_deck_and_confirmed_replace(self):
        before=(self.source/'latest.json').read_bytes();best=(self.source/'best.json').read_bytes()
        args=self.src|dict(target=self.dst,version='latest');server.experiment_action('transfer',args)
        cp=lab.checkpoint(**self.dst);orig=json.loads(before)
        self.assertEqual((cp['network'],cp['model_spec'],cp['config']),(orig['network'],orig['model_spec'],orig['config']))
        self.assertEqual((cp['games'],cp['wins'],cp['history'],cp['validation']),(0,0,[],[]));self.assertEqual(cp['origin']['games'],2)
        lab.run('b_red',2,'main','batch',1);saved=lab.checkpoint(**self.dst);self.assertEqual(saved['games'],1);self.assertEqual(saved['back'],'b_red');self.assertEqual(saved['stake'],2)
        with self.assertRaises(ValueError):server.experiment_action('transfer',args)
        with self.assertRaises(ValueError):server.experiment_action('transfer',args|dict(replace_target=self.dst|{'revision':'outdated'}))
        self.assertEqual(saved,lab.checkpoint(**self.dst));rev=server.experiment_state(**self.dst)['revision']
        server.experiment_action('transfer',args|dict(version='best',replace_target=self.dst|{'revision':rev}))
        cp=lab.checkpoint(**self.dst);self.assertEqual(cp['network'],json.loads(best)['network']);self.assertEqual(cp['origin']['version'],'best')
        self.assertEqual({p.name for p in self.target.iterdir()},{'latest.json'});self.assertEqual(before,(self.source/'latest.json').read_bytes());self.assertEqual(best,(self.source/'best.json').read_bytes())

    def test_self_empty_invalid_and_busy_rejected(self):
        for target in [self.src,self.dst|dict(slot='../escape')]:
            with self.assertRaises(ValueError):server.experiment_action('transfer',self.src|dict(target=target))
        with self.assertRaises(ValueError):server.experiment_action('transfer',self.dst|dict(target=self.src))
        with patch.object(server,'busy',return_value=True),self.assertRaises(ValueError):server.experiment_action('transfer',self.src|dict(target=self.dst))
        self.assertFalse(self.target.exists())

if __name__=='__main__':unittest.main()
