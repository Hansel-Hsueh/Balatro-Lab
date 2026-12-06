"""Run a disposable child worker while keeping an old checkpoint open like a UI reader."""
import json, os, time, unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import lab_experiment as lab
import lab_server as server
from lab_files import read_json, shared_reader


class LiveWorkerTests(unittest.TestCase):
    def test_worker_writes_through_readers_and_reports_real_training_speed(self):
        with TemporaryDirectory() as tmp,patch.dict(os.environ,{'BALATRO_LAB_EXPERIMENT_HOME':tmp}),patch.object(lab,'DATA',Path(tmp)),patch.object(server,'EXP',None),patch.object(server,'EXP_INFO',{}):
            job=dict(back='b_red',stake=1,slot='qa',count=30,config=lab.DEFAULT|{'every':10,'size':2})
            path=lab.selection('b_red',1,'qa')/'latest.json'
            server.experiment_action('config',job);seen=[];speeds=[]
            with shared_reader(path) as held:
                server.experiment_action('batch',job)
                try:
                    deadline=time.monotonic()+30
                    while server.EXP.poll() is None and time.monotonic()<deadline:
                        s=server.experiment_live();p=s['pulse'];seen.append(read_json(path)['games'])
                        if p and p['speed']:speeds.append(p['speed'])
                        time.sleep(.025)
                    self.assertEqual(server.EXP.poll(),0,(Path(tmp)/'worker.log').read_text(encoding='utf8',errors='replace'))
                finally:
                    if server.EXP.poll() is None:(Path(tmp)/'pause').touch();server.EXP.wait(timeout=15)
                self.assertEqual(json.load(held)['games'],0)
            cp=read_json(path);self.assertEqual(cp['games'],30);self.assertEqual(len(cp['validation']),3)
            self.assertEqual(seen,sorted(seen));self.assertTrue(speeds)
            for r in speeds:
                self.assertTrue(1<=r['samples']<=20);self.assertGreater(r['steps_s'],0);self.assertAlmostEqual(r['steps_s']*60,r['games_min']*r['steps_game'])
            self.assertIsNone(server.experiment_live()['pulse']);self.assertFalse(list(Path(tmp).rglob('*.tmp')))

if __name__=='__main__':unittest.main()
