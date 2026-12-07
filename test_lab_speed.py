import os
import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
import lab_server as server
import lab_experiment as lab
from lab_speed import BatchRate, TrainingPulse

class SpeedTests(unittest.TestCase):
    def test_bc_batch_rate_counts_actual_decisions_over_elapsed_time(self):
        rate=BatchRate()
        self.assertIsNone(rate.steps_s())
        rate.record(4,2);rate.record(12,2);rate.record(3,0)
        self.assertEqual(rate.steps_s(),4.)
        for _ in range(20):rate.record(8,1)
        self.assertEqual(rate.steps_s(),8.)

    def test_torch_thread_override(self):
        with patch.dict(os.environ,{},clear=True):self.assertEqual(lab.torch_threads(),1)
        for value in ('1','2','16'):
            with patch.dict(os.environ,BALATRO_LAB_TORCH_THREADS=value):self.assertEqual(lab.torch_threads(),int(value))
        for value in ('','0','17','2.0','auto'):
            with patch.dict(os.environ,BALATRO_LAB_TORCH_THREADS=value),self.assertRaises(ValueError):lab.torch_threads()

    def test_rolling_completed_training_only(self):
        sent=[];t=[100.];p=TrainingPulse('a',250,0,sent.append,clock=lambda:t[0]);p.begin('train')
        self.assertIsNone(sent[-1]['speed']);p.observer(None)({'ante_num':2},None,None,None,None);self.assertEqual(len(sent),1)
        t[0]+=.26;p.observer(None)({'ante_num':2},None,None,None,None);self.assertEqual(sent[-1]['step'],2)
        p.trained(800,10,251,0)
        for g in range(252,272):p.trained(20,2.,g,0)
        p.begin('validate',8);p.validated();t[0]+=130;p.publish(True)
        speed=sent[-1]['speed'];self.assertEqual((speed['samples'],speed['steps_s'],speed['games_min'],speed['steps_game']),(20,10,30,20));self.assertEqual(sent[-1]['valid_done'],1)
        p.begin('train');self.assertEqual(p.speed(),speed);self.assertEqual(sent[-1]['valid_done'],0)

    def test_heartbeat_never_leaks_previous_job_or_reports_stale_speed(self):
        with TemporaryDirectory() as tmp,patch.object(lab,'DATA',Path(tmp)),patch.object(server,'EXP_INFO',{'run':'new'}),patch.object(server,'EXP',None):
            lab.save(lab.DATA/'live.json',{'run':'old','speed':42});self.assertIsNone(server.experiment_live()['pulse'])
            with patch.object(server,'busy',return_value=True),patch.object(lab,'checkpoint',side_effect=AssertionError('read weights')):
                self.assertIsNone(server.experiment_live()['pulse'])
                lab.save(lab.DATA/'live.json',{'run':'new','phase':'train'});self.assertEqual(server.experiment_live()['pulse']['phase'],'train')
            self.assertIsNone(server.experiment_live()['pulse'])

if __name__=='__main__':unittest.main()
