"""Local HTTP and job lifecycle contracts (isolated workspace, real Windows worker)."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import lab_experiment as lab
import lab_pretrain_jobs as jobs
import lab_server as srv


FIXED = dict(back='b_black', stake=1, train_size=1, valid_size=1, rounds=1,
             rate=.0003, epsilon=.05, seed=53)


class JobTests(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory();self.addCleanup(tmp.cleanup)
        for obj,key,value in [(lab,'DATA',Path(tmp.name)),(jobs,'_worker',None),(jobs,'_job',None)]:
            p=patch.object(obj,key,value);p.start();self.addCleanup(p.stop)
        self.ident=dict(kind='fixed',slot='验证')

    def test_inputs_and_non_destructive_job_controls(self):
        start=dict(self.ident,action='start',settings=FIXED)
        for obj in (dict(kind='oops'),dict(slot='../main'),dict(settings=dict(FIXED,train_size=True)),
                    dict(settings=dict(FIXED,valid_size=0)),dict(settings=dict(FIXED,seed=2**60)),
                    dict(settings=dict(FIXED,epsilon=float('nan'))),dict(kind='bc',settings=dict(FIXED,source='../heldout'))):
            with self.subTest(obj=obj),self.assertRaises(ValueError):jobs.action(start|obj,srv.busy)
        self.assertFalse(jobs.root().exists())
        with patch.object(jobs.subprocess,'Popen') as spawn:
            spawn.return_value.poll.return_value=None
            jobs.action(start,srv.busy)
            self.assertEqual(jobs.state(**self.ident,busy=srv.busy)['active'],self.ident)
            for ident,op in [(self.ident,'start'),(dict(self.ident,kind='bc'),'pause')]:
                with self.assertRaises(ValueError):jobs.action(ident|dict(action=op),srv.busy)
            jobs.action(dict(self.ident,action='pause'),srv.busy)
            self.assertTrue(jobs.state(**self.ident,busy=srv.busy)['pausing'])
            spawn.return_value.poll.return_value=0
            with self.assertRaisesRegex(ValueError,'已存在'):jobs.action(start,srv.busy)
        self.assertNotEqual(jobs.directory('fixed','main'),jobs.directory('bc','main'))

    def test_http_start_pause_resume_download_and_import(self):
        server=srv.ThreadingHTTPServer(('127.0.0.1',0),srv.Handler)
        thread=Thread(target=server.serve_forever,daemon=True);thread.start()
        self.addCleanup(server.server_close);self.addCleanup(thread.join);self.addCleanup(server.shutdown)
        origin=f'http://127.0.0.1:{server.server_port}'
        def request(path, obj=None, token=srv.TOKEN):
            req=Request(origin+path, data=json.dumps(obj).encode() if obj else None,
                        headers={'Origin':origin,'X-Lab-Token':token,'Content-Type':'application/json'})
            with urlopen(req,timeout=10) as resp:return json.load(resp)
        url='/api/pretrain';ident=dict(kind='fixed',slot='http-job');query='?kind=fixed&slot=http-job'
        before=lab.workbench_defaults()
        self.assertIsNone(request(url+query)['settings'])
        with self.assertRaises(HTTPError) as fail:request(url,dict(ident,action='start',settings=FIXED),token='invalid')
        self.assertEqual(fail.exception.code,403)
        start=dict(ident,action='start',settings=FIXED)
        request(url,start);worker=jobs._worker
        def stop():
            if worker.poll() is None:worker.terminate();worker.wait(timeout=10)
        self.addCleanup(stop)
        request(url,dict(ident,action='pause'));self.assertEqual(worker.wait(timeout=60),0)
        paused=request(url+query);self.assertEqual(paused['progress']['status'],'paused');self.assertTrue(paused['can_resume'])
        request(url,dict(ident,action='resume'));worker=jobs._worker;self.assertEqual(worker.wait(timeout=60),0)
        done=request(url+query);self.assertEqual(done['progress']['status'],'done');self.assertTrue(done['has_best'])
        base=request(url+'/base'+query)
        self.assertEqual(base['games'],0);self.assertFalse((lab.DATA/lab.SPACE).exists())
        target=dict(back=base['back'],stake=base['stake'],slot='from-fixed')
        request('/api/experiment',dict(target,action='import',checkpoint=base))
        self.assertEqual(lab.checkpoint(**target)['network'],base['network'])
        self.assertEqual(lab.workbench_defaults(),before)


if __name__=='__main__':unittest.main()
