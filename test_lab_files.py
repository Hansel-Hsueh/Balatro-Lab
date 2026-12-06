"""Regression for checkpoint readers racing os.replace on Windows."""
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from lab_files import read_json, save_json, shared_reader


class AtomicFiles(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup)
        self.path=Path(tmp.name)/'latest.json';save_json(self.path,{'n':1})

    def test_open_ui_reader_does_not_block_commit(self):
        with shared_reader(self.path) as old:
            save_json(self.path,{'n':2},timeout=0)
            self.assertEqual(json.load(old),{'n':1})
        self.assertEqual(read_json(self.path),{'n':2})

    @unittest.skipUnless(os.name=='nt','Windows sharing modes')
    def test_external_nonsharing_reader_released_while_writer_retries(self):
        held=self.path.open('rb');done=threading.Event();errors=[]
        def writer():
            try:save_json(self.path,{'n':2},timeout=2)
            except Exception as e:errors.append(e)
            finally:done.set()
        th=threading.Thread(target=writer);th.start()
        try:
            # Normal CRT readers do not share DELETE: reproduce the reported race.
            time.sleep(.10);self.assertFalse(done.is_set());self.assertEqual(read_json(self.path),{'n':1})
        finally:held.close();th.join(4)
        self.assertTrue(done.is_set());self.assertEqual(errors,[]);self.assertEqual(read_json(self.path),{'n':2})
        self.assertFalse(list(self.path.parent.glob('*.tmp')))

    def test_permanent_failure_preserves_both_versions(self):
        exc=PermissionError('denied');exc.winerror=5
        with patch('lab_files._replace_file',side_effect=exc),self.assertRaises(PermissionError):
            save_json(self.path,{'n':2},timeout=0)
        self.assertEqual(read_json(self.path),{'n':1});files=list(self.path.parent.glob('latest.*.tmp'))
        self.assertEqual(len(files),1);self.assertEqual(read_json(files[0]),{'n':2})

    def test_serialization_failure_leaves_no_partial_temp(self):
        with self.assertRaises(ValueError):save_json(self.path,{'bad':float('nan')})
        self.assertFalse(list(self.path.parent.glob('*.tmp')));self.assertEqual(read_json(self.path),{'n':1})

if __name__=='__main__':unittest.main()
