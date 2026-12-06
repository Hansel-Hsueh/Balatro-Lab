"""Offline mock fixtures only. Run: python -m unittest test_ladder_store"""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zlib

import ladder_store as ls


class Ladder(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        root = Path(tmp.name); self.src = root/'source'; self.lab = root/'lab'
        (self.src/'1').mkdir(parents=True); self.lab.mkdir()
        self.jkr('settings.jkr', 'return {["profile"]=1}')
        self.jkr('1/meta.jkr', 'return {}')
        self.jkr('1/save.jkr', 'return {BACK={key="b_plasma"},GAME={seed="PRIVATE",stake=4,round_resets={ante=2}},cards={1,2,3}}', True)
        self.profile(1); self.s = ls.Store(self.src, self.lab,minimum=28)  # historical 70% protocol fixtures

    def jkr(self, name, text, raw=False):
        c = zlib.compressobj(wbits=-15 if raw else 15)
        (self.src/name).write_bytes(c.compress(text.encode()) + c.flush())

    def profile(self, wins, high=50, other=20):
        self.jkr('1/profile.jkr', 'return {deck_usage={b_plasma={wins={[4]=%d,[8]=%d}},b_red={wins={[4]=%d}}}}' % (wins, high, other))

    def begin(self, wins=28):
        p = self.s.start(4, b'first candidate'); self.h = p['candidate_sha256']
        ident = dict(stake=4, back='b_plasma', candidate_sha256=self.h)
        rows = []
        for i, seed in enumerate(p['seeds']):
            win = i < wins
            proof = dict(before_ante=8, after_ante=9 if win else 8, phase0=1, phase1=4 if win else 0,
                         boss=True, played=True, target=100, score=110 if win else 20,
                         raw_won=True, run_won=win, boss_defeated=win, bones=False,
                         cleared_before=23, cleared_after=24 if win else 23)
            rows.append(dict(ident, seed=seed, win=int(win), truncated=False, error=False, proof=proof))
        return dict(ident, games=rows)

    def finish_live(self):
        self.profile(2); self.s.after(4, self.h)

    def refused(self, report):
        with self.assertRaises((ValueError, KeyError, FileNotFoundError)):
            self.s.freeze(4, report)
        self.assertFalse((self.lab/'stake-4/frozen').exists())

    def test_backup_and_inventory(self):
        orig = {k: (self.src/k).read_bytes() for k in ls.FILES}
        inv = self.s.inventory(); self.assertEqual(inv['run'], dict(back='b_plasma', stake=4, ante=2))
        self.assertNotIn('PRIVATE', str(inv)); self.assertEqual(inv['plasma_wins']['4'], 1)
        m = self.s.backup()
        with self.assertRaises(FileExistsError): self.s.backup()
        for k in ls.FILES:
            self.assertEqual((self.src/k).read_bytes(), orig[k]); self.assertEqual((self.lab/'backup'/k).read_bytes(), orig[k])
            self.assertEqual(m['files'][k], ls.sha(orig[k]))

    def test_safety(self):
        with self.assertRaises(ValueError): ls.Store(self.src, self.src/'1')
        for b in (zlib.compress(b'return os.execute("x")'), zlib.compress(b'return {}') + b'x', zlib.compress(b'return {}')[:-1]):
            with self.assertRaises(ValueError): ls._table(b)
        orig = ls.read
        def changed(p):
            b = orig(p)
            if p == self.src/'1/profile.jkr': self.profile(2)
            return b
        with patch.object(ls, 'read', changed), self.assertRaises(ValueError): self.s.backup()
        self.assertFalse((self.lab/'backup').exists())

    def test_only_one_gate(self):
        r = self.begin(); self.refused(r); self.profile(1, 55, 99); self.s.after(4, self.h); self.refused(r)

    def test_insufficient_eval(self):
        r = self.begin(27); self.finish_live(); self.refused(r)

    def test_invalid_rows(self):
        r = self.begin(); self.finish_live()
        for fields in (dict(win=1), dict(truncated=True), dict(error=True), dict(candidate_sha256='other'),
                       dict(seed=r['games'][0]['seed']), dict(stake=8)):
            bad = copy.deepcopy(r); bad['games'][-1].update(fields); self.refused(bad)
        bad = copy.deepcopy(r); bad['games'][0]['proof']['phase1'] = 0; self.refused(bad)

    def test_tamper(self):
        r = self.begin(); self.finish_live()
        p = self.lab/'stake-4/after/1/profile.jkr'; p.write_bytes((self.lab/'stake-4/before/1/profile.jkr').read_bytes()); self.refused(r)

    def test_freeze_fork(self):
        r = self.begin(); self.finish_live(); receipt = self.s.freeze(4, r)
        f = self.lab/'stake-4/frozen'; self.assertEqual(receipt['counts'], [1, 2]); self.assertEqual(receipt['wins'], 28)
        parent = json.loads((f/'next/parent.json').read_bytes())
        self.assertEqual(parent['parent_receipt_sha256'], ls.sha((f/'receipt.json').read_bytes()))
        self.assertEqual(parent['model_sha256'], ls.sha((f/'next/model').read_bytes()))
        self.assertEqual((f/'next/model').read_bytes(), (f/'model').read_bytes())
        with self.assertRaises(FileExistsError): self.s.freeze(4, r)
        child = self.s.start(5, b'trained child'); self.assertEqual(child['parent'], parent)
        self.assertNotEqual(child['candidate_sha256'], parent['model_sha256'])
        self.assertFalse((self.src/'stake-4').exists())


if __name__ == '__main__':
    unittest.main()
