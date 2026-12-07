"""Offline BC workbench adapter and strict terminal accounting."""
from copy import deepcopy
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import bc_data as data
import black_white_bc as bc
import lab_clone_pretrain as clone
from lab_files import read_json, save_json
from test_black_white_bc import PublicFixture, tape


class SourceTests(unittest.TestCase):
    def test_only_training_roots_and_direct_children_are_registered(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            runs = root/'runs'
            builtin = runs/'black-white-goal60/train-transfer-5000'
            extra = runs/'bc-data/train-local'
            for path in (builtin, extra, runs/'bc-data/archive/train-nested',
                         runs/'black-white-goal60/certified-transfer-02',
                         runs/'bc-data/train-disguised', runs/'bc-data/train-transfer-5000'):
                path.mkdir(parents=True)
            save_json(runs/'bc-data/train-disguised/plan.json', {'formal': True})
            with patch.object(clone.lab, 'ROOT', root):
                self.assertEqual(clone.sources(), {'train-transfer-5000': builtin, 'train-local': extra})

    def test_links_are_not_sources_or_episodes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            outside = root/'outside'
            outside.mkdir()
            extra = root/'runs/bc-data'
            source = extra/'train-local'
            source.mkdir(parents=True)
            linked = extra/'train-link'
            file = outside/'outside.jsonl'
            file.touch()
            try:
                linked.symlink_to(outside, target_is_directory=True)
                (source/'linked.jsonl').symlink_to(file)
            except OSError as exc:
                self.skipTest(f'symlinks unavailable: {exc}')
            with patch.object(clone.lab, 'ROOT', root):
                self.assertEqual(clone.sources(), {'train-local': source})
                with self.assertRaisesRegex(ValueError, 'not a link'):
                    clone._episode_path(source, 'linked.jsonl')


class TerminalTests(PublicFixture, unittest.TestCase):
    def test_uncredited_loss_requires_a_legal_underpaid_final_boss_transition(self):
        view = deepcopy(self.view)
        view['ante_num'] = 8
        view['round']['chips'] = 92_000
        for b in view['blinds'].values():
            b['status'] = 'DEFEATED'
        boss = view['blinds']['Boss']
        boss.update(status='CURRENT', score=100_000)
        proof = dict(clear=False, before_ante=8, after_ante=9, state='ROUND_EVAL',
                     boss_status='DEFEATED', blind=boss.get('name'), target=100_000,
                     score=98_938, raw_won=True, mr_bones=False)
        end = dict(win=False, uncredited=True, ante=8, proof=proof)
        last_action = ['PlayHand', [0, 2]]
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'unknown.jsonl.gz'
            tape(path, view, 'LOSS0001', action=last_action, end_changes=end)
            episodes = data.scan([path])
            self.assertFalse(data.read_episode(path)[1]['win'])
            sample = next(data.batches(episodes, 1))[0]
            self.assertEqual(sample.actions[sample.target].engine(), last_action)
            for bad_proof in (dict(before_ante=7), dict(after_ante=10), dict(state='SHOP'),
                              dict(boss_status='CURRENT'), dict(target=120000), dict(score=920),
                              dict(score=100000), dict(score=float('inf')), dict(raw_won=False),
                              dict(mr_bones=True), dict(blind='Fake Boss')):
                with self.subTest(bad_proof=bad_proof), self.assertRaises(ValueError):
                    tape(path, view, 'LOSS0001', action=last_action,
                         end_changes=dict(end, proof=dict(proof, **bad_proof)))
                    data.read_episode(path)
            for bad_action in (['Discard', [1]], ['PlayHand', [999]]):
                with self.subTest(bad_action=bad_action), self.assertRaises(ValueError):
                    tape(path, view, 'LOSS0001', action=bad_action, end_changes=end)
                    data.read_episode(path)
            bad_view = deepcopy(view)
            bad_view['blinds']['Boss']['status'] = 'DEFEATED'
            tape(path, bad_view, 'LOSS0001', action=last_action, end_changes=end)
            with self.assertRaises(ValueError):
                data.read_episode(path)
            tape(path, view, 'LOSS0001', action=last_action, end_changes=dict(end, uncredited=False))
            with self.assertRaises(ValueError):
                data.read_episode(path)
            claimed_win = dict(win=True, uncredited=False, ante=8, proof=dict(proof, clear=True))
            tape(path, view, 'LOSS0001', action=last_action, end_changes=claimed_win)
            with self.assertRaises(ValueError):
                data.read_episode(path)
            claimed_win['proof']['score'] = 100_000
            tape(path, view, 'WIN00001', action=last_action, end_changes=claimed_win)
            self.assertTrue(data.read_episode(path)[1]['win'])


class RunTests(PublicFixture, unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        root_patch = patch.object(clone.lab, 'ROOT', self.root)
        root_patch.start()
        self.addCleanup(root_patch.stop)
        self.source = self.root/'runs/bc-data/train-test'
        self.source.mkdir(parents=True)
        self.job = self.root/'job'
        self.job.mkdir()
        self.settings = dict(source='train-test', episodes=4, rounds=2, batch_size=1,
                             rate=.0003, seed=13, threads=1)
        for i in range(5):
            tape(self.source/f'{i+1:02d}.jsonl.gz', self.view, f'SEED{i:04}', action=['PlayHand', [0, 2]])

    def test_pause_resume_uses_exact_files_and_keeps_live_progress(self):
        progress = []
        pause = self.job/'pause'

        def capture(path, value):
            save_json(path, value)
            if path.name == 'progress.json':
                progress.append(deepcopy(value))
                if value['phase'] == 'train' and value['decisions']:
                    pause.touch()

        with patch.object(clone, 'save_json', side_effect=capture), patch.object(data, 'scan', wraps=data.scan) as scan:
            result = clone.run(self.job, self.settings, resume=False)
            self.assertEqual(scan.call_count, 1)
        self.assertEqual((result['status'], result['round']), ('paused', 1))
        self.assertTrue(any(p['phase'] == 'train' and p['decisions'] > 0 and p['round'] == 0 for p in progress))
        self.assertTrue(any(p['phase'] == 'validation' and p['decisions'] > 0 and p['round'] == 0 for p in progress))
        self.assertGreater(result['steps_s'],0)
        self.assertIsNone(progress[0]['steps_s'])
        model = self.job/'model'
        first = bc.clean_progress(read_json(model/'best-bc.json')['behavior_clone'])
        self.assertEqual((len(first['train_seeds']), len(first['validation_seeds'])), (3, 1))
        self.assertEqual(set(first['train_seeds']) | set(first['validation_seeds']),
                         {'SEED0000', 'SEED0001', 'SEED0002', 'SEED0003'})
        self.assertFalse(set(first['train_seeds']) & set(first['validation_seeds']))
        self.assertEqual(result['history'][0]['validation']['loss'], first['best_validation_loss'])

        pause.unlink()
        tape(self.source/'00.jsonl.gz', self.view, 'UNUSED00')
        with self.assertRaisesRegex(ValueError, 'original settings'):
            clone.run(self.job, dict(self.settings, rounds=3), resume=True)
        with patch.object(data, 'scan', wraps=data.scan) as scan:
            result = clone.run(self.job, self.settings, resume=True)
            self.assertEqual(scan.call_count, 1)
        self.assertEqual((result['status'], result['phase'], result['round']), ('done', 'done', 2))
        latest = read_json(model/'latest.json')
        self.assertEqual(result['history'], latest['bc_history'])
        cp = read_json(model/'best-bc.json')
        self.assertEqual(bc.fingerprint(cp['network']), cp['behavior_clone']['network_sha256'])
        self.assertEqual(cp['behavior_clone']['best_validation_loss'],
                         min(row['validation']['loss'] for row in result['history']))
        tape(self.source/'01.jsonl.gz', self.view, 'SEED0000', action=['Discard', [1]])
        with self.assertRaisesRegex(ValueError, 'changed after source selection'):
            clone.run(self.job, self.settings, resume=True)

    def test_resume_before_first_latest_and_repair_interrupted_best_export(self):
        s = dict(self.settings, rounds=1)
        with self.assertRaisesRegex(ValueError, 'start a new job'):
            clone.run(self.job, s, resume=True)
        with patch.object(data, 'scan', side_effect=RuntimeError('interrupted scan')):
            with self.assertRaisesRegex(RuntimeError, 'interrupted scan'):
                clone.run(self.job, s, resume=False)
        self.assertTrue((self.job/'selection.json').is_file())
        model = self.job/'model'
        self.assertFalse((model/'latest.json').exists())

        def interrupted_save(path, value):
            if path.name == 'best-bc.json':
                raise RuntimeError('interrupted export')
            save_json(path, value)

        with patch.object(bc, 'save_json', side_effect=interrupted_save):
            with self.assertRaisesRegex(RuntimeError, 'interrupted export'):
                clone.run(self.job, s, resume=True)
        self.assertTrue((model/'latest.json').is_file())
        self.assertFalse((model/'best-bc.json').exists())
        with patch.object(bc, 'run_epoch', side_effect=AssertionError('committed epochs must not rerun')):
            self.assertEqual(clone.run(self.job, s, resume=True)['status'], 'done')
        self.assertEqual(read_json(model/'best-bc.json'), read_json(model/'latest.json'))


@unittest.skipUnless(os.getenv('BALATRO_BC_REAL_SMOKE') == '1', 'opt-in local teacher data')
class RealTeacherSmoke(unittest.TestCase):
    def test_all_indexed_uncredited_losses_and_pause_resume(self):
        source_id = 'train-transfer-5000'
        source = clone.sources()[source_id]
        indexed = [item for item in read_json(source/'index.json') if item['uncredited']]
        self.assertEqual(len(indexed), 54)
        for item in indexed:
            with self.subTest(seed=item['seed']):
                rows, end, _ = data.read_episode(source/item['file'])
                self.assertEqual((end['seed'], len(rows)), (item['seed'], item['steps']))
                self.assertTrue(end['uncredited'])
                self.assertFalse(end['win'])
        with TemporaryDirectory() as tmp:
            job = Path(tmp).resolve()
            marker = job/'pause'
            marker.touch()
            s = dict(source=source_id, episodes=2, rounds=2, batch_size=16, rate=.0003, seed=13, threads=1)
            self.assertEqual(clone.run(job, s, resume=False)['status'], 'paused')
            marker.unlink()
            self.assertEqual(clone.run(job, s, resume=True)['status'], 'done')
            cp = read_json(job/'model/best-bc.json')
            bc.clean_progress(cp['behavior_clone'])
            self.assertEqual(cp['games'], 0)


if __name__ == '__main__':
    unittest.main()
