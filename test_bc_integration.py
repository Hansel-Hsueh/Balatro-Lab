"""BC checkpoint lifecycle and held-out evaluation, using temporary outputs only.

Server tests cover Python state transitions, not Windows locks or process launch.
"""
from contextlib import redirect_stdout
from copy import deepcopy
import importlib.util
from io import StringIO
import json
import os
from pathlib import Path
import subprocess  # Import before a narrowly scoped msvcrt stub on Linux.
import sys
from tempfile import TemporaryDirectory
from types import ModuleType
import unittest
from unittest.mock import patch

import torch

from attention_spec import AttentionSpec
from bc_data import fingerprint
from bc_policy import BC_SPEC
import black_white_bc as bc
import black_white_bc_eval as evaluation
import lab_experiment as lab
from lab_files import read_json, save_json
from player_attention import BC_HEAD, checkpoint_head, dump, fresh_model


def progress(network):
    training, validation = ['TRAIN001'], ['VALID001']
    metrics = dict(loss=1., accuracy=.5, decisions=2)
    return bc.clean_progress(dict(
        schema=bc.SCHEMA, objective='executed-action-ce', action_contract='public-view-choice/1',
        epochs=1, updates=1, train_seeds=training, validation_seeds=validation,
        train_seed_sha256=fingerprint(training), validation_seed_sha256=fingerprint(validation),
        manifest_sha256='1'*64, optimizer_sha256='2'*64,
        optimizer_file='optimizer-0001-222222222222.npz', network_sha256=fingerprint(network),
        settings=dict(batch_size=2, buffer_size=4, rate=3e-4, weight_decay=1e-4,
                      clip_grad=1., seed=67128, threads=1),
        last_metrics=dict(train=metrics, validation=metrics), best_validation_loss=1.,
    ))


def load_server_transitions():
    # The application is Windows-only; isolate only its unneeded lock import.
    spec = importlib.util.spec_from_file_location('_bc_test_server', Path(__file__).with_name('lab_server.py'))
    server = importlib.util.module_from_spec(spec)
    if os.name == 'nt':
        spec.loader.exec_module(server)
    else:
        stub = ModuleType('msvcrt')
        with patch.dict(sys.modules, {'msvcrt': stub}):
            spec.loader.exec_module(server)
    return server


class BehaviorCloneIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        network = dump(fresh_model(BC_SPEC, head_kind=BC_HEAD))
        cls.cp = lab.blank_checkpoint('b_black', 1, 'source', dict(lab.DEFAULT), BC_SPEC)
        cls.cp.update(network=network, behavior_clone=progress(network), init_seed=67128)

    def test_import_retains_provenance_and_rejects_opening_teacher(self):
        cp = lab.clean_checkpoint(self.cp)
        self.assertEqual(cp['behavior_clone'], self.cp['behavior_clone'])
        self.assertEqual(checkpoint_head(cp['network'], BC_SPEC), BC_HEAD)
        invalid = deepcopy(cp)
        invalid['config']['opening_assist'] = True
        with self.assertRaisesRegex(ValueError, '首盲老师'):
            lab.clean_checkpoint(invalid)
        invalid = deepcopy(cp)
        invalid['opening_pretrain'] = {}
        with self.assertRaisesRegex(ValueError, '旧首盲预训练记录'):
            lab.clean_checkpoint(invalid)
        invalid = deepcopy(cp)
        invalid['behavior_clone']['validation_seeds'] = ['train001']
        invalid['behavior_clone']['validation_seed_sha256'] = fingerprint(['train001'])
        with self.assertRaisesRegex(ValueError, 'overlap'):
            lab.clean_checkpoint(invalid)

    def test_server_fork_transfer_reset_and_reinitialize_preserve_model_kind(self):
        server = load_server_transitions()
        with TemporaryDirectory() as tmp, patch.object(lab, 'DATA', Path(tmp)), \
                patch.object(server, 'EXP', None), patch.object(server, 'busy', return_value=False):
            source = deepcopy(self.cp)
            directory = lab.selection('b_black', 1, 'source')
            save_json(directory/'latest.json', source)
            obj = dict(back='b_black', stake=1, slot='source', config=source['config'],
                       model_spec=BC_SPEC.to_dict())
            state = server.experiment_state('b_black', 1, 'source')
            self.assertEqual((state['action_head'], state['default_action_head'], state['parameters']),
                             (BC_HEAD, BC_HEAD, 260166))
            self.assertFalse(state['can_upgrade_split'])
            server.experiment_action('fork', obj | dict(dest='same'))
            same = lab.checkpoint('b_black', 1, 'same')
            self.assertEqual(same['network'], source['network'])
            self.assertEqual(same['behavior_clone'], source['behavior_clone'])
            smaller = AttentionSpec(2, 4, 64)
            server.experiment_action('fork', obj | dict(dest='small', model_spec=smaller.to_dict()))
            small = lab.checkpoint('b_black', 1, 'small')
            self.assertEqual(checkpoint_head(small['network'], smaller), BC_HEAD)
            self.assertNotIn('behavior_clone', small)
            server.experiment_action('transfer', obj | dict(target=dict(back='b_blue', stake=2, slot='copy')))
            copied = lab.checkpoint('b_blue', 2, 'copy')
            self.assertEqual(copied['network'], source['network'])
            self.assertEqual(copied['behavior_clone'], source['behavior_clone'])
            confirm = dict(back='b_black', stake=1, slot='source', games=0, stage=0,
                           old=BC_SPEC.to_dict(), new=smaller.to_dict())
            server.experiment_action('config', obj | dict(model_spec=smaller.to_dict(), confirm_reset=confirm))
            reset = lab.checkpoint('b_black', 1, 'source')
            self.assertEqual(checkpoint_head(reset['network'], smaller), BC_HEAD)
            self.assertNotIn('behavior_clone', reset)
            same_path = lab.selection('b_black', 1, 'same')
            confirm = dict(back='b_black', stake=1, slot='same', revision=server.slot_revision(same_path))
            server.experiment_action('reinitialize', obj | dict(slot='same', confirm_reinit=confirm))
            fresh = lab.checkpoint('b_black', 1, 'same')
            self.assertEqual(checkpoint_head(fresh['network'], BC_SPEC), BC_HEAD)
            self.assertNotIn('behavior_clone', fresh)
            self.assertNotEqual(fresh['network']['f32'], source['network']['f32'])
            self.assertEqual(lab.checkpoint('b_blue', 2, 'copy')['network'], source['network'])

    def test_evaluation_seeds_are_disjoint_case_insensitively(self):
        provenance = self.cp['behavior_clone']
        for seeds in (['train001'], ['valid001'], ['abc12345', 'ABC12345']):
            with self.subTest(seeds=seeds), self.assertRaises(ValueError):
                evaluation.checked_seeds(seeds, provenance)
        self.assertEqual(evaluation.checked_seeds(['new00001'], provenance), ['NEW00001'])
        first = evaluation.panel_seeds('temporary-test-panel', 3)
        second = evaluation.panel_seeds('temporary-test-panel', 2, start=3)
        self.assertFalse(set(first) & set(second))

    def test_workbench_validation_rejects_bc_training_seed_before_playing(self):
        from train import seed_for
        cp = deepcopy(self.cp)
        cp['config']['size'] = 1
        seeds = [seed_for('HOLDOUT', 0).lower()]
        cp['behavior_clone']['train_seeds'] = seeds
        cp['behavior_clone']['train_seed_sha256'] = fingerprint(seeds)
        with TemporaryDirectory() as tmp, patch.object(lab, 'DATA', Path(tmp)), \
                patch.dict(os.environ, {'BALATRO_LAB_WORKERS': '1', 'BALATRO_LAB_TORCH_THREADS': '1'}), \
                patch('player_runner.episode', side_effect=AssertionError('overlapping game must not run')):
            path = lab.selection('b_black', 1, 'source')
            save_json(path/'latest.json', cp)
            with self.assertRaisesRegex(ValueError, 'overlap'):
                lab.run('b_black', 1, 'source', 'validate', 1)
            self.assertEqual(read_json(path/'latest.json'), cp)
            self.assertFalse((path/'validation.json').exists())

    def test_real_evaluator_completes_a_disposable_episode_with_final_proof(self):
        with patch.dict(evaluation._STATE, {}, clear=True):
            evaluation._init_evaluation(self.cp['network'], 'b_black', 1, 1)
            row = evaluation._evaluate_one('BCINTEG1')
        self.assertNotIn('error', row, row.get('error'))
        self.assertGreater(row['steps'], 0)
        self.assertEqual(bool(row['win']), row['proof']['clear'])
        self.assertIn(row['proof']['state'], ('GAME_OVER', 'ROUND_EVAL'))

    def test_evaluation_errors_invalidate_rate_without_dropping_the_seed(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_json(root/'checkpoint.json', self.cp)
            save_json(root/'seeds.json', ['EVAL0001', 'EVAL0002'])
            args = evaluation.parser().parse_args([
                '--checkpoint', str(root/'checkpoint.json'), '--seed-file', str(root/'seeds.json'),
                '--output', str(root/'results'),
            ])
            rows = [dict(seed='EVAL0001', win=0, steps=3, ante=1, reject=0,
                         proof=dict(clear=False, state='GAME_OVER')),
                    dict(seed='EVAL0002', error='RuntimeError: controlled test failure')]
            with patch.object(evaluation, '_init_evaluation'), \
                    patch.object(evaluation, '_evaluate_one', side_effect=rows), redirect_stdout(StringIO()):
                report = evaluation.evaluate(args)
            self.assertEqual((report['n'], report['completed'], report['errors']), (2, 1, 1))
            self.assertFalse(report['valid'])
            self.assertIsNone(report['rate'])
            self.assertIsNone(report['wilson95'])
            self.assertEqual(read_json(root/'results/report.json'), report)
            self.assertEqual(len((root/'results/results.jsonl').read_text().splitlines()), 2)


if __name__ == '__main__':
    unittest.main()
