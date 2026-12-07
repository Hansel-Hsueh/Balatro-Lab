"""Start-time inheritance, legacy pins, and portable BC model shapes."""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import ModuleType
import unittest
from unittest.mock import patch

from attention_spec import AttentionSpec
from bc_policy import BC_SPEC
import black_white_bc_eval as evaluation
import lab_clone_pretrain as clone
import lab_experiment as lab
from lab_files import read_json, save_json
from player_attention import BC_HEAD, parameter_count, restore
from test_black_white_bc import PublicFixture, tape


SHAPE = AttentionSpec(2, 2, 16)
FORM_RATE = .0007
SOURCE = 'train-shape'
FIXED = dict(back='b_black', stake=1, train_size=1, valid_size=1, rounds=2,
             rate=FORM_RATE, epsilon=.05, seed=53)
BC = dict(source=SOURCE, episodes=2, batch_size=1, rounds=2, rate=FORM_RATE, seed=53)


def _job_registry():
    if os.name == 'nt':
        import lab_pretrain_jobs
        return lab_pretrain_jobs
    # Only the registry is exercised here, not its Windows lock/process API.
    spec = importlib.util.spec_from_file_location('_inheritance_jobs', Path(__file__).with_name('lab_pretrain_jobs.py'))
    jobs = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {'msvcrt': ModuleType('msvcrt')}):
        spec.loader.exec_module(jobs)
    return jobs


class RegistryTests(unittest.TestCase):
    def test_start_uses_applied_values_only_and_resume_does_not_read_them(self):
        jobs = _job_registry()
        for kind, form in [('bc', BC), ('fixed', FIXED)]:
            with (self.subTest(kind=kind), TemporaryDirectory() as tmp,
                  patch.object(lab, 'DATA', Path(tmp)), patch.object(jobs, '_worker', None),
                  patch.object(jobs, '_job', None), patch.object(jobs, 'sources', return_value={SOURCE: None}),
                  patch.object(subprocess, 'CREATE_NO_WINDOW', 0, create=True),
                  patch.object(subprocess, 'Popen') as spawn):
                applied = lab.config(lab.DEFAULT | dict(rate=.08, gamma=.25, entropy_coef=.2,
                    step_cap=333, sample_steps=12, opening_assist=True, loss_discard_penalty=.75,
                    win_total=12, ante_rewards=[[2., 3., 4.]] + [[0., 0., 0.] for _ in range(7)]))
                lab.remember_defaults(applied, SHAPE, 67)
                lab.remember_threads(3)
                expected = applied | dict(opening_assist=False, rate=FORM_RATE)
                preview = None if kind == 'bc' else {k: v for k, v in expected.items() if k != 'rate'}
                ident = dict(kind=kind, slot='new')
                busy = lambda _path: False
                self.assertEqual(jobs.state(**ident, busy=busy)['inherited'],
                                 dict(model_spec=SHAPE.to_dict(), config=preview))
                raw = form | dict(model_spec=BC_SPEC.to_dict(), config=lab.DEFAULT, threads=11, gamma=1., count=99)
                spawn.return_value.poll.return_value = 0
                jobs.action(dict(ident, action='start', settings=raw), busy)
                directory = jobs.directory(**ident)
                settings_path = directory/'settings.json'
                settings = read_json(settings_path)
                original = settings_path.read_bytes()
                self.assertEqual(settings['model_spec'], SHAPE.to_dict())
                self.assertEqual((settings['rate'], settings['threads']), (FORM_RATE, 3))
                self.assertNotIn('gamma', settings)
                self.assertNotIn('count', settings)
                if kind == 'bc':
                    self.assertNotIn('config', settings)
                else:
                    self.assertEqual(settings['config'], expected)
                self.assertEqual(lab.workbench_defaults()['config'], applied)

                later = AttentionSpec(1, 1, 8)
                lab.remember_defaults(lab.DEFAULT, later, 11)
                lab.remember_threads(2)
                pin = directory/('selection.json' if kind == 'bc' else 'latest.json')
                save_json(pin, {})
                save_json(directory/'progress.json', dict(status='paused'))
                state = jobs.state(**ident, busy=busy)
                self.assertTrue(state['can_resume'])
                self.assertEqual(state['inherited']['model_spec'], later.to_dict())
                self.assertEqual(state['settings'], settings)
                with patch.object(lab, 'workbench_defaults', side_effect=AssertionError('resume must not inherit again')):
                    jobs.action(dict(ident, action='resume', settings=raw), busy)
                self.assertEqual(spawn.call_args.kwargs['env']['BALATRO_LAB_TORCH_THREADS'], '3')
                self.assertEqual(settings_path.read_bytes(), original)


class CloneInheritanceTests(PublicFixture, unittest.TestCase):
    def test_real_ce_resume_keeps_pinned_shape_and_legacy_settings(self):
        for spec in (None, SHAPE):
            expected = spec or BC_SPEC
            with (self.subTest(spec=spec), TemporaryDirectory() as tmp,
                  patch.object(lab, 'workbench_defaults', side_effect=AssertionError('worker must use settings'))):
                root = Path(tmp).resolve()
                source = root/'runs/bc-data'/SOURCE
                source.mkdir(parents=True)
                for i in range(BC['episodes']):
                    tape(source/f'{i}.jsonl.gz', self.view, f'TRAIN00{i}', action=['PlayHand', [0, 2]])
                directory = root/'job'
                directory.mkdir()
                settings = BC | dict(threads=1)
                if spec is not None:
                    settings['model_spec'] = spec.to_dict()
                pause = directory/'pause'
                pause.touch()
                with patch.object(lab, 'ROOT', root):
                    self.assertEqual(clone.run(directory, settings, resume=False)['status'], 'paused')
                    pin = directory/'selection.json'
                    original = pin.read_bytes()
                    pinned = read_json(pin)['settings']
                    self.assertEqual(pinned, settings)
                    pause.unlink()
                    another_shape = AttentionSpec(1, 1, 8).to_dict()
                    with self.assertRaisesRegex(ValueError, 'original settings'):
                        clone.run(directory, dict(pinned, model_spec=another_shape), resume=True)
                    self.assertEqual(clone.run(directory, pinned, resume=True)['status'], 'done')
                self.assertEqual(pin.read_bytes(), original)

                latest = read_json(directory/'model/latest.json')
                provenance = latest['behavior_clone']
                self.assertEqual(provenance['epochs'], 2)
                self.assertEqual(provenance['objective'], 'executed-action-ce')
                self.assertEqual(provenance['settings'], dict(batch_size=1, buffer_size=128,
                    rate=FORM_RATE, weight_decay=1e-4, clip_grad=1., seed=BC['seed'], threads=1))
                self.assertEqual(latest['config'], lab.config(lab.DEFAULT))
                self.assertEqual(latest['model_spec'], expected.to_dict())
                model = restore(lab.clean_checkpoint(latest)['network'])
                params = sum(p.numel() for p in model.parameters())
                self.assertEqual((model.spec, model.head_kind, params),
                                 (expected, BC_HEAD, parameter_count(expected, BC_HEAD)))
                if spec is not None:
                    self.assertNotEqual(params, parameter_count(BC_SPEC, BC_HEAD))
                    self._check_evaluator(directory, params)

    def _check_evaluator(self, directory, params):
        output = directory/'eval'
        args = evaluation.parser().parse_args([
            '--checkpoint', str(directory/'model/best-bc.json'), '--output', str(output), '--games', '1',
        ])

        def row(seed):
            model = evaluation._STATE['model']
            self.assertEqual(model.spec, SHAPE)
            self.assertEqual(sum(p.numel() for p in model.parameters()), params)
            self.assertFalse(model.training)
            return dict(seed=seed, win=0)

        with patch.dict(evaluation._STATE, {}, clear=True), patch.object(evaluation, '_evaluate_one', side_effect=row):
            self.assertTrue(evaluation.evaluate(args)['valid'])
        plan = read_json(output/'plan.json')
        self.assertEqual((plan['model_spec'], plan['parameters']), (SHAPE.to_dict(), params))


if __name__ == '__main__':
    unittest.main()
