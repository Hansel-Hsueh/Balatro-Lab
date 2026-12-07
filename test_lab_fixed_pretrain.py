"""Fixed-panel RL lifecycle and the sampling distribution used for credit."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch
from jackdaw.core import IllegalActionError

from attention_spec import AttentionSpec
import lab_experiment as lab
import lab_fixed_pretrain as pretrain
from lab_files import read_json, save_json
from player_actions import Move
from player_attention import BC_HEAD, checkpoint_head, dump, parameter_count, restore
from player_choice import joint_logits
from player_runner import _choose_epsilon, episode


SETTINGS = dict(back='b_black', stake=1, slot='fixed-test', seed=-621,
                train_size=2, valid_size=2, rounds=2, epsilon=.2)


class ScriptedGames:
    def __init__(self, pause=None, pause_at=()):
        self.calls = []
        self.validation_networks = []
        self.pause, self.pause_at = pause, pause_at

    def __call__(self, model, seed, rng, *, back, stake, bill, training, limit_clone_swaps, epsilon=0.):
        assert model.head_kind == BC_HEAD
        assert (back, stake, limit_clone_swaps) == ('b_black', 1, True)
        assert not any(bill.parts)  # One fresh accounting object per episode.
        assert bill.c == lab.config(lab.DEFAULT)  # Old jobs never use live preferences.
        self.calls.append((training, seed, int(rng.integers(2**32)), epsilon))
        if len(self.calls) in self.pause_at:
            self.pause.touch()
        if training:
            count = sum(call[0] for call in self.calls)
            updates = [torch.zeros_like(p) for p in model.parameters()]
            updates[0].flatten()[0] = 1. if count % 2 else -.25
            bill.parts[0] = .25
            return dict(win=1), updates
        self.validation_networks.append(dump(model))
        n = len(self.validation_networks) - 1
        bill.parts[0] = (1., .5, .25, .75)[n]
        # Higher win count in the second round must not pick its lower reward.
        return dict(win=int(n >= 2)), []


class FixedPretrainTests(unittest.TestCase):
    def test_defaults_and_panel_identity(self):
        raw = {k: SETTINGS[k] for k in ('back', 'stake', 'slot', 'seed')}
        settings = pretrain._settings(raw)
        self.assertEqual([settings[k] for k in ('train_size', 'valid_size', 'rounds', 'epsilon', 'rate')],
                         [32, 16, 10, .05, .0003])
        train = pretrain._panel(settings['seed'], 'T', 32)
        valid = pretrain._panel(settings['seed'], 'V', 16)
        self.assertEqual(len(set(train + valid)), 48)
        self.assertTrue(all(len(seed) == 8 for seed in train + valid))
        self.assertEqual(train, pretrain._panel(settings['seed'], 'T', 32))
        self.assertNotEqual(train, pretrain._panel(settings['seed'] + 1, 'T', 32))

    def test_rounds_reuse_panels_and_export_reward_best_without_formal_progress(self):
        games = ScriptedGames()
        with TemporaryDirectory() as tmp, patch.object(pretrain, 'episode', games):
            root = Path(tmp)
            directory = root/'pretrain'; directory.mkdir()
            with patch.object(lab, 'DATA', root/'workbench'):
                formal = lab.selection(SETTINGS['back'], SETTINGS['stake'], SETTINGS['slot'])/'latest.json'
                defaults = lab.DATA/'workbench-defaults.json'
                save_json(formal, {'sentinel': 1})
                save_json(defaults, {'sentinel': 2})
                original = formal.read_bytes(), defaults.read_bytes()
                result = pretrain.run(directory, SETTINGS, resume=False)
                self.assertEqual((formal.read_bytes(), defaults.read_bytes()), original)
                base = read_json(directory/'best.json')
                cleaned = lab.clean_checkpoint(base)
            latest = read_json(directory/'latest.json')
            self.assertEqual(read_json(directory/'progress.json'), result)
            self.assertEqual((result['status'], result['round'], result['games']), ('done', 2, 4))
            self.assertEqual([r['valid_reward'] for r in result['history']], [.75, .5])
            training = [(seed, draw, e) for t, seed, draw, e in games.calls if t]
            validation = [(seed, draw, e) for t, seed, draw, e in games.calls if not t]
            self.assertEqual([seed for seed, _, _ in training], latest['train_seeds'] * 2)
            self.assertEqual([e for _, _, e in training], [.2] * 4)
            self.assertEqual([seed for seed, _, _ in validation], latest['valid_seeds'] * 2)
            self.assertTrue(set(latest['train_seeds']).isdisjoint(latest['valid_seeds']))
            self.assertNotEqual(training[:2], training[2:])
            self.assertEqual(validation[:2], validation[2:])  # fixed greedy tie RNG
            self.assertTrue(all(e == 0 for _, _, e in validation))
            self.assertEqual([t for t, *_ in games.calls], [True, True, False, False] * 2)
            v0, v1, v2, v3 = games.validation_networks
            self.assertEqual(v0, v1)
            self.assertEqual(v2, v3)
            self.assertNotEqual(v0, v2)
            self.assertEqual(cleaned['network'], v0)
            self.assertEqual(latest['network'], v2)
            self.assertEqual((cleaned['games'], cleaned['wins'], cleaned['history'], cleaned['validation']), (0, 0, [], []))
            self.assertEqual(checkpoint_head(cleaned['network'], pretrain.BC_SPEC), BC_HEAD)
            self.assertEqual(base['fixed_pretrain']['round'], 1)

    def test_pause_and_resume_mid_training_and_mid_validation_match_uninterrupted(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            direct, split = root/'direct', root/'split'
            direct.mkdir(); split.mkdir()
            baseline = ScriptedGames()
            with patch.object(pretrain, 'episode', baseline):
                expected = pretrain.run(direct, SETTINGS, resume=False)
            marker = split/'pause'
            # Pause before launch, and then after the first train and first validation games.
            marker.touch()
            resumed = ScriptedGames(marker, pause_at=(1, 3))
            with patch.object(pretrain, 'episode', resumed):
                first = pretrain.run(split, SETTINGS, resume=False)
                self.assertEqual((first['status'], first['games'], resumed.calls), ('paused', 0, []))
                old = read_json(split/'latest.json')['settings']
                self.assertNotIn('model_spec', old)
                self.assertNotIn('config', old)
                with self.assertRaises(FileExistsError):
                    pretrain.run(split, SETTINGS, resume=False)
                with self.assertRaises(ValueError):
                    pretrain.run(split, SETTINGS | {'epsilon': .3}, resume=True)
                marker.unlink()
                train = pretrain.run(split, SETTINGS, resume=True)
                self.assertEqual((train['status'], train['phase'], train['round'], train['games']), ('paused', 'train', 0, 1))
                self.assertIsNotNone(read_json(split/'latest.json')['adam'])
                marker.unlink()
                valid = pretrain.run(split, SETTINGS, resume=True)
                self.assertEqual((valid['status'], valid['phase'], valid['round'], valid['games'], valid['validated']),
                                 ('paused', 'validate', 0, 2, 1))
                self.assertFalse((split/'best.json').exists())
                marker.unlink()
                self.assertEqual(pretrain.run(split, SETTINGS, resume=True), expected)
                self.assertEqual(pretrain.run(split, SETTINGS, resume=True), expected)
            self.assertEqual(baseline.calls, resumed.calls)
            self.assertEqual(read_json(split/'latest.json')['settings'], old)
            self.assertEqual(read_json(split/'best.json')['config'], lab.config(lab.DEFAULT))
            for name in ('latest.json', 'best.json', 'progress.json'):
                self.assertEqual(read_json(direct/name), read_json(split/name), name)

    def test_snapshot_drives_real_episode_accounting_and_import(self):
        spec = AttentionSpec(2, 2, 16)
        options = dict(gamma=.25, entropy_coef=.15, step_cap=2, sample_steps=1)
        cfg = lab.config(lab.DEFAULT | options | dict(
            rate=.002, win_total=4., ante_rewards=[[4., 0., 0.]] + [[0., 0., 0.] for _ in range(7)],
            chip_share=.5, loss_discard_penalty=.5, every=7, size=3))
        settings = SETTINGS | dict(train_size=1, valid_size=1, rate=cfg['rate'],
                                   model_spec=spec.to_dict(), config=cfg)
        move = Move('PlayHand', (('hand', 0),))

        class World:
            def __init__(self, scores):
                self.tick, self.scores = 0, scores

            def player_view(self, _key):
                return dict(deck='b_black', stake=1, hand=[{}], jokers=[],
                            state='GAME_OVER' if self.tick == 2 else 'SELECTING_HAND',
                            ante_num=1, round_num=1, won=False,
                            blinds={'Small': dict(status='CURRENT', type='SMALL', score=100)},
                            round=dict(chips=self.scores[self.tick], discards_left=1))

            def step(self, action):
                assert action == move.engine()
                self.tick += 1

        # Validation pays [1, -.5] then [0, 1]. With gamma=.25, the first
        # discounted return is higher, but the full reward favors round 2.
        worlds = [World(scores) for scores in [(0, 25, 50), (0, 50, 50), (0, 25, 50), (0, 0, 75)]]

        def play(*args, **kwargs):
            outcome = episode(*args, **kwargs)
            if rollout.call_count == 2:
                pause.touch()
            return outcome

        with (TemporaryDirectory() as tmp,
              patch.object(lab, 'workbench_defaults', side_effect=AssertionError('must use snapshot')),
              patch.object(pretrain, 'episode', side_effect=play) as rollout,
              patch('player_runner.Game.new', side_effect=worlds),
              patch('player_runner.project', side_effect=lambda v: v),
              patch('player_runner.behavior_choices', return_value=[move])):
            directory = Path(tmp)
            pause = directory/'pause'
            first = pretrain.run(directory, settings, resume=False)
            self.assertEqual((first['status'], first['round']), ('paused', 1))
            pinned = read_json(directory/'latest.json')['settings']
            self.assertEqual(pinned, settings)
            pause.unlink()
            result = pretrain.run(directory, pinned, resume=True)
            self.assertEqual([call.kwargs['training'] for call in rollout.call_args_list],
                             [True, False, True, False])
            for call in rollout.call_args_list:
                self.assertEqual({k: call.kwargs[k] for k in options}, options)
                self.assertEqual(call.kwargs['bill'].c, cfg)
            self.assertEqual([r['train_reward'] for r in result['history']], [.5, .5])
            self.assertEqual([r['valid_reward'] for r in result['history']], [.5, 1.])
            self.assertEqual(result['best']['round'], 2)
            base = lab.clean_checkpoint(read_json(directory/'best.json'))
            self.assertEqual(base['model_spec'], spec.to_dict())
            self.assertEqual(base['config'], cfg)
            model = restore(base['network'])
            actual = sum(p.numel() for p in model.parameters())
            self.assertEqual((model.spec, model.head_kind, actual), (spec, BC_HEAD, parameter_count(spec, BC_HEAD)))
            self.assertNotEqual(actual, parameter_count(pretrain.BC_SPEC, BC_HEAD))
            self.assertEqual(read_json(directory/'latest.json')['settings'], settings)
            self.assertEqual(pretrain.run(directory, settings, resume=True), result)

    def test_real_public_view_games_reach_a_validation_and_export(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            result = pretrain.run(directory, SETTINGS | dict(train_size=1, valid_size=1, rounds=1), resume=False)
            self.assertEqual((result['status'], result['games'], len(result['history'])), ('done', 1, 1))
            self.assertTrue(0 <= result['best']['valid_reward'] <= 1.)
            self.assertEqual(lab.clean_checkpoint(read_json(directory/'best.json'))['games'], 0)


class ScriptedRng:
    def __init__(self, *, coin=0., index=0, policy=()):
        self.coin, self.index, self.policy = coin, index, iter(policy)
        self.uniform_sizes = []

    def random(self):
        return self.coin

    def integers(self, n):
        self.uniform_sizes.append(n)
        return self.index

    def choice(self, _n, *, p):
        return next(self.policy)


class EpsilonTests(unittest.TestCase):
    def test_explore_and_policy_branches_both_score_the_mixture(self):
        raw = torch.tensor([.1, .4, -.6], requires_grad=True)
        gate = torch.tensor([.2, 1., -.5], requires_grad=True)
        groups = [(0, [0, 2]), (2, [1])]
        for rng, expected in ((ScriptedRng(index=1), 1),
                              (ScriptedRng(coin=.9, policy=(0, 1)), 2)):
            index, score = _choose_epsilon(raw, gate, groups, rng, .2)
            self.assertEqual(index, expected)
            ref = (.8 * joint_logits(raw, gate, groups).softmax(0)[index] + .2/3).log()
            torch.testing.assert_close(score, ref)
            grads = torch.autograd.grad(score, (raw, gate))
            ref_grads = torch.autograd.grad(ref, (raw, gate))
            for actual, wanted in zip(grads, ref_grads, strict=True):
                torch.testing.assert_close(actual, wanted)
        rng = ScriptedRng(index=2)
        self.assertEqual(_choose_epsilon(raw, gate, groups, rng, 1.), (2, None))
        self.assertEqual(rng.uniform_sizes, [3])
        self.assertEqual(_choose_epsilon(raw[:1], None, None, rng, .2), (0, None))

    def test_retry_credits_only_the_accepted_action_on_the_reduced_set(self):
        moves = [Move('SelectBlind'), Move('SkipBlind'), Move('RerollBoss')]
        view = dict(deck='b_black', stake=1, state='BLIND_SELECT', ante_num=1, won=False, jokers=[])
        submitted = []

        class World:
            def player_view(self, _key):
                return dict(view, state='GAME_OVER') if len(submitted) > 1 else view

            def step(self, action):
                submitted.append(action)
                if action == moves[0].engine():
                    raise IllegalActionError('controlled rejection')

        class Policy(torch.nn.Module):
            head_kind = BC_HEAD

            def __init__(self):
                super().__init__()
                self.raw = torch.nn.Parameter(torch.tensor([1., .2, -.4]))

            def board_context(self, view):
                return view

            def decision_scores(self, _ctx, actions, _selecting):
                return self.raw[[moves.index(a) for a in actions]], None, None

        model = Policy()
        rng = ScriptedRng()
        with patch('player_runner.Game.new', return_value=World()), \
                patch('player_runner.project', side_effect=lambda v: v), \
                patch('player_runner.behavior_choices', return_value=moves):
            stats, updates = episode(model, 'REJECT01', rng, back='b_black', stake=1,
                                     bill=lambda *_: 2., training=True, epsilon=.4)
        self.assertEqual(rng.uniform_sizes, [3, 2])
        self.assertEqual(submitted, [move.engine() for move in moves[:2]])
        self.assertEqual(stats['reject'], 1)
        ref = 2. * (.6 * model.raw[1:].softmax(0)[0] + .4/2).log()
        torch.testing.assert_close(updates[0], torch.autograd.grad(ref, model.raw)[0])

    def test_fixed_greedy_masks_reversible_joker_swaps_at_the_cap(self):
        swap, advance = Move('SwapJokersRight', (('jokers', 0),)), Move('NextRound')
        view = dict(deck='b_black', stake=1, state='SHOP', ante_num=1, round_num=1, won=False,
                    jokers=[{}, {}])
        submitted = []

        class World:
            def player_view(self, _key):
                return dict(view, state='GAME_OVER') if submitted and submitted[-1] == advance.engine() else view

            def step(self, action):
                submitted.append(action)

        class Policy(torch.nn.Module):
            head_kind = BC_HEAD

            def board_context(self, view):
                return view

            def decision_scores(self, _ctx, _actions, _selecting):
                return torch.tensor([1., 0.]), None, None

        with patch('player_runner.Game.new', return_value=World()), \
                patch('player_runner.project', side_effect=lambda v: v), \
                patch('player_runner.behavior_choices', return_value=[swap, advance]):
            episode(Policy(), 'FIXSWAPS', np.random.default_rng(1), back='b_black', stake=1,
                    bill=lambda *_: 0., limit_clone_swaps=True)
        self.assertEqual(submitted, [swap.engine(), advance.engine()])


if __name__ == '__main__':
    unittest.main()
