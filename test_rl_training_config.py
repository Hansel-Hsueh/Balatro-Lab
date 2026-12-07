"""Training options affect gradient credit, not the recorded game or its reward."""
from collections import Counter
from itertools import product
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from jackdaw.core import IllegalActionError

import lab_experiment as lab
from player_actions import Move
from player_attention import PRIOR_HEAD
from player_choice import choice_entropy
from player_runner import EpisodeStepLimit, episode


MOVES = [Move('SelectBlind'), Move('SkipBlind'), Move('RerollBoss')]


class _World:
    def __init__(self, length, reject_first=False):
        self.length = length
        self.actions = []
        self.reject_first = reject_first

    def player_view(self, _key):
        tick = len(self.actions)
        return dict(deck='b_black', stake=1, tick=tick, ante_num=1, round_num=1,
                    state='GAME_OVER' if tick == self.length else 'SELECTING_HAND', won=False,
                    hand=[], jokers=[], blinds={}, round=dict(chips=0, discards_left=3))

    def step(self, action):
        if self.reject_first:
            self.reject_first = False
            raise IllegalActionError('controlled rejection')
        self.actions.append(action[0])


class _TickPolicy(torch.nn.Module):
    def __init__(self, length, bias=0.):
        super().__init__()
        self.theta = torch.nn.Parameter(torch.full((length,), bias, dtype=torch.float64))

    def forward(self, view, _actions):
        x = self.theta[view['tick']]
        return torch.stack((x, torch.zeros_like(x)))


class _Prior(_TickPolicy):
    head_kind = PRIOR_HEAD

    def __init__(self, length):
        super().__init__(length)
        self.value = torch.nn.Linear(1, 1)
        self.forecast = torch.nn.Module()
        self.forecast.effect = torch.nn.Linear(1, 1)
        self.forecast.calibrate = torch.nn.Linear(1, 1)
        self.draw_forecast = torch.nn.Linear(1, 1)
        with torch.no_grad():
            self.value.weight.zero_()
            self.value.bias.zero_()

    def board_context(self, view):
        return SimpleNamespace(board=torch.tensor([[float(view['tick'])]]))


class _ReservoirDraws:
    def __init__(self, draws):
        self.draws = iter(draws)

    def randrange(self, stop):
        draw = next(self.draws)
        assert 0 <= draw < stop
        return draw


class EpisodeSemantics(unittest.TestCase):
    def rollout(self, rewards, *, forced=(), bias=0., **opts):
        world = _World(len(rewards))
        model = _TickPolicy(len(rewards), bias)
        rng = np.random.default_rng(31)
        ledger = []
        with (patch('player_runner.Game.new', return_value=world),
              patch('player_runner.project', side_effect=lambda v: v),
              patch('player_runner.moves', side_effect=lambda v, **_: MOVES[:1 if v['tick'] in forced else 2])):
            result, [g] = episode(model, 'TEST', rng, back='b_black', stake=1, training=True,
                                  bill=lambda v, *_: rewards[v['tick']],
                                  observe=lambda *row: ledger.append(row[-1]), **opts)
        return result, world.actions, ledger, rng.integers(10000), g

    def test_discount_uses_reward_to_go_through_forced_steps_and_changes_no_accounting(self):
        rewards = [0., 2., 0., -1.]
        baseline = self.rollout(rewards, forced=(1, 3))
        explicit = self.rollout(rewards, forced=(1, 3), **lab.RL_DEFAULTS)
        self.assertEqual(baseline[:4], explicit[:4])
        self.assertTrue(torch.equal(baseline[-1], explicit[-1]))
        for gamma, returns in [(0., [0., 2., 0., -1.]), (.5, [.875, 1.75, -.5, -1.]), (1., [1., 1., -1., -1.])]:
            for samples in (0, len(rewards)):
                with self.subTest(gamma=gamma, samples=samples):
                    result, actions, ledger, next_draw, g = self.rollout(rewards, forced=(1, 3),
                                                                        gamma=gamma, sample_steps=samples)
                    self.assertEqual((result, actions, ledger, next_draw), baseline[:4])
                    expected = g.new_tensor([0. if i in (1, 3) else returns[i] *
                                             (.5 if move == 'SelectBlind' else -.5)
                                             for i, move in enumerate(actions)])
                    torch.testing.assert_close(g, expected)

    def test_reservoir_keeps_late_steps_and_uses_all_rewards_for_return(self):
        # Four and five replace the first two; six is not kept, but its reward
        # still supplies credit, two transitions away from the fourth decision.
        rewards = [0., 0., 0., 0., 0., 4.]
        full = self.rollout(rewards, forced=(5,), gamma=.5)
        with patch('player_runner.Random', return_value=_ReservoirDraws([2, 0, 1, 5])):
            sampled = self.rollout(rewards, forced=(5,), gamma=.5, sample_steps=2)
        self.assertEqual(full[:4], sampled[:4])
        wanted = torch.zeros_like(full[-1]);wanted[3:5] = 3 * full[-1][3:5]
        torch.testing.assert_close(sampled[-1], wanted)

    def test_reservoir_equal_inclusion_across_the_episode(self):
        kept = Counter()
        # Exhaust all equally likely streams for one sample over four decisions.
        for draws in product(range(2), range(3), range(4)):
            with patch('player_runner.Random', return_value=_ReservoirDraws(draws)):
                _, _, _, _, grad = self.rollout([1.] * 4, sample_steps=1)
            indices = grad.nonzero().flatten().tolist()
            self.assertEqual(len(indices), 1)
            kept[indices[0]] += 1
        self.assertEqual(kept, {i: 6 for i in range(4)})

    def test_entropy_is_an_immediate_gradient_of_the_learned_policy_not_exploration(self):
        scores = torch.tensor(1.25, dtype=torch.float64)
        p = scores.sigmoid()
        dh = float(-.4 * scores * p * (1 - p))
        for epsilon, samples in product((0., 1.), (0, 3)):
            with self.subTest(epsilon=epsilon, samples=samples):
                opts = dict(forced=(1,), bias=float(scores), epsilon=epsilon, sample_steps=samples, gamma=.5)
                base = self.rollout([0., 1., 2.], **opts)
                result = self.rollout([0., 1., 2.], entropy_coef=.4, **opts)
                self.assertEqual(base[:4], result[:4])
                if epsilon == 1.:self.assertEqual(base[-1].count_nonzero().item(), 0)
                torch.testing.assert_close(result[-1] - base[-1], scores.new_tensor([dh, 0., dh]))

    def test_factored_entropy_matches_joint_distribution_including_gate_gradient(self):
        raw = torch.tensor([-.2, .1, .3, -.6], dtype=torch.float64, requires_grad=True)
        gate = torch.tensor([.1, 99., -.4], dtype=torch.float64, requires_grad=True)
        groups = [(0, [0, 2, 3]), (2, [1])]
        p = gate[[0, 2]].softmax(0)
        joint = torch.cat((p[0] * raw[[0, 2, 3]].softmax(0), p[1:]))
        expected = -(joint * joint.log()).sum()
        got = choice_entropy(raw, gate, groups)
        torch.testing.assert_close(got, expected)
        for a, b in zip(torch.autograd.grad(got, (raw, gate)), torch.autograd.grad(expected, (raw, gate))):
            torch.testing.assert_close(a, b)

    def test_entropy_uses_final_subset_after_engine_rejection(self):
        class First:
            def integers(self, _n):return 0

        class Policy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.logits = torch.nn.Parameter(torch.tensor([3., 1., 0.]))

            def forward(self, _v, _moves):return self.logits

        m = Policy();world = _World(1, reject_first=True)
        with (patch('player_runner.Game.new', return_value=world),
              patch('player_runner.project', side_effect=lambda v: v),
              patch('player_runner.moves', return_value=MOVES)):
            r, [g] = episode(m, 'TEST', First(), back='b_black', stake=1, training=True,
                             bill=lambda *_: 1., epsilon=1., entropy_coef=1., sample_steps=1, step_cap=1)
        self.assertEqual((r['steps'], r['reject'], world.actions), (1, 1, ['SkipBlind']))
        p = torch.tensor(1.).sigmoid();d = float(p * (1 - p))
        torch.testing.assert_close(g, g.new_tensor([0., -d, d]))

    def test_prior_critic_samples_discounted_targets_and_local_labels_use_all_steps(self):
        def settled(model, ctx, _proposed, _before, _n, _args, learning, **_):
            tick = ctx.board[0, 0].item()
            effect = model.forecast.effect
            learning.supervise(effect, effect.bias.sum() * tick + effect.weight.sum() * 0.)

        for samples, value_bias in [(0, (.125 + .25 + .5) / 3), (1, .125)]:
            with self.subTest(samples=samples):
                m = _Prior(3)
                with (patch('player_runner.Game.new', return_value=_World(3)),
                      patch('player_runner.project', side_effect=lambda v: v),
                      patch('player_runner.moves', return_value=MOVES[:1]),
                      patch('prior_feedback.settled', side_effect=settled),
                      patch('player_runner.Random', return_value=_ReservoirDraws([1, 2]))):
                    _, updates = episode(m, 'TEST', np.random.default_rng(3), back='b_black', stake=1,
                                         training=True, bill=lambda v, *_: .5 if v['tick'] == 2 else 0.,
                                         gamma=.5, entropy_coef=1., sample_steps=samples)
                got = dict(zip(dict(m.named_parameters()), updates))
                self.assertAlmostEqual(got['value.bias'].item(), value_bias)
                self.assertEqual(got['forecast.effect.bias'].item(), -1.)
                self.assertEqual(got['theta'].count_nonzero().item(), 0)

    def test_cap_does_not_settle_a_loss_but_real_terminal_at_cap_does(self):
        for training, length in product((False, True), (1, 2)):
            with self.subTest(training=training, length=length):
                world = _World(length)
                bill = lab.Bill(lab.DEFAULT | dict(loss_discard_penalty=1.))
                with (patch('player_runner.Game.new', return_value=world),
                      patch('player_runner.project', side_effect=lambda v: v),
                      patch('player_runner.moves', return_value=MOVES[:2])):
                    call = lambda: episode(_TickPolicy(length), 'TEST', np.random.default_rng(3),
                                           back='b_black', stake=1, bill=bill, training=training, step_cap=1)
                    if length == 1:
                        r, _ = call()
                        self.assertEqual((r['win'], r['steps'], bill.loss_discards, sum(bill.parts)), (0, 1, 3, -3.))
                    else:
                        with self.assertRaises(EpisodeStepLimit):call()
                        self.assertIsNone(bill.loss_discards)
                        self.assertEqual(sum(bill.parts), 0.)
                self.assertEqual(len(world.actions), 1)


class TrainingConfig(unittest.TestCase):
    def test_bounds_and_old_configs(self):
        for values in (dict(gamma=0, entropy_coef=0, step_cap=1, sample_steps=0),
                       dict(gamma=1, entropy_coef=1, step_cap=10000, sample_steps=128)):
            self.assertEqual(lab.rl_options(lab.config(lab.DEFAULT | values)), values)
        invalid = dict(gamma=[-.01, 1.01, float('nan')], entropy_coef=[-.01, 1.01, float('inf')],
                       step_cap=[0, 10001, 1.0], sample_steps=[-1, 129, 1.0])
        for field, bad in invalid.items():
            for val in bad + [True, '1', None]:
                with self.subTest(field=field, val=val), self.assertRaisesRegex(ValueError, field):
                    lab.config(lab.DEFAULT | {field: val})
        legacy = lab.TRAIN_DEFAULT | lab.LEGACY_REWARD_DEFAULT
        old = {k: v for k, v in legacy.items() if k not in lab.RL_DEFAULTS}
        self.assertEqual(lab.config(old), legacy)
        self.assertEqual(lab.default_config(old), lab.DEFAULT)

    def test_loading_old_defaults_and_checkpoints_is_read_only(self):
        old = {k: v for k, v in lab.DEFAULT.items() if k not in lab.RL_DEFAULTS}
        with TemporaryDirectory() as tmp, patch.object(lab, 'DATA', Path(tmp)):
            prefs = lab.DATA / 'workbench-defaults.json'
            lab.save(prefs, dict(config=old, model_spec=lab.DEFAULT_SPEC.to_dict(), count=10, revision='old'))
            cp = lab.blank_checkpoint('b_black', 1, 'test', old, lab.DEFAULT_SPEC)
            path = lab.selection('b_black', 1, 'test') / 'latest.json'
            lab.save(path, cp)
            raw = (prefs.read_bytes(), path.read_bytes())
            lab.initialize_defaults()
            self.assertEqual(lab.workbench_defaults()['config'], lab.DEFAULT)
            self.assertEqual(lab.workbench_defaults()['revision'], 'old')
            self.assertEqual(lab.checkpoint('b_black', 1, 'test')['config'], lab.DEFAULT)
            self.assertEqual(lab.clean_checkpoint(cp)['config'], lab.DEFAULT)
            self.assertEqual((prefs.read_bytes(), path.read_bytes()), raw)

    def test_nondefault_local_and_spawned_training_and_validation_agree(self):
        options = dict(gamma=.5, entropy_coef=.03, step_cap=1600, sample_steps=6)
        cfg = lab.DEFAULT | options | dict(every=5, size=4)
        results = []
        for workers, recipe in [(1, lab.DEFAULT | dict(every=5, size=4)), (1, cfg), (2, cfg)]:
            with (TemporaryDirectory() as tmp, patch.object(lab, 'DATA', Path(tmp)),
                  patch.dict(os.environ, BALATRO_LAB_WORKERS=str(workers), BALATRO_LAB_MINIBATCH='4',
                             BALATRO_LAB_TORCH_THREADS='1')):
                cp = lab.blank_checkpoint('b_black', 1, 'test', recipe, lab.DEFAULT_SPEC)
                lab.save(lab.selection('b_black', 1, 'test') / 'latest.json', cp)
                lab.run('b_black', 1, 'test', 'batch', 5)
                results.append(lab.checkpoint('b_black', 1, 'test'))
        default, serial, parallel = results
        self.assertNotEqual(default['network'], serial['network'])
        self.assertEqual((serial['games'], serial['validation'][-1]['n']), (5, 4))
        for k in ('games', 'wins', 'network', 'history', 'validation'):
            self.assertEqual(serial[k], parallel[k], k)

    def test_nonterminal_cap_commits_neither_training_nor_validation(self):
        cfg = lab.DEFAULT | dict(every=0, size=4, step_cap=1)
        for workers, mode in product((1, 2), ('batch', 'validate')):
            with (self.subTest(workers=workers, mode=mode), TemporaryDirectory() as tmp,
                  patch.object(lab, 'DATA', Path(tmp)),
                  patch.dict(os.environ, BALATRO_LAB_WORKERS=str(workers), BALATRO_LAB_MINIBATCH='4',
                             BALATRO_LAB_TORCH_THREADS='1')):
                d = lab.selection('b_black', 1, 'test')
                path = d / 'latest.json'
                lab.save(path, lab.blank_checkpoint('b_black', 1, 'test', cfg, lab.DEFAULT_SPEC))
                raw = path.read_bytes()
                with self.assertRaises(EpisodeStepLimit):lab.run('b_black', 1, 'test', mode, 4)
                self.assertEqual(path.read_bytes(), raw)
                self.assertEqual({p.name for p in d.iterdir()}, {'latest.json'})


if __name__ == '__main__':
    unittest.main()
