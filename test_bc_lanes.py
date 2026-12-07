"""Small public-game and spawned-minibatch checks for the BC lane kernel."""
from copy import deepcopy
from dataclasses import replace
import math
import unittest
from unittest.mock import patch

from jackdaw.core import Game
from jackdaw.engine.actions import SelectBlind
import torch

from attention_spec import AttentionSpec
from bc_data import decision
from bc_lanes import BCLanes
import lab_experiment as lab
from player_attention import BC_HEAD, TARGET_SLOTS, fresh_model
from player_observation import project
import player_runner


_SPEC = AttentionSpec(1, 2, 8)


def _public_hand(keys):
    game = Game.new('b_black', 1, 'BCDATA01')
    game.step(SelectBlind())
    game.debug_set_hand([game.debug_add(key) for key in keys])
    return project(game.player_view(7))


def _training_model():
    model = fresh_model(_SPEC, head_kind=BC_HEAD).double()
    with torch.no_grad():
        # Avoid ambiguous greedy ties without relying on already-trained weights.
        model.family_gate[-1].bias.copy_(torch.tensor([.4, -.4, .1], dtype=torch.float64))
        model.head[-1].weight[0, 0] = .07
        model.discard_head[-1].weight[0, 0] = -.09
        model.other_head[-1].weight[0, 0] = .08
    model.field.requires_grad_(False)
    return model


def _validation_model():
    model = fresh_model(_SPEC, head_kind=BC_HEAD)
    with torch.no_grad():
        # Play one card at a time. Short real losses keep this test cheap while
        # leaving ties among singletons and among blind-select controls.
        model.family_gate[-1].bias[0] = 100
        model.head[0].weight[0].zero_()
        model.head[0].bias[0] = 0
        model.head[0].weight[0, (2 + TARGET_SLOTS) * _SPEC.width] = -4
        model.head[-1].weight[0, 0] = 1
    return model


class _CountingAdamW(torch.optim.AdamW):
    def __init__(self, params):
        super().__init__(params, lr=1e-3, weight_decay=.01)
        self.updates = 0

    def step(self, closure=None):
        self.updates += 1
        return super().step(closure)


class BCLanesTests(unittest.TestCase):
    def test_serial_threads_and_context_lifetime(self):
        original = torch.get_num_threads()
        with self.assertRaisesRegex(ValueError, 'positive integers'):
            BCLanes(0, 1)
        lanes = BCLanes(1, 2)
        with lanes:
            self.assertEqual(torch.get_num_threads(), 2)
            self.assertIsNone(lanes._pool)
        self.assertEqual(torch.get_num_threads(), original)
        with self.assertRaisesRegex(RuntimeError, 'with block'):
            lanes.train_batch(None, None, [])

    def assert_optimizer_close(self, a, b, *, rtol, atol):
        self.assertEqual(a['param_groups'], b['param_groups'])
        self.assertEqual(a['state'].keys(), b['state'].keys())
        for index, values in a['state'].items():
            self.assertEqual(values.keys(), b['state'][index].keys())
            for key, value in values.items():
                torch.testing.assert_close(value, b['state'][index][key], rtol=rtol, atol=atol)

    def test_nondivisible_and_single_sample_match_serial_gradients_and_adam(self):
        hand = _public_hand(('H_A', 'D_2', 'S_A'))
        other_hand = _public_hand(('H_4', 'D_3', 'S_8', 'C_7'))
        play = decision(dict(view=hand, action=['PlayHand', [0, 2]], choice=9999))
        discard = decision(dict(view=other_hand, action=['Discard', [1]], choice=0))
        shop = deepcopy(hand)
        shop.update(state='SHOP', hand=[], money=10)
        shop['round']['reroll_cost'] = 5
        control = decision(dict(view=shop, action=['NextRound']))
        self.assertGreater(len(control.actions), 1)

        ref, got = _training_model(), _training_model()
        ref_opt = _CountingAdamW(ref.parameters())
        got_opt = _CountingAdamW(got.parameters())
        tolerances = dict(rtol=1e-7, atol=1e-9)
        with BCLanes(1, 1) as serial, BCLanes(2, 1) as parallel:
            for count, batch in enumerate(([play, discard, play, control, discard], [control]), 1):
                with self.subTest(size=len(batch)):
                    ref_loss, ref_hits = serial.train_batch(ref, ref_opt, batch, clip_grad=.03)
                    got_loss, got_hits = parallel.train_batch(got, got_opt, batch, clip_grad=.03)
                    self.assertAlmostEqual(ref_loss, got_loss, places=10)
                    self.assertEqual(ref_hits, got_hits)
                    self.assertEqual((ref_opt.updates, got_opt.updates), (count, count))
                    for (name, a), b in zip(ref.named_parameters(), got.parameters(), strict=True):
                        torch.testing.assert_close(a, b, msg=name, **tolerances)
                        self.assertEqual(a.grad is None, b.grad is None, name)
                        if a.grad is not None:
                            torch.testing.assert_close(a.grad, b.grad, msg=name + ' gradient', **tolerances)
                    self.assert_optimizer_close(ref_opt.state_dict(), got_opt.state_dict(), **tolerances)
                if count == 1:
                    pool = parallel._pool
                    # A failed shard cannot cause an update or leave a writer
                    # running while the next minibatch publishes new weights.
                    invalid = replace(discard, target=9999)
                    with self.assertRaises(IndexError):
                        parallel.train_batch(got, got_opt, [invalid, play])
                    self.assertEqual(got_opt.updates, 1)
            self.assertIs(parallel._pool, pool)
            self.assertIsNone(got.field.grad)
            self.assertIsNone(got.family_gate[0].weight.grad)
            self.assertEqual(got_opt.state[got.family_gate[0].weight]['step'].item(), 1)
            self.assertEqual(got_opt.state[got.other_head[0].weight]['step'].item(), 2)
            workers = tuple(pool._processes.values())
        self.assertTrue(workers)
        self.assertTrue(all(not worker.is_alive() for worker in workers))
        self.assertIsNone(parallel._memory)

    def test_real_fixed_panel_matches_serial_and_preserves_caller_on_error(self):
        model = _validation_model()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.)
        model.field.grad = torch.full_like(model.field, .25)
        optimizer.step()
        model.train()
        model.head.eval()  # Deliberately mixed mode flags must survive validation.
        modes = [m.training for m in model.modules()]
        params = {name: p.detach().clone() for name, p in model.named_parameters()}
        grads = [(p.grad, None if p.grad is None else p.grad.clone()) for p in model.parameters()]
        state = deepcopy(optimizer.state_dict())
        rng_state = torch.random.get_rng_state()
        seeds = ('BCLANE02', 'BCLANE01')
        game = dict(back='b_black', stake=1, step_cap=64)
        real_episode = player_runner.episode
        calls, results = [], []
        tie_states = {}

        def observe(replica, seed, rng, **kwargs):
            self.assertIsNot(replica, model)
            self.assertTrue(torch.is_inference_mode_enabled())
            self.assertFalse(kwargs['training'])
            self.assertTrue(kwargs['limit_clone_swaps'])
            self.assertIs(kwargs['bill'].c, lab.DEFAULT)
            calls.append(seed)
            tie_states.setdefault(seed, []).append(deepcopy(rng.bit_generator.state))
            result, updates = real_episode(replica, seed, rng, **kwargs)
            results.append((result['win'], result['ante'], math.fsum(kwargs['bill'].parts)))
            return result, updates

        with BCLanes(1, 1) as serial, patch.object(player_runner, 'episode', side_effect=observe):
            expected = serial.validate(model, seeds, **game)
            self.assertEqual(calls, list(seeds))
            self.assertEqual(expected, dict(n=2, wins=sum(row[0] for row in results),
                                            mean_ante=math.fsum(row[1] for row in results)/2,
                                            mean_reward=math.fsum(row[2] for row in results)/2))
            self.assertEqual(serial.validate(model, reversed(seeds), **game), expected)
            self.assertEqual(calls, [*seeds, *reversed(seeds)])
            for a, b in tie_states.values():
                self.assertEqual(a, b)

        with BCLanes(2, 1) as parallel:
            with self.assertRaises(player_runner.EpisodeStepLimit):
                parallel.validate(model, seeds, **(game | dict(step_cap=1)))
            self.assertEqual(parallel.validate(model, seeds, **game), expected)
        self.assertEqual([m.training for m in model.modules()], modes)
        for (name, p), (original, saved) in zip(model.named_parameters(), grads, strict=True):
            torch.testing.assert_close(p, params[name], rtol=0, atol=0)
            self.assertIs(p.grad, original)
            if saved is not None:
                torch.testing.assert_close(p.grad, saved, rtol=0, atol=0)
        self.assert_optimizer_close(optimizer.state_dict(), state, rtol=0, atol=0)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng_state))


if __name__ == '__main__':
    unittest.main()
