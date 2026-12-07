"""Behavior-clone architecture contracts on public views and disposable games."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F
from jackdaw.core import Game, IllegalActionError
from jackdaw.engine.actions import SelectBlind

from attention_spec import DEFAULT_SPEC
from bc_policy import BC_SPEC
from player_actions import Move, behavior_choices, moves
from player_attention import BC_HEAD, LEGACY_HEAD, dump, fresh_model, parameter_count, restore
from player_observation import project
from player_runner import episode


def candidates(view):
    return moves(view, allow_swap=view['state'] == 'SHOP')


def activate_readouts(model):
    """Exercise the encoder as well as neutral-initialized output layers."""
    generator = torch.Generator().manual_seed(2187)
    with torch.no_grad():
        for module in (model.head, model.discard_head, model.other_head, model.family_gate):
            module[-1].weight.copy_(torch.randn(module[-1].weight.shape, generator=generator) * .04)


class BehaviorClonePolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        game = Game.new('b_black', 1, 'BCCONTR1')
        game.step(SelectBlind())
        game.debug_add('j_joker')
        game.debug_add('c_mercury')
        cls.view = project(game.player_view(17))

    def model(self):
        model = fresh_model(BC_SPEC, head_kind=BC_HEAD)
        activate_readouts(model)
        return model

    def heterogeneous_batch(self):
        hand = deepcopy(self.view)
        short = deepcopy(self.view)
        short['hand'] = short['hand'][:3]
        short['catalog'] = []
        short['history'] = []
        shop = deepcopy(self.view)
        shop.update(state='SHOP', hand=[])
        # Keep a longer public history so the short state has real padding.
        shop['history'] = [(dict(op='PlayHand', ante_num=1, round_num=1),
                            [dict(source_zone='hand', slot=0, **self.view['hand'][0])])
                           for _ in range(8)]
        views = [hand, short, shop]
        actions = [candidates(v) for v in views]
        targets = [next(i for i, a in enumerate(acts) if a.op == op)
                   for acts, op in zip(actions, ('PlayHand', 'Discard', 'SellCard'))]
        return views, actions, targets

    def test_capacity_no_order_parameters_and_checkpoint_compatibility(self):
        model = self.model()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 260166)
        self.assertEqual(parameter_count(BC_SPEC, BC_HEAD), 260166)
        self.assertFalse(hasattr(model, 'order_head'))
        self.assertFalse(any(name.startswith('order_') for name, _ in model.named_parameters()))
        self.assertFalse(model.allow_order)
        saved = dump(model)
        recovered = restore(saved)
        self.assertEqual(dump(recovered), saved)
        actions = candidates(self.view)
        with torch.no_grad():
            # Restored flat parameter storage can choose a different CPU kernel
            # alignment; bytes are identical above, outputs agree to FP32 error.
            torch.testing.assert_close(model(self.view, actions), recovered(self.view, actions), rtol=1e-6, atol=1e-6)
        # A new architecture must not invalidate existing checkpoint layouts.
        self.assertEqual(parameter_count(DEFAULT_SPEC), 54055)
        legacy = dump(fresh_model(head_kind=LEGACY_HEAD))
        self.assertEqual(legacy['architecture'], '2797e23ceede53b08676174363545db4945d0e92712634e5096094837b0ba24b')
        self.assertEqual(dump(restore(legacy)), legacy)

    def test_batched_states_match_single_outputs_and_cross_entropy_gradients(self):
        model = self.model()
        views, actions, targets = self.heterogeneous_batch()
        parameters = tuple(model.parameters())

        def loss(outputs):
            return torch.stack([F.cross_entropy(logits[None], torch.tensor([target]))
                                for logits, target in zip(outputs, targets)]).mean()

        singles = [model(v, a) for v, a in zip(views, actions)]
        single_grad = torch.autograd.grad(loss(singles), parameters, allow_unused=True)
        batched = model.forward_batch(views, actions)
        batch_grad = torch.autograd.grad(loss(batched), parameters, allow_unused=True)
        self.assertEqual(len(batched), len(views))
        for one, many in zip(singles, batched):
            torch.testing.assert_close(one, many, rtol=2e-5, atol=2e-6)
        for (name, _), one, many in zip(model.named_parameters(), single_grad, batch_grad):
            self.assertEqual(one is None, many is None, name)
            if one is not None:
                torch.testing.assert_close(one, many, rtol=3e-4, atol=3e-6, msg=name)
        gradients = dict(zip(dict(model.named_parameters()), batch_grad))
        names = ['symbol.weight', 'field', 'num.weight', 'head.0.weight',
                 'discard_head.0.weight', 'other_head.0.weight', 'family_gate.0.weight']
        names += [f'attn.{i}.self_attn.in_proj_weight' for i in range(BC_SPEC.layers)]
        for name in names:
            self.assertIsNotNone(gradients[name], name)
            self.assertGreater(gradients[name].abs().sum().item(), 0, name)

    def test_padding_and_batch_neighbours_do_not_change_a_state(self):
        model = self.model().eval()
        views, actions, _ = self.heterogeneous_batch()
        with torch.no_grad():
            short = model(views[1], actions[1])
            batch = model.forward_batch(views, actions)[1]
            long = deepcopy(views[2])
            long['history'] *= 3
            long['money'] += 123
            other = model.forward_batch([long, views[1]], [candidates(long), actions[1]])[1]
        torch.testing.assert_close(short, batch, rtol=2e-5, atol=2e-6)
        torch.testing.assert_close(short, other, rtol=2e-5, atol=2e-6)

    def test_candidate_reordering_preserves_action_scores(self):
        model = self.model().eval()
        actions = candidates(self.view)
        # Interleave families rather than relying on the generator's grouping.
        order = list(range(0, len(actions), 2)) + list(range(1, len(actions), 2))
        with torch.no_grad():
            reference = model(self.view, actions)
            changed = model(self.view, [actions[i] for i in order])
        torch.testing.assert_close(changed, reference[order], rtol=2e-5, atol=2e-6)

    def test_empty_held_unknown_hints_and_single_family_are_finite(self):
        model = self.model()
        small = deepcopy(self.view)
        small['hand'] = small['hand'][:3]
        all_cards = tuple(('hand', i) for i in range(3))
        selected = [Move('PlayHand', all_cards), Move('Discard', all_cards)]
        unknown = deepcopy(small)
        unknown['hand'][0] = dict(hidden=True)
        for card in unknown['catalog']:
            card.pop('remaining', None)
        no_discards = deepcopy(small)
        no_discards['round']['discards_left'] = 0
        for view, actions in ((small, selected), (unknown, selected),
                              (no_discards, [Move('PlayHand', all_cards)])):
            with self.subTest(hidden=view['hand'][0].get('hidden'), choices=len(actions)):
                logits = model(view, actions)
                self.assertEqual(tuple(logits.shape), (len(actions),))
                self.assertTrue(torch.isfinite(logits).all())
                loss = F.cross_entropy(logits[None], torch.tensor([0]))
                self.assertTrue(torch.isfinite(loss))

    def test_terminal_and_teacher_metadata_are_not_inputs(self):
        model = self.model().eval()
        actions = candidates(self.view)
        changed = deepcopy(self.view)
        changed.update(won=not self.view['won'], seed='HIDDEN',
                       teacher_logits=[1e9], end={'win': True},
                       future_draw_order=['H_A'] * 52)
        with torch.no_grad():
            # Compare the same batch lane: different lanes may use different
            # vectorized tails even when their input tensors are identical.
            _, original = model.forward_batch([self.view, self.view], [actions, actions])
            _, modified = model.forward_batch([self.view, changed], [actions, actions])
        torch.testing.assert_close(original, modified, rtol=0, atol=0)

    def test_batch_contract_rejects_misaligned_or_empty_candidates(self):
        model = self.model()
        with self.assertRaises(ValueError):
            model.forward_batch([self.view], [])
        with self.assertRaises(ValueError):
            model.forward_batch([self.view], [[]])

    def test_runner_executes_only_the_selected_action_without_ordering(self):
        game = Game.new('b_black', 1, 'BCORDER1')
        game.step(SelectBlind())
        game.debug_set_hand([game.debug_add(k) for k in ('H_2', 'D_3', 'S_4', 'C_7')])
        game.debug_add('j_hanging_chad')
        game.debug_set(hands=1)
        action = Move('PlayHand', tuple(('hand', i) for i in range(4)))
        seen = []
        with patch('player_runner.Game.new', return_value=game), \
                patch('player_runner.behavior_choices', return_value=[action]), \
                patch('player_runner.order_groups', side_effect=AssertionError('BC must not reorder')):
            result, _ = episode(self.model(), 'BCORDER1', np.random.default_rng(42),
                                back='b_black', stake=1, bill=lambda *_: 0.,
                                observe=lambda *step: seen.append(step))
        self.assertEqual(result['steps'], 1)
        self.assertEqual(result['win'], 0)
        self.assertEqual(seen[0][1], 'play')
        self.assertEqual(seen[0][2]['cards'], [0, 1, 2, 3])
        self.assertNotIn('hand_order', seen[0][2])

    def test_runner_recomputes_candidate_gate_after_a_real_rejection(self):
        view = deepcopy(self.view)
        terminal = deepcopy(view)
        terminal['state'] = 'GAME_OVER'
        first = Move('PlayHand', (('hand', 0),))
        second = Move('PlayHand', (('hand', 1),))
        discard = Move('Discard', (('hand', 0),))
        actions = [first, second, discard]

        class RefusingWorld:
            def __init__(self):
                self.finished = False
                self.submitted = []

            def player_view(self, _key):
                return terminal if self.finished else view

            def step(self, action):
                self.submitted.append(action)
                if action == first.engine():
                    raise IllegalActionError('actual submitted action refused')
                self.finished = True

        world = RefusingWorld()
        model = self.model()
        with patch('player_runner.Game.new', return_value=world), \
                patch('player_runner.project', side_effect=lambda value: value), \
                patch('player_runner.behavior_choices', return_value=actions), \
                patch('player_runner.choose', return_value=(0, None)), \
                patch.object(model, 'decision_scores', wraps=model.decision_scores) as scoring:
            result, _ = episode(model, 'BCREJECT', np.random.default_rng(42),
                                back='b_black', stake=1, bill=lambda *_: 0.)
        self.assertEqual(result['reject'], 1)
        self.assertEqual(world.submitted, [first.engine(), second.engine()])
        self.assertEqual(scoring.call_count, 2)
        self.assertEqual(scoring.call_args_list[0].args[1], actions)
        self.assertEqual(scoring.call_args_list[1].args[1], [second, discard])

    def test_behavior_candidates_allow_joker_swaps_only_in_shop(self):
        view = deepcopy(self.view)
        view['jokers'].append(dict(view['jokers'][0], key='j_greedy_joker'))
        self.assertFalse(any(a.op.startswith('Swap') for a in behavior_choices(view)))
        view.update(state='SHOP', hand=[])
        swaps = [a for a in behavior_choices(view) if a.op.startswith('Swap')]
        self.assertEqual(swaps, [Move('SwapJokersRight', (('jokers', 0),))])


if __name__ == '__main__':
    unittest.main()
