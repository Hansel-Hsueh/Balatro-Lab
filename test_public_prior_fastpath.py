"""Numerical and execution-path regressions for the PublicPrior CPU fast path."""
from collections import Counter
from copy import deepcopy
from math import comb, log
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from opening_pretrain import opening
from player_actions import Move, moves
from player_attention import PRIOR_HEAD, TARGET_SLOTS, fresh_model, vocab
from player_choice import choose
from player_preview import DRAW_FEATURES, PLAY_KINDS, RANK, SUITS, PublicHints, hand_selection


def candidates(view, op):
    return [a for a in moves(view, allow_swap=False) if a.op == op]


def indices(action):
    return tuple(i for _, i in action.targets)


def dense_panel(hints, actions):
    hints = [hints.play(indices(a)) for a in actions]
    kinds = [PLAY_KINDS.index(h.kind) if h else 0 for h in hints]
    panel = [(1., log(h.level), log(h.chips), log(h.mult), log(h.chips + h.rank_chips)) if h else (0.,) * 5 for h in hints]
    return kinds, panel


def draw_reference(view, action):
    kept = [card for i, card in enumerate(view['hand']) if i not in indices(action)]
    draw, total = len(action.targets), view['board']['deck_size']
    if draw > total:
        return (0.,) * DRAW_FEATURES
    held_suits = Counter(c['suit'] for c in kept)
    held_ranks = Counter(c['rank'] for c in kept)
    suits, ranks = Counter(), Counter()
    for c in view['catalog']:
        suits[c['suit']] += c['remaining']
        ranks[c['rank']] += c['remaining']
    row = [1.]
    for s in SUITS:
        held, outs = held_suits[s], suits[s]
        hit = sum(comb(outs, i) * comb(total - outs, draw - i)
                  for i in range(max(0, 5 - held, draw - (total - outs)), min(outs, draw) + 1))
        row.extend((held / 5, outs / total, hit / comb(total, draw)))
    for r in RANK:
        row.extend((held_ranks[r] / 5, ranks[r] / total))
    return row


class PublicPriorFastpathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        _, _, cls.view, _ = opening('b_red', 1, 'FASTRUN1')

    def test_batched_play_matches_scalar_including_rare_hands_and_unknown_cards(self):
        common = self.view
        large = deepcopy(common)
        large['hand'] = [dict(common['hand'][0], rank=r, suit=s) for r, s in
                         [('Ace', 'Hearts')] * 5 + [('2', 'Hearts')] * 2 +
                         [('3', 'Hearts'), ('4', 'Hearts'), ('5', 'Hearts'), ('King', 'Spades')]]
        for kind in PLAY_KINDS[1:]:
            large['hands'].setdefault(kind, dict(level=1, chips=120, mult=5))
        hidden = deepcopy(large)
        hidden['hand'][0] = dict(hidden=True)
        splash = dict(large, jokers=[dict(key='j_splash', hidden=False)])
        variant = deepcopy(large)
        variant['jokers'] = [dict(key=key, hidden=False) for key in ('j_four_fingers','j_shortcut')]
        variant['hand'][0]['key'] = 'm_wild'
        concealed_joker = dict(common, jokers=[dict(hidden=True)])
        for view in (common, large, hidden, splash, variant, concealed_joker):
            with self.subTest(variant=view['jokers'], hand=len(view['hand'])):
                hints = PublicHints(view)
                actions = candidates(view, 'PlayHand')
                kinds, rows = hints.play_panel(hand_selection(actions, len(hints.hand)))
                ref_kinds, ref_rows = dense_panel(hints, actions)
                np.testing.assert_array_equal(kinds, ref_kinds)
                np.testing.assert_allclose(rows, ref_rows, rtol=1e-14)

    def test_batch_discard_matches_hypergeometric_reference_and_fails_closed(self):
        large = deepcopy(self.view)
        large['hand'].extend(deepcopy(large['hand'][:3]))
        large['board']['hand_size'] = len(large['hand'])
        depleted = deepcopy(self.view)
        depleted['board']['deck_size'] = 2
        for j, card in enumerate(depleted['catalog']):
            card['remaining'] = int(j < 2)
        serpent = dict(self.view, current=dict(key='bl_serpent', disabled=True))
        for view in (self.view, large, depleted, serpent):
            hints = PublicHints(view)
            actions = candidates(view, 'Discard')
            rows = hints.discard_rows(hand_selection(actions, len(hints.hand)))
            self.assertTrue(hints.draw_known)
            np.testing.assert_array_equal(rows, [draw_reference(view, a) for a in actions])
        hidden = dict(self.view, hand=[{'hidden': True}, *self.view['hand'][1:]])
        bad_catalog = dict(self.view, catalog=[dict(self.view['catalog'][0], remaining=None), *self.view['catalog'][1:]])
        for view in (hidden, bad_catalog, dict(serpent, current=dict(key='bl_serpent')),
                     dict(self.view, hand=self.view['hand'][:-1])):
            hints = PublicHints(view)
            self.assertFalse(hints.draw_known)
            self.assertFalse(hints.discard_rows(hand_selection(candidates(view, 'Discard'), len(hints.hand))).any())

    def test_nonpositive_log_inputs_are_unknown_in_scalar_and_batch(self):
        model = fresh_model(head_kind=PRIOR_HEAD).eval()
        actions = [Move('PlayHand', (('hand', i),)) for i in range(2)]
        for key, value in [('level', 0), ('level', -1), ('level', None), ('chips', -1), ('mult', -1), ('perma_bonus', -1000)]:
            with self.subTest(key=key, value=value):
                view = deepcopy(self.view)
                if key == 'perma_bonus': view['hand'][0][key] = value
                elif value is None: view['hands']['High Card'].pop(key)
                else: view['hands']['High Card'][key] = value
                hints = PublicHints(view)
                self.assertIsNone(hints.play((0,)))
                kind, panel = hints.play_panel(hand_selection(actions, len(hints.hand)))
                self.assertEqual(kind[0], 0)
                self.assertFalse(panel[0].any())
                with torch.no_grad():
                    self.assertTrue(torch.isfinite(model(view, actions)).all())

    def test_factorized_queries_match_dense_values_and_gradients(self):
        model = fresh_model(head_kind=PRIOR_HEAD)
        with torch.no_grad():
            model.symbol.weight[0].fill_(.12)  # restored padding symbols need not be zero
        hidden = dict(self.view, hand=[dict(hidden=True), *self.view['hand'][1:]])
        expanded = deepcopy(self.view)
        expanded['hand'].extend(deepcopy(expanded['hand'][:3]))
        expanded['board']['hand_size'] = len(expanded['hand'])
        params = (model.play.query.weight, model.play.query.bias, model.discard.query.weight,
                  model.discard.query.bias, model.symbol.weight, model.field, model.num.weight)

        def evaluate(v, dense):
            plays = candidates(v, 'PlayHand')[::3]
            discards = candidates(v, 'Discard')[::3]
            ctx = model.board_context(v)
            if dense:
                def cards(actions):
                    _, pos, n, _ = model.action_layout(ctx.starts, actions)
                    return ctx.table[pos], n
                selected, _ = cards(plays)
                kinds, panel = dense_panel(ctx.hints, plays)
                ids = [vocab().get(PLAY_KINDS[k], 1) if k else 0 for k in kinds]
                slots = F.pad(selected, (0, 0, 0, TARGET_SLOTS - selected.size(1))).flatten(1)
                x = torch.cat((ctx.board.expand(len(plays), -1), slots, model.symbol(torch.tensor(ids)), slots.new_tensor(panel)), 1)
                play = model.play(x, ctx.play_memory)
                selected, n = cards(discards)
                sums = selected.sum(1)
                odds = [ctx.hints.discard(indices(a)) for a in discards]
                x = torch.cat((ctx.board.expand(len(discards), -1), sums/n,
                               (ctx.hand.sum(0)-sums)/(len(ctx.hand)-n).clamp_min(1), sums.new_tensor(odds)), 1)
                discard = model.discard(x, ctx.discard_memory)
            else:
                play, _ = model._play_features(ctx, plays)
                discard, _ = model.discard_features(ctx, discards)
            loss = sum((h.flatten() * torch.linspace(-1., 1., h.numel())).mean() for h in (play, discard))
            return (play, discard), torch.autograd.grad(loss, params)

        for v in (self.view, hidden, expanded):
            dense, dgrad = evaluate(v, True)
            factored, fgrad = evaluate(v, False)
            for a, b in zip(dense + dgrad, factored + fgrad):
                torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-6)
            self.assertFalse(fgrad[4][0].any())

    def test_forecasts_are_no_grad_and_unselected_branch_is_not_backpropagated(self):
        model = fresh_model(head_kind=PRIOR_HEAD)
        view = self.view
        actions = moves(view, allow_swap=False)
        flags, batches = [], []
        hook = lambda *_: flags.append(torch.is_grad_enabled())
        hooks = [module.register_forward_pre_hook(hook) for module in (model.forecast, model.draw_forecast)]
        try:
            raw, gate, groups = model.decision_scores(model.board_context(view), actions, True, batches=batches)
        finally:
            for h in hooks: h.remove()
        self.assertEqual(flags, [False, False])
        rng = lambda: np.random.default_rng(2)
        i, flat = choose(raw, gate, groups, True, rng())
        j, by_group = choose(raw, gate, groups, True, rng(), family_logits=[b.logits for b in batches])
        self.assertEqual(i, j)
        self.assertEqual(actions[j].op, 'PlayHand')
        self.assertTrue(torch.equal(flat, by_group))
        params = tuple(model.parameters())
        old = torch.autograd.grad(flat, params, allow_unused=True, retain_graph=True)
        new = torch.autograd.grad(by_group, params, allow_unused=True)
        for (k, p), a, b in zip(model.named_parameters(), old, new):
            if k.startswith('discard.'):
                self.assertIsNotNone(a)
                self.assertIsNone(b)
            if a is not None or b is not None:
                torch.testing.assert_close(a if a is not None else torch.zeros_like(p),
                                           b if b is not None else torch.zeros_like(p))

    def test_non_hand_controls_are_lazy_and_reorder_matches_full_encode(self):
        model = fresh_model(head_kind=PRIOR_HEAD)
        with patch('prior_policy.PublicHints', side_effect=AssertionError('not needed in shop')):
            ctx = model.board_context(dict(self.view, state='SHOP'))
            model.decision_scores(ctx, [Move('NextRound'), Move('Reroll')], False)
            self.assertNotIn('_play_rows', ctx.__dict__)
            self.assertNotIn('_discard_rows', ctx.__dict__)
        layout = (1, 0, 4, 3, 2, 5, 7, 6)
        view = dict(self.view, hand=[self.view['hand'][i] for i in layout])
        for training in (False, True):
            model.train(training)
            ctx = model.board_context(self.view)
            optimized = model.reordered_context(ctx, layout)
            with torch.no_grad():
                full = model.board_context(view)
            self.assertEqual(optimized.starts, full.starts)
            torch.testing.assert_close(optimized.inputs, full.inputs)
            torch.testing.assert_close(optimized.table, full.table)


if __name__ == '__main__':
    unittest.main()
