"""Candidate-aware policy for hard-action behavior cloning of public trajectories.

The shared encoder sees one public observation at a time; a training batch pads
observations only, never concatenates future trajectory states. Candidate hints
are computed from that observation. No score oracle or teacher probabilities are
required. This architecture has no hand-order head: execute the recorded action
with the collector's candidate contract (standalone joker swaps only in SHOP).
"""
from copy import deepcopy
from dataclasses import dataclass
from functools import cached_property, lru_cache
from math import copysign, log1p
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from attention_spec import AttentionSpec
from player_attention import (
    AREAS, BC_HEAD, PlayerAttention, TARGET_SLOTS, _OP_INDEX, encode, play_symbol_ids,
)
from player_choice import families, joint_family_logits, merge_families
from player_kernels import hand_slots, ordered_slots, selected_sum
from player_preview import DRAW_FEATURES, PublicHints, hand_selection


BC_SPEC = AttentionSpec(3, 4, 64)
_HAND = AREAS.index('hand')


def _ranker(inputs, width, outputs=1):
    result = nn.Sequential(nn.Linear(inputs, width), nn.Tanh(), nn.Linear(width, outputs))
    nn.init.zeros_(result[-1].weight)
    nn.init.zeros_(result[-1].bias)
    return result


def clone_resources(view):
    target = next((b['score'] for b in view['blinds'].values() if b['status'] == 'CURRENT'), 0)
    round_ = view['round']
    money = view['money']
    return (log1p(max(0, target - round_['chips'])), log1p(max(0, round_.get('hands_left', 0))),
            log1p(max(0, round_.get('discards_left', 0))), copysign(log1p(abs(money)), money))


class CloneFamily(NamedTuple):
    kind: int
    indices: list
    selection: object = None  # HandSelection, for play/discard only
    layout: tuple | None = None  # (operation IDs, absolute target pointers), for controls
    features: object = None  # public play panel or draw odds
    kinds: object = None  # public play kind IDs


class EncodedDecision(NamedTuple):
    cat: torch.Tensor
    num: torch.Tensor
    hand_start: int
    hand_count: int
    selecting: bool
    resources: tuple
    families: tuple
    target: int


def clone_families(actions, starts, hand_count, get_hints):
    for kind, indices in families(actions):
        candidates = actions if len(indices) == len(actions) else [actions[i] for i in indices]
        if kind < 2:
            selection = hand_selection(candidates, hand_count)
            if kind == 0:
                kinds, panel = get_hints().play_panel(selection)
                yield CloneFamily(kind, indices, selection, features=panel, kinds=kinds)
            else:
                yield CloneFamily(kind, indices, selection, features=get_hints().discard_rows(selection))
        else:
            ids, pointers, _, _ = PlayerAttention.action_layout(starts, candidates)
            yield CloneFamily(kind, indices, layout=(ids, pointers))


def encode_decision(view, actions, target):
    cat, num, refs = encode(view)
    starts = PlayerAttention._area_starts(refs)
    hand_count = len(view['hand'])

    @lru_cache(1)
    def hints():
        return PublicHints(view)

    parts = tuple(clone_families(actions, starts, hand_count, hints))
    selecting = view['state'] == 'SELECTING_HAND'
    resources = clone_resources(view) if selecting and len(parts) > 1 else (0.,)*4
    return EncodedDecision(cat, num, starts[_HAND], hand_count, selecting, resources, parts, target)


@dataclass
class CloneContext:
    table: torch.Tensor
    board: torch.Tensor
    starts: tuple
    view: dict

    @cached_property
    def hints(self):
        return PublicHints(self.view)

    @property
    def hand(self):
        start = self.starts[_HAND]
        return self.table[start:start + len(self.view['hand'])]

    @cached_property
    def resources(self):
        return clone_resources(self.view)


class BehaviorClone(PlayerAttention):
    """C architecture: 260,166 parameters at 3/4/64 with the pinned vocabulary."""

    allow_order = False
    action_contract = 'public-view-choice/1'

    def __init__(self, spec=BC_SPEC):
        # The BC kind does not add the legacy split/order heads in the base class.
        super().__init__(spec, BC_HEAD)
        d = spec.width
        self.attn = nn.Sequential(*(nn.TransformerEncoderLayer(
            d, spec.heads, dim_feedforward=2*d, dropout=0,
            activation='gelu', batch_first=True, norm_first=True,
        ) for _ in range(spec.layers)))
        self.final_norm = nn.LayerNorm(d)
        self.other_head = deepcopy(self.head)
        # Base: board, op, five ordered target slots, selected count / 5.
        # Extra: held mean, held count / 5; play kind + panel or draw features.
        self.head = _ranker((TARGET_SLOTS + 4)*d + 7, d)
        self.discard_head = _ranker((TARGET_SLOTS + 3)*d + DRAW_FEATURES + 2, d)
        self.family_gate = _ranker(4*d + 4, d, 3)

    def _encode_batch(self, inputs, mask):
        return self.final_norm(super()._encode_batch(inputs, mask))

    def board_context_batch(self, views):
        views = list(views)
        if not views:
            raise ValueError('A behavior-cloning batch must contain at least one observation')
        cats, nums, refs = zip(*(encode(v) for v in views))
        states, _ = self._encoded_batch(zip(cats, nums))
        return [CloneContext(*self._table(z), self._area_starts(r), v)
                for z, r, v in zip(states, refs, views)]

    def board_context(self, view):
        return CloneContext(*self._encoded_context(*encode(view)), view)

    def _rankers(self):
        return self.head, self.discard_head, self.other_head

    def _projections(self, present):
        d = self.spec.width
        projected = {}
        for f in present:
            w = self._rankers()[f][0].weight
            op = self.ops.weight[_OP_INDEX['PlayHand' if f == 0 else 'Discard']] if f < 2 else self.ops.weight
            symbols = None
            if f == 0:
                symbols = self.symbol(play_symbol_ids().to(w.device))
                col = (TARGET_SLOTS + 3)*d + 2
                symbols = F.linear(symbols, w[:, col:col+d])
            projected[f] = F.linear(op, w[:, d:2*d]), symbols
        return projected

    def _candidate_affine(self, table, board, hand, part, projections):
        d = self.spec.width
        family = part.kind
        lin = self._rankers()[family][0]
        w = lin.weight
        op, symbols = projections[family]
        base_size = (2 + TARGET_SLOTS)*d
        base = F.linear(board, w[:, :d], lin.bias)
        if family == 2:
            ids, pointers = part.layout
            ids, pointers = ids.to(table.device), pointers.to(table.device)
            k = pointers.size(1)
            if k > TARGET_SLOTS:
                raise ValueError('候选动作目标数超过有序输入槽位')
            size = pointers.count_nonzero(dim=1).unsqueeze(1).div(5).to(table.dtype)
            return base + F.embedding(ids, op) + ordered_slots(table, pointers, w[:, 2*d:(2+k)*d]) + size*w[:, base_size]

        selection = part.selection
        k = selection.slots.shape[1]
        if k > TARGET_SLOTS:
            raise ValueError('候选动作目标数超过有序输入槽位')
        count = torch.as_tensor(selection.sizes, device=table.device).unsqueeze(1)
        hidden = (base + op + hand_slots(hand, selection, w[:, 2*d:(2+k)*d])
                  + count.div(5).to(table.dtype)*w[:, base_size])
        held_count = len(hand) - count.to(table.dtype)
        extra = base_size + 1
        held_projection = F.linear(hand, w[:, extra:extra+d])
        held = (held_projection.sum(0) - selected_sum(held_projection, selection)) / held_count.clamp_min(1)
        hidden = hidden + held.masked_fill(held_count == 0, 0) + (held_count/5)*w[:, extra+d]
        extra += d + 1
        if family == 0:
            hidden = hidden + symbols[torch.as_tensor(part.kinds, device=table.device, dtype=torch.long)]
            extra += d
        features = torch.as_tensor(part.features, device=table.device, dtype=table.dtype)
        return hidden + F.linear(features, w[:, extra:])

    def _proposals(self, board, resources, groups, hidden, scores):
        proposals = [board.new_zeros(self.spec.width) for _ in range(3)]
        for (kind, _), h, v in zip(groups, hidden, scores):
            proposals[kind] = v.softmax(0) @ h
        return torch.cat((board[0], *proposals, board.new_tensor(resources)))

    def family_scores(self, ctx, actions, selecting):
        if not actions:
            raise ValueError('A behavior-cloning decision must have at least one candidate')
        parts = tuple(clone_families(actions, ctx.starts, len(ctx.view['hand']), lambda: ctx.hints))
        projections = self._projections(p.kind for p in parts)
        groups = [(p.kind, p.indices) for p in parts]
        heads = self._rankers()
        hidden = [heads[p.kind][1](self._candidate_affine(ctx.table, ctx.board, ctx.hand, p, projections))
                  for p in parts]
        scores = [heads[p.kind][2](h).squeeze(-1) for p, h in zip(parts, hidden)]
        gate = self.family_gate(self._proposals(ctx.board, ctx.resources, groups, hidden, scores)) if selecting and len(groups) > 1 else None
        return scores, gate, groups

    def decision_scores(self, ctx, actions, selecting):
        scores, gate, groups = self.family_scores(ctx, actions, selecting)
        return merge_families(scores, groups), gate, groups

    def encoded_scores(self, batch):
        """Score precomputed public inputs, without building flat joint logits."""
        states, _ = self._encoded_batch((s.cat, s.num) for s in batch)
        projections = self._projections(sorted({p.kind for s in batch for p in s.families}))
        parts = [[] for _ in range(3)]
        for i, (s, z) in enumerate(zip(batch, states)):
            table, board = self._table(z)
            hand = table[s.hand_start:s.hand_start+s.hand_count]
            for p in s.families:
                affine = self._candidate_affine(table, board, hand, p, projections)
                parts[p.kind].append((i, affine))
        hidden, scores = [{} for _ in batch], [{} for _ in batch]
        for f, (head, rows) in enumerate(zip(self._rankers(), parts)):
            if not rows:
                continue
            ix, affine = zip(*rows)
            sizes = [len(h) for h in affine]
            h = head[1](torch.cat(affine) if len(affine) > 1 else affine[0])
            v = head[2](h).squeeze(-1)
            for i, act, logits in zip(ix, h.split(sizes), v.split(sizes)):
                hidden[i][f], scores[i][f] = act, logits
        groups = [[(p.kind, p.indices) for p in s.families] for s in batch]
        values = [[vs[f] for f, _ in gs] for vs, gs in zip(scores, groups)]
        gates = [None] * len(batch)
        compare = [i for i, s in enumerate(batch) if s.selecting and len(groups[i]) > 1]
        if compare:
            x = torch.stack([self._proposals(states[i][:1], batch[i].resources, groups[i],
                                            [hidden[i][f] for f, _ in groups[i]], values[i]) for i in compare])
            for i, gate in zip(compare, self.family_gate(x)):
                gates[i] = gate
        return list(zip(values, gates, groups))

    def forward_batch(self, views, actions_batch):
        """One joint-logit vector per observation; CE targets are executed actions."""
        views, actions_batch = list(views), list(actions_batch)
        if len(views) != len(actions_batch):
            raise ValueError('Observations and candidate batches must have the same length')
        if not views or any(not actions for actions in actions_batch):
            raise ValueError('Every observation must have at least one candidate')
        encoded = [encode_decision(v, a, -1) for v, a in zip(views, actions_batch)]
        return [joint_family_logits(*result) for result in self.encoded_scores(encoded)]

    def order_priority(self, ctx, move, n):
        raise RuntimeError('Behavior-clone trajectories do not supervise a hand-order policy')
