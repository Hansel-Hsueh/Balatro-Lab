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

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from attention_spec import AttentionSpec
from player_attention import (
    AREAS, BC_HEAD, PlayerAttention, TARGET_SLOTS, encode, vocab,
)
from player_choice import families, joint_logits
from player_preview import DRAW_FEATURES, PLAY_KINDS, PublicHints, hand_selection


BC_SPEC = AttentionSpec(3, 4, 64)
_HAND = AREAS.index('hand')


@lru_cache(1)
def _play_symbols():
    return tuple(vocab().get(kind, 1) if kind else 0 for kind in PLAY_KINDS)


def _ranker(inputs, width, outputs=1):
    result = nn.Sequential(nn.Linear(inputs, width), nn.Tanh(), nn.Linear(width, outputs))
    nn.init.zeros_(result[-1].weight)
    nn.init.zeros_(result[-1].bias)
    return result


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
        target = next((b['score'] for b in self.view['blinds'].values()
                       if b['status'] == 'CURRENT'), 0)
        round_ = self.view['round']
        money = self.view['money']
        return (
            log1p(max(0, target - round_['chips'])),
            log1p(max(0, round_.get('hands_left', 0))),
            log1p(max(0, round_.get('discards_left', 0))),
            copysign(log1p(abs(money)), money),
        )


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

    def _encode_batch(self, inputs, padding):
        # nn.Sequential cannot forward a key-padding mask to all its children.
        for layer in self.attn:
            inputs = layer(inputs, src_key_padding_mask=padding)
        return self.final_norm(inputs)

    def _attend_entities(self, x):
        padding = torch.zeros((1, len(x)), dtype=torch.bool, device=x.device)
        z = self._encode_batch(x.unsqueeze(0), padding)[0]
        return torch.cat((z.new_zeros(1, self.spec.width), z)), z[:1]

    def board_context_batch(self, views):
        """Encode differently sized public observations in one attention batch."""
        views = list(views)
        if not views:
            raise ValueError('A behavior-cloning batch must contain at least one observation')
        encoded = [encode(view) for view in views]
        lengths = [len(cat) for cat, _, _ in encoded]
        device, dtype = self.symbol.weight.device, self.symbol.weight.dtype
        cat = pad_sequence([x[0] for x in encoded], batch_first=True).to(device)
        num = pad_sequence([x[1] for x in encoded], batch_first=True).to(device=device, dtype=dtype)
        batch, width = cat.shape[:2]
        inputs = self._entity_inputs(cat.flatten(0, 1), num.flatten(0, 1))
        inputs = inputs.reshape(batch, width, self.spec.width)
        padding = (torch.arange(width, device=device)[None, :]
                   >= torch.tensor(lengths, device=device)[:, None])
        encoded_states = self._encode_batch(inputs, padding)
        contexts = []
        for i, (view, (_, _, refs), count) in enumerate(zip(views, encoded, lengths)):
            z = encoded_states[i, :count]
            table = torch.cat((z.new_zeros(1, self.spec.width), z))
            contexts.append(CloneContext(table, z[:1], self._area_starts(refs), view))
        return contexts

    def board_context(self, view):
        return self.board_context_batch([view])[0]

    def _candidate_hidden(self, ctx, actions, family):
        """Factor the first affine layer so targets are projected before gathering."""
        d = self.spec.width
        head = (self.head, self.discard_head, self.other_head)[family]
        lin = head[0]
        w = lin.weight
        table = ctx.table
        ids, pointers, _, size = self.action_layout(ctx.starts, actions)
        ids = ids.to(device=table.device)
        pointers = pointers.to(device=table.device)
        size = size.to(device=table.device, dtype=table.dtype)
        k = pointers.size(1)
        if k > TARGET_SLOTS:
            raise ValueError('候选动作目标数超过有序输入槽位')
        rows = table.size(0)
        slot_w = w[:, 2*d:(2+k)*d].reshape(d, k, d).transpose(0, 1).reshape(k*d, d)
        slots = F.linear(table, slot_w).reshape(rows, k, d).transpose(0, 1).reshape(k*rows, d)
        shifted = pointers + torch.arange(k, device=table.device)*rows
        base_size = (2 + TARGET_SLOTS)*d
        hidden = (F.linear(ctx.board, w[:, :d], lin.bias)
                  + F.embedding(ids, F.linear(self.ops.weight, w[:, d:2*d]))
                  + F.embedding(shifted, slots).sum(1)
                  + size*w[:, base_size])
        if family < 2:
            hand = ctx.hand
            selection = hand_selection(actions, len(hand))
            selected_slots = torch.as_tensor(selection.slots, device=table.device)
            held_count = len(hand) - torch.as_tensor(
                selection.sizes, device=table.device, dtype=table.dtype,
            ).unsqueeze(1)
            extra = base_size + 1
            held_projection = F.linear(hand, w[:, extra:extra+d])
            selected = F.embedding(selected_slots, F.pad(held_projection, (0, 0, 1, 0))).sum(1)
            held = (held_projection.sum(0) - selected) / held_count.clamp_min(1)
            held = held.masked_fill(held_count == 0, 0)
            hidden = hidden + held + (held_count/5)*w[:, extra+d]
            extra += d + 1
            if family == 0:
                kinds, panel = ctx.hints.play_panel(selection)
                symbols = self.symbol(torch.tensor(_play_symbols(), device=table.device))
                kind_projection = F.linear(symbols, w[:, extra:extra+d])
                hidden = hidden + kind_projection[torch.as_tensor(kinds, device=table.device)]
                features = torch.as_tensor(panel, device=table.device, dtype=table.dtype)
                hidden = hidden + F.linear(features, w[:, extra+d:])
            else:
                features = torch.as_tensor(ctx.hints.discard_rows(selection),
                                           device=table.device, dtype=table.dtype)
                hidden = hidden + F.linear(features, w[:, extra:])
        return head[1](hidden)

    def decision_scores(self, ctx, actions, selecting):
        if not actions:
            raise ValueError('A behavior-cloning decision must have at least one candidate')
        groups = families(actions)
        compare = selecting and len(groups) > 1
        heads = (self.head, self.discard_head, self.other_head)
        proposals = [ctx.board.new_zeros(self.spec.width) for _ in range(3)]
        scores, rows = [], []
        for family, indices in groups:
            hidden = self._candidate_hidden(ctx, [actions[i] for i in indices], family)
            values = heads[family][2](hidden).squeeze(-1)
            # Full BC gradients can train the shared encoder through the gate.
            if compare:
                proposals[family] = values.softmax(0) @ hidden
            scores.append(values)
            rows.extend(indices)
        flat = torch.cat(scores)
        raw = torch.empty_like(flat).index_copy(
            0, torch.tensor(rows, device=flat.device), flat,
        )
        gate = self.family_gate(torch.cat((ctx.board[0], *proposals,
                                          ctx.board.new_tensor(ctx.resources)))) if compare else None
        return raw, gate, groups

    def forward_batch(self, views, actions_batch):
        """One joint-logit vector per observation; CE targets are executed actions."""
        views, actions_batch = list(views), list(actions_batch)
        if len(views) != len(actions_batch):
            raise ValueError('Observations and candidate batches must have the same length')
        if any(not actions for actions in actions_batch):
            raise ValueError('Every observation must have at least one candidate')
        contexts = self.board_context_batch(views)
        result = []
        for ctx, actions in zip(contexts, actions_batch):
            raw, gate, groups = self.decision_scores(ctx, actions, ctx.view['state'] == 'SELECTING_HAND')
            result.append(joint_logits(raw, gate, groups))
        return result

    def order_priority(self, ctx, move, n):
        raise RuntimeError('Behavior-clone trajectories do not supervise a hand-order policy')
