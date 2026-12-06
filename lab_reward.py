"""Reward accounting for the interactive workbench (not a policy input)."""
import math
from fractions import Fraction

from outcome import true_win

BLINDS = ('SMALL', 'BIG', 'BOSS')
ANTE_COUNT = 8
MAX_REWARD = 500
REWARD_KEYS = {'win_total', 'ante_rewards', 'chip_share'}


def first_ante_rewards():
    return dict(win_total=1., ante_rewards=[[.1, .2, .7]] + [[0., 0., 0.] for _ in range(ANTE_COUNT-1)],
                chip_share=.25, loss_discard_penalty=0.)


def budget_config(c):
    total, rows, share = (c[k] for k in ('win_total', 'ante_rewards', 'chip_share'))
    if type(total) not in (int, float) or not 0 <= total <= MAX_REWARD:
        raise ValueError(f'整局通关总奖励须为 0–{MAX_REWARD}')
    if type(share) not in (int, float) or not 0 <= share <= 1:
        raise ValueError('筹码引导比例须为 0–100%')
    if not isinstance(rows, list) or len(rows) != ANTE_COUNT or any(
            not isinstance(row, list) or len(row) != len(BLINDS) for row in rows):
        raise ValueError('预发额度须有 8 行，每行填写小盲、大盲、Boss 的额度')
    amounts = [x for row in rows for x in row]
    if any(type(x) not in (int, float) or not 0 <= x <= MAX_REWARD for x in amounts):
        raise ValueError(f'预发额度须在 0–{MAX_REWARD} 之间')
    # Compare as decimals (not binary floats): .1 + .2 fits a budget of .3.
    if sum(Fraction(str(x)) for x in amounts) > Fraction(str(total)):
        raise ValueError('预发额度之和不能超过整局通关总奖励')
    return {**c, 'ante_rewards': [row.copy() for row in rows]}


def advance(water, key, before, after):
    old = max(water.get(key, 0.), before)
    new = max(old, after)
    water[key] = new
    return new-old


class Bill:
    """One budget per (ante, blind type), with a final top-up on verified wins.

    Existing flat recipes can still run with their original rules. The first
    five detail slots keep their old meaning; slot 5 is the new win top-up.
    """
    def __init__(self, c):
        self.c = c
        self.budget = c.get('ante_rewards')
        self.parts = [0.] * (5 if self.budget is None else 6)
        self.counts = [0]*3
        self.clears = self.chips = 0
        self.first_small = False
        self.high_water = {}
        self.cleared = set()
        self.progress = 0.
        self.loss_discards = None
        self.loss_recorded = False
        self.paid = {}
        self.budget_water = {}
        self.settled = False

    def __call__(self, v, method, n):
        if self.settled:
            return 0.
        in_blind = v['state'] == 'SELECTING_HAND'
        blind = next((x for x in v['blinds'].values() if x.get('status') == 'CURRENT'), {}) if in_blind else {}
        kind, ante = blind.get('type'), v.get('ante_num')
        idx = BLINDS.index(kind) if kind in BLINDS else None
        key = (v.get('round_num'), ante, kind)
        clear = idx is not None and n['state'] in ('ROUND_EVAL', 'SHOP') and key not in self.cleared
        play = in_blind and method == 'play'
        final = False
        if self.budget is not None and clear and kind == 'BOSS' and ante == ANTE_COUNT:
            final = bool(n.get('won') and true_win(v, method, n))
            clear = final

        gain, ratios = 0., None
        if play:
            before, after = v['round']['chips'], n['round']['chips']
            self.chips += max(0, after-before)  # descriptive only, including overflow
            target = blind.get('score')
            if type(target) in (int, float) and math.isfinite(target) and target > 0:
                ratios = (min(1., max(0., before/target)), min(1., max(0., after/target)))
                gain = advance(self.high_water, key, *ratios)
                self.progress += gain

        a = b = penalty = top_up = 0.
        if self.budget is None:
            if clear:
                a = self.c[kind.lower()]
            b = gain*self.c['blind_progress']
        elif idx is not None and type(ante) is int and 1 <= ante <= ANTE_COUNT:
            cap = self.budget[ante-1][idx]
            slot = ante, idx  # a voucher that reduces ante must not reset the reward budget
            paid = self.paid.get(slot, 0.)
            if paid < cap:
                if ratios is not None:
                    step = advance(self.budget_water, slot, *ratios)
                    b = min(cap-paid, cap*self.c['chip_share']*step)
                if clear:
                    a = max(0., cap-paid-b)
                    self.paid[slot] = cap
                elif b:
                    self.paid[slot] = paid+b

        if clear:
            self.cleared.add(key)
            self.clears += 1
            self.first_small |= kind == 'SMALL' and ante == 1
            self.counts[idx] += 1
            self.parts[idx] += a
        self.parts[3] += b
        if in_blind and n['state'] == 'GAME_OVER' and not self.loss_recorded:
            self.loss_recorded = True
            remaining = n['round'].get('discards_left')
            if type(remaining) is int and remaining >= 0:
                self.loss_discards = remaining
                penalty = -remaining*self.c.get('loss_discard_penalty', 0.)
                self.parts[4] += penalty
        if final:
            self.settled = True
            top_up = max(0., self.c['win_total']-math.fsum(self.paid.values()))
            self.parts[5] = top_up
        return a+b+penalty+top_up
