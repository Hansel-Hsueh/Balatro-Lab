"""Use the fitted Blue Stake joker values when choosing purchases and replacements.

The advisor receives visible token and legal action arrays. A planned sale is
followed by a purchase only after the game offers it in the new observation.
"""
from collections import Counter

import numpy as np

from native_visible import CENTER


class ShopChoices:
    def __init__(self, coefficients, strength):
        self.table = np.array(coefficients)
        assert self.table.shape == (2, 150, 2)
        self.strength = strength
        self.pending = {}
        self.counts = Counter()

    def choose(self, slot, d, choice):
        phase = int(d["glob_i"][0])
        follow = self.pending.pop(slot, None)
        if phase not in (2, 3):
            return choice
        ints = d["tok_i"][:int(d["n_tokens"])]
        vals = d["tok_f"][:len(ints)]
        ops = d["ops"][:int(d["n_ops"])]
        f = d["glob_f"]
        kind = 8 if phase == 2 else 15
        zone = 4 if phase == 2 else 7
        buy = {int(op[1]): i for i, op in enumerate(ops)
               if op[0] == kind and op[3] == 0 and op[6] == 0}
        offers = np.flatnonzero((ints[:, 0] == zone) & (ints[:, 1] >= 2) & (ints[:, 1] < 152))
        if not len(offers):
            return choice
        held = np.flatnonzero(ints[:, 0] == 2)
        identity = lambda t: tuple(ints[t, [1, 5, 7]])
        stamp = (phase, float(f[0]), float(f[1]))
        if follow is not None and follow[0] == stamp:
            for t in offers:
                if identity(t) == follow[1] and t in buy and list(ints[held, 1]) == follow[2]:
                    self.counts["confirmed_swap"] += 1
                    return buy[t]
        if ops[choice, 0] not in (6, 7, 8, 9, 10, 11, 12, 13, 15, 16):
            return choice
        cash = float(f[7] * 25)
        early = (8 - round(float(f[0]) * 8)) / 7
        danger = np.clip(1.2 - float(f[156]), 0., 1.)
        slope = self.table[0] + self.table[1] * (2 * early - 1)
        value = .76 * slope[:, 0] + .24 * slope[:, 1]
        def worth(t, owned):
            center = int(ints[t, 1])
            sticker = (-.035 * vals[t, 18] - .027 * vals[t, 16] -
                       .017 * vals[t, 15] * early)
            # The engine's public item preview compares selling an owned joker
            # with keeping it. An offered joker instead previews acquiring it.
            change = (-1 if owned else 1) * float(vals[t, 26])
            combat = np.clip(change, -1.8, 1.8) * (.032 + danger * .022)
            edition = int(ints[t, 5])
            extra = .052 if edition == 1 else .015 if edition in (2, 3) else .075 if edition == 4 else 0
            return float(value[center - 2] + combat + extra + sticker)
        sell = {int(op[1]): i for i, op in enumerate(ops) if op[0] == 6}
        replaceable = [t for t in held if t in sell and 2 <= ints[t, 1] < 152 and ints[t, 5] != 4]
        # Hold essential late boss insurance and preserve working copy/scaling combos.
        protected = {CENTER[k] for k in ("j_blueprint", "j_brainstorm", "j_mr_bones")}
        replaceable = [t for t in replaceable if ints[t, 1] not in protected]
        best = 0.
        action, plan = choice, None
        for t in offers:
            score = worth(t, False)
            cost = float(vals[t, 2] * 10) if phase == 2 else 0.
            price = .003 * cost + .0035 * max(0, min(cost, 25 - cash + cost)) * early
            margin = (.082 if self.strength == 1 else .042) + price
            if t in buy:
                gain = score - margin
                if gain > best:
                    best, action, plan = gain, buy[t], None
            elif len(held) >= round(float(f[10]) * 5):
                for s in replaceable:
                    if cash + vals[s, 3] * 10 - cost < f[31] * 20 - .01:
                        continue
                    gain = score - worth(s, True) - margin - .024
                    if gain > best:
                        best, action = gain, sell[s]
                        plan = (stamp, identity(t), [ints[h, 1] for h in held if h != s])
        if plan is not None:
            self.pending[slot] = plan
        if action != choice:
            self.counts["sale" if plan else "acquire"] += 1
        return action
