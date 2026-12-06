"""Paired sell -> buy/pick override for antezero 0.2, black-stake Plasma.

Call planner.override(e, idx, o, L, macro_choice) once per actor decision.
Use reset() on explicit episode resets if reusing an env/actor. The planner
never steps the env. All returned integers index the *current* op table.
"""
from collections import Counter
from dataclasses import asdict, dataclass
import numpy as np


@dataclass(frozen=True)
class TradeConfig:
    worlds: int = 2
    pairs: int = 4             # per eligible row
    rows: int = 4              # expanded rows per actor tick
    threshold: float = .13
    cash_weight: float = .014  # per dollar, with reduced value above interest cap
    growth_weight: float = .30
    critic_weight: float = .12


# obs/center.rs: center = 2 + data_gen.rs Joker discriminant (0..149).
GROWING = {2 + j for j in (20, 42, 43, 45, 48, 50, 54, 55, 57, 62, 63, 64,
                           67, 69, 73, 74, 85, 90, 95, 97, 102, 104, 119,
                           123, 136, 143, 145, 147)}


def _row(o, r):
    return {k: np.asarray(getattr(o, k)[r]) for k in
            ('ops', 'glob_f', 'glob_i', 'tok_f', 'tok_i', 'n_tokens', 'n_ops')}


def _tokens(d):
    return d['tok_i'][:int(d['n_tokens'])]


def _plain(op):
    return not np.any(op[2:7])


def _key(d, t):
    # Includes zone, center, edition, slot, aux, stickers; excludes price,
    # which can change on sale. The confirmation also checks the new price.
    return (*map(int, d['tok_i'][t]), *map(float, d['tok_f'][t, 15:19]))


def _opmap(d, kind, zone):
    result = {}
    ts = _tokens(d)
    for j, op in enumerate(d['ops'][:int(d['n_ops'])]):
        t = int(op[1])
        if (op[0] == kind and _plain(op) and 0 <= t < len(ts) and
                ts[t, 0] == zone and ts[t, 7] == op[7] and 2 <= ts[t, 1] < 152):
            result[_key(d, t)] = (j, t)
    return result


def _stamp(d):
    # Natural visible post-sale state, independent of padding, op order and
    # build-preview switches. No seed, deck sequence or object id in tags.
    ts = _tokens(d)
    mask = (ts[:, 0] > 0) & (ts[:, 0] <= 10)
    f = np.asarray(d['glob_f'], dtype=np.float32)
    return (tuple(d['glob_i']), np.round(np.r_[f[:33], f[34:155], f[161:]], 4).tobytes(),
            ts[mask].astype(np.int32).tobytes(),
            np.asarray(d['tok_f'][:len(ts)][mask, :26], dtype=np.float32).tobytes())


def _owned(d):
    return [(int(t[1]), int(t[5])) for t in _tokens(d) if t[0] == 2]


def _cash(d):
    f = d['glob_f']; money = float(f[7]) * 25
    return .30 * money + .70 * min(money, max(0., float(f[16]) * 25))


def _value(d, cfg):
    f = d['glob_f']
    # Boss capacity.log_ratio (best hand x hands / target) and empirical
    # clear fraction, NOT the item's single-hand incremental preview.
    return .52 * float(f[155]) + .75 * float(f[157]) + cfg.cash_weight * _cash(d)


def _step(g, j):
    # Both the op row and the code decoder's slot numbering are 0-based.
    try:
        cmd = g.factored_to_code(int(j), 0, 0, 0)
        if cmd is None:
            return None
        g.step(cmd)
    except (ValueError, RuntimeError):
        return None
    if not g.is_terminal():
        return g.encode(0, False, True, False)
    return None


class TradePlanner:
    def __init__(self, model, critic_look, config=None):
        self.cfg = config if isinstance(config, TradeConfig) else TradeConfig(**(config or {}))
        c = self.cfg
        if not (1 <= c.worlds <= 8 and 1 <= c.pairs <= 32 and 1 <= c.rows <= 128
                and all(np.isfinite(v) and v >= 0 for v in asdict(c).values())):
            raise ValueError('invalid trade budget/weights')
        self.look = critic_look  # model has already contributed via macro_choice
        self.stats = Counter()
        self.reset()

    def reset(self):
        self.env = None
        self.pending = {}
        self.last = {}

    def report(self):
        return {'config': asdict(self.cfg), 'counts': dict(self.stats)}

    def override(self, env, idx, o, L, local):
        if env is not self.env:
            self.reset(); self.env = env
        # A commitment lives exactly one actor call, including absent rows.
        pending, self.pending = self.pending, {}
        out = local.copy()
        for r, i in enumerate(idx):
            slot = int(i)
            if not (4 <= int(o.glob_i[r,1]) <= 8 and int(o.glob_i[r,2]) == 13) or int(o.glob_i[r, 0]) not in (2, 3):
                self.last.pop(slot, None)
                continue
            d = _row(o, r)
            shop = d['glob_i'][0] == 2
            kind, zone = (8, 4) if shop else (15, 7)
            if slot in pending:
                stamp, target = pending[slot]
                buy = _opmap(d, kind, zone).get(target)
                if buy is not None and _stamp(d) == stamp:
                    out[r] = buy[0]; self.stats['confirmed'] += 1; self.stats['confirmed_shop' if shop else 'confirmed_pack']+=1
                else:
                    self.stats['cancelled'] += 1
                continue
            f = d['glob_f']; selected = d['ops'][int(local[r])]
            if (f[33] < .5 or f[11] < f[10] or (f[156]>2.5 and f[159]>2.5 and f[0]<.72) or not _plain(selected)
                    or selected[0] not in (5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16)):
                continue
            sells = _opmap(d, 6, 2)
            direct = _opmap(d, kind, zone)
            offers = [(t, _key(d, t)) for t, tok in enumerate(_tokens(d))
                      if tok[0] == zone and 2 <= tok[1] < 152 and _key(d, t) not in direct]
            pairs = []
            for s, (j, t) in sells.items():
                if d['tok_f'][t, 15]:
                    continue
                for u, target in offers:
                    # Marginal token previews only prioritize work; not the decision.
                    prior = float(d['tok_f'][t, 26] + d['tok_f'][u, 26])
                    pairs.append((prior, s, target))
            if not pairs:
                continue
            stamp = _stamp(d)
            if self.last.get(slot) == stamp:
                continue
            self.last[slot] = stamp
            self.stats['examined'] += 1  # No budgets shared across separate runs.
            keys = [(s, t) for _, s, t in sorted(pairs, reverse=True)[:self.cfg.pairs]]
            choice = self._compare(env.game(slot), d, slot, keys, kind, zone)
            if choice is not None:
                s, target, post = choice
                out[r] = sells[s][0]
                self.pending[slot] = post, target
                self.stats['planned'] += 1
        return out

    def _compare(self, game, live, slot, keys, kind, zone):
        cfg = self.cfg
        gains = {pair: [] for pair in keys}
        stamps = {}
        for k in range(cfg.worlds):
            w = game.clone()
            w.resample_hidden(f'TRADE1:{round(float(live["glob_f"][1])*24)}:{round(float(live["glob_f"][7])*25)}:{k}')
            base = w.encode(0, False, True, False)
            if _stamp(base) != _stamp(live) or base['glob_f'][33] < .5:
                return None
            owned = _owned(base)
            sold = {}; finals = []; ids = []
            for s, target in keys:
                if s not in sold:
                    sale = _opmap(base, 6, 2).get(s)
                    if sale is None:
                        continue
                    a = w.clone()
                    post = _step(a, sale[0])
                    # Reject sales that replace the seller or change the market phase.
                    n = s[7]
                    if (post is None or post['glob_i'][0] != base['glob_i'][0] or
                            _owned(post) != owned[:n] + owned[n+1:]):
                        sold[s] = None
                    else:
                        sold[s] = a, post, _opmap(post, kind, zone), _stamp(post)
                if sold[s] is None:
                    continue
                a, post, buys, stamp = sold[s]
                buy = buys.get(target)
                if buy is None or stamp != stamps.setdefault(s, stamp):
                    continue
                after = _step(a.clone(), buy[0])
                if (after is None or after['glob_f'][33] < .5 or
                        not np.array_equal(base['glob_i'][4:5], after['glob_i'][4:5]) or
                        Counter(_owned(after)) != Counter(_owned(post) + [(target[1], target[5])])):
                    continue
                finals.append(after); ids.append((s, target))
            if not finals:
                return None
            # Only compare critic predictions at like phases (last pack pick
            # often closes the pack). Preview and cash remain phase-independent.
            critic = np.zeros(len(finals))
            comparable = [j for j, d in enumerate(finals) if d['glob_i'][0] == base['glob_i'][0]]
            if comparable and cfg.critic_weight and self.look is not None:
                import torch
                with torch.no_grad():
                    p = np.asarray(self.look.worth([base] + [finals[j] for j in comparable]))
                critic[comparable] = p[1:] - p[0]
            for pair, d, cv in zip(ids, finals, critic):
                s, target = pair
                # A fresh scaling card does not inherit the old one's progress.
                growth_loss = float(s[1] in GROWING) * (1. - .35 * (target[1] in GROWING))
                horizon = max(.20, 1. - float(base['glob_f'][0]))
                gains[pair].append(_value(d, cfg) - _value(base, cfg) + cfg.critic_weight * cv
                                   - cfg.growth_weight * horizon * growth_loss)
        best, winner = cfg.threshold, None
        for (s, t), vals in gains.items():
            if len(vals) == cfg.worlds:
                self.stats['legal_pairs'] += 1
                merit = np.mean(vals) - .5 * np.std(vals) / np.sqrt(cfg.worlds)
                if merit > best:
                    best, winner = merit, (s, t, stamps[s])
        return winner
