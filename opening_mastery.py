"""Public plain-card curriculum. No engine rollouts or checkpoint I/O.

Persist the returned progress with the corresponding model weights. ``samples``
counts completed training examples; ``validated`` is the cursor at the last
complete exam. ``metrics[kind][order]`` records hands, top-score hits and mean
per-hand worst absolute log1p score error (n/hits/log_error). Partial exams are
restarted without another training update. Only status='done' admits RL.
Bump SCHEMA when changing the bank, teacher, acceptance or update schedule.
"""
from collections import Counter
from functools import lru_cache
import math
import random

import torch

from opening_assist import RANK, play_scores
from opening_pretrain import opening

SCHEMA = 'opening-mastery/1'
KINDS = ('High Card', 'Pair', 'Two Pair', 'Three of a Kind', 'Straight', 'Flush',
         'Full House', 'Four of a Kind', 'Straight Flush')
ORDERS = ('original', 'shuffled')
TRAIN_PER_KIND, EXAM_PER_KIND = 16, 10
EPOCH_SIZE = 2 * len(KINDS) * TRAIN_PER_KIND
MAX_EPOCHS = 6
MIN_HIT_RATE, MAX_LOG_ERROR = .90, .04
RATE = .18
# Public planet chip/mult increments in KINDS order.
LEVEL_STEP = ((10, 1), (15, 1), (20, 1), (20, 2), (30, 3), (15, 2), (25, 2), (30, 3), (40, 4))
RANK_NAME = {v: k for k, v in RANK.items()}
SUITS = ('Clubs', 'Diamonds', 'Hearts', 'Spades')


@lru_cache(1)
def _template():
    # Discard the game and opaque handles. Only a projected view and public
    # slot combinations survive. All examples have eight unforced cards.
    _, _, view, plays = opening('b_red', 1, 'MASTERY1')
    return view, plays


def _view(cards, levels):
    base, plays = _template()
    faces = [(RANK_NAME[r], SUITS[s]) for r, s in cards]
    held = set(faces)
    hand = [dict(base['hand'][0], rank=r, suit=s) for r, s in faces]
    catalog = [dict(c, remaining=int((c['rank'], c['suit']) not in held)) for c in base['catalog']]
    panel = dict(base['hands'])
    for name, (chips, mult), up in zip(KINDS, LEVEL_STEP, levels):
        h = panel[name]
        panel[name] = dict(h, level=h['level'] + up, chips=h['chips'] + up * chips, mult=h['mult'] + up * mult)
    return dict(base, hand=hand, catalog=catalog, hands=panel), plays


def _kind(cards):
    ranks = sorted(r for r, _ in cards)
    counts = sorted(Counter(ranks).values(), reverse=True)
    straight = len(counts) == 5 and (ranks[-1] - ranks[0] == 4 or ranks == [2, 3, 4, 5, 14])
    flush = len(cards) == 5 and len({s for _, s in cards}) == 1
    if straight and flush: return KINDS[8]
    if counts[0] == 4: return KINDS[7]
    if counts == [3, 2]: return KINDS[6]
    if flush: return KINDS[5]
    if straight: return KINDS[4]
    if counts[0] == 3: return KINDS[3]
    if counts[:2] == [2, 2]: return KINDS[2]
    return KINDS[int(counts[0] == 2)]


def _candidate(rng, k):
    rs = rng.sample(range(2, 15), 8)
    if k in (4, 5, 8):
        start = rng.randrange(1, 11)
        run = [14 if i == 1 else i for i in range(start, start + 5)] if k != 5 else rs[:5]
        suit = rng.randrange(4)
        cards = [(r, rng.randrange(4) if k == 4 else suit) for r in run]
        deck = [(r, s) for r in range(2, 15) for s in range(4) if (r, s) not in cards]
        cards.extend(rng.sample(deck, 3))
    else:
        pattern = {0: (), 1: (2,), 2: (2, 2), 3: (3,), 6: (3, 2), 7: (4,)}[k]
        cards = [(r, s) for r, n in zip(rs, pattern + (1,) * (8 - sum(pattern))) for s in rng.sample(range(4), n)]
    return tuple(sorted(cards, reverse=True))


@lru_cache(1)
def _banks():
    """Keep faces/levels only. Canonical faces are globally unique before permuting."""
    used, banks = set(), []
    for split, size in enumerate((TRAIN_PER_KIND, EXAM_PER_KIND)):
        rows = []
        for i in range(size):
            for k, name in enumerate(KINDS):
                rng = random.Random(f'{SCHEMA}/{split}/{i}/{k}')
                for _ in range(1000):
                    levels = tuple(rng.randrange(2) if i % 2 else 0 for _ in KINDS)
                    cards = _candidate(rng, k)
                    if cards in used: continue
                    v, plays = _view(cards, levels)
                    scores = play_scores(v, plays)
                    best = max(scores.values())
                    if all(_kind([cards[j] for _, j in plays[a].targets]) == name
                           for a, score in scores.items() if score == best): break
                else: raise RuntimeError(f'No unambiguous {name} example')
                used.add(cards)
                shuffled = tuple(rng.sample(cards, len(cards)))
                if shuffled == cards: shuffled = cards[1:] + cards[:1]
                rows.append((name, cards, shuffled, levels))
        banks.append(tuple(rows))
    return tuple(banks)


def _example(split, index):
    rows = _banks()[split]
    order, i = divmod(index % (2 * len(rows)), len(rows))
    name, orig, shuffled, levels = rows[i]
    view, plays = _view(shuffled if order else orig, levels)
    scores = play_scores(view, plays)
    return name, ORDERS[order], view, plays, [scores[a] for a in range(len(plays))]


def _outputs(model, view, plays, scores):
    logits, pred = model.mastery_outputs(view, plays)
    if logits.shape != pred.shape or tuple(pred.shape) != (len(scores),):
        raise ValueError('mastery_outputs must return aligned play vectors')
    if not (torch.isfinite(logits).all() and torch.isfinite(pred).all()):
        raise ValueError('Non-finite mastery output')
    return logits, pred, pred.new_tensor(scores).log1p()


@torch.no_grad()
def _exam(model, stop):
    model.eval()
    out = {k: {o: dict(n=0, hits=0, log_error=0.) for o in ORDERS} for k in KINDS}
    for i in range(2 * EXAM_PER_KIND * len(KINDS)):
        if stop(): return None
        k, o, v, plays, scores = _example(1, i)
        logits, pred, target = _outputs(model, v, plays, scores)
        m = out[k][o]
        m['n'] += 1
        # No optimistic tie-break for indistinguishable logits; any actual
        # score winner is fine, including different kickers.
        m['hits'] += int((target[logits == logits.max()] == target.max()).all())
        m['log_error'] += float((pred - target).abs().max()) / EXAM_PER_KIND
    return out


def _passed(metrics):
    return all(m['hits'] >= MIN_HIT_RATE * m['n'] and m['log_error'] <= MAX_LOG_ERROR
               for orders in metrics.values() for m in orders.values())


def clean_progress(state):
    if not isinstance(state, dict) or state.get('schema') != SCHEMA:
        raise ValueError('Unknown mastery bank')
    status, n, checked, metrics = (state.get(k) for k in ('status', 'samples', 'validated', 'metrics'))
    limit = MAX_EPOCHS * EPOCH_SIZE
    if (status not in ('running', 'done', 'limited') or type(n) != int or type(checked) != int
            or not 0 <= checked <= n <= limit or checked % EPOCH_SIZE or n - checked > EPOCH_SIZE):
        raise ValueError('Invalid mastery cursor')
    if not isinstance(metrics, dict) or set(metrics) != (set(KINDS) if checked else set()):
        raise ValueError('Missing mastery metrics')
    for orders in metrics.values():
        if not isinstance(orders, dict) or set(orders) != set(ORDERS): raise ValueError('Missing order metrics')
        for m in orders.values():
            if (not isinstance(m, dict) or type(m.get('n')) != int or m['n'] != EXAM_PER_KIND
                    or type(m.get('hits')) != int or not 0 <= m['hits'] <= m['n']
                    or type(m.get('log_error')) not in (float, int) or not 0 <= m['log_error'] < math.inf):
                raise ValueError('Invalid exam metric')
    passed = bool(checked and _passed(metrics))
    if ((status == 'done') != passed or (status == 'limited') != (checked == limit and not passed)
            or (status != 'running' and n != checked)):
        raise ValueError('Invalid mastery gate')
    return dict(schema=SCHEMA, status=status, samples=n, validated=checked, metrics=metrics)


def needs_warmup(progress):
    return progress is None or clean_progress(progress)['status'] != 'done'


def warmup(model, progress, stop, commit, *, batch=8, on_progress=None):
    """False blocks RL, including subsequent calls at the hard limit. Stateless SGD."""
    state = (dict(schema=SCHEMA, status='running', samples=0, validated=0, metrics={})
             if progress is None else clean_progress(progress))
    if state['status'] != 'running': return state['status'] == 'done'
    if type(batch) != int or batch < 1: raise ValueError('batch must be positive')

    def finish(status):
        state['status'] = status
        commit(dict(state))
        return status == 'done'

    while not stop():
        n = state['samples']
        if n - state['validated'] == EPOCH_SIZE:
            metrics = _exam(model, stop)
            if metrics is None or stop(): break
            state.update(validated=n, metrics=metrics)
            if _passed(metrics): return finish('done')
            if n == MAX_EPOCHS * EPOCH_SIZE: return finish('limited')
            continue
        model.train()
        params = [p for p in model.teacher_module().parameters() if p.requires_grad]
        sums = [None] * len(params)
        count = min(batch, EPOCH_SIZE - n % EPOCH_SIZE)
        for i in range(n, n + count):
            if stop(): return finish('running')
            _, _, v, plays, scores = _example(0, i)
            _, pred, target = _outputs(model, v, plays, scores)
            error = (pred - target).square()
            # Regress scores, not policy probabilities. Balance numerous low
            # scoring kickers against the rarer, most consequential best plays.
            loss = .5 * (error.mean() + error[target == target.max()].mean())
            grads = torch.autograd.grad(loss, params, allow_unused=True)
            for j, g in enumerate(grads):
                if g is not None: sums[j] = g if sums[j] is None else sums[j] + g
        if stop(): break
        with torch.no_grad():
            for p, g in zip(params, sums):
                if g is not None: p.add_(g, alpha=-RATE / count)
        state['samples'] += count
        if on_progress is not None: on_progress(dict(state))
    return finish('running')
