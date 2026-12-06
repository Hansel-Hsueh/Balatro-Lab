"""One resumable supervised warm-up on public first-small-blind hands."""
import math
import secrets

import numpy as np
import torch
from jackdaw.core import Game, IllegalActionError

from opening_assist import DEFAULT_SAMPLES, MAX_SAMPLES, play_scores
from player_actions import moves
from player_observation import project
from player_runner import apply_update
from train import seed_for

ATTEMPTS_PER_SAMPLE = 4
RATE = .08  # Stateless SGD: exact same update schedule after a batch-boundary resume.
PROBES = 32


def opening(back, stake, seed):
    game = Game.new(back=back, stake=stake, seed=seed)
    key = secrets.randbits(64)
    start = project(game.player_view(key))
    select = next(a for a in moves(start) if a.op == 'SelectBlind')
    game.step(select.engine())
    view = project(game.player_view(key))
    view['history'] = [(dict(op=select.op, ante_num=start['ante_num'], round_num=start['round_num']), [])]
    return game, key, view, [a for a in moves(view, allow_swap=False) if a.op == 'PlayHand']


def teacher_loss(logits, scores):
    # Any play attaining the best immediate score is correct. Supervise only
    # their combined mass conditional on playing, not how it is split.
    keys = list(scores)
    best = max(scores.values())
    chosen = [i for i, k in enumerate(keys) if scores[k] == best]
    if len(chosen) == len(keys):return logits[keys[0]] * 0.  # no ranking signal
    return -logits[keys].log_softmax(0)[chosen].logsumexp(0)


@torch.no_grad()
def probe_score(model, back, stake, i):
    """Engine outcome for one network-selected play; no teacher."""
    model.eval()
    game, key, view, actions = opening(back, stake, seed_for('WARMUP_CHECK', i))
    rng = np.random.default_rng(i)
    logits = model(view, actions).numpy()
    if not np.isfinite(logits).all():raise RuntimeError('非有限首手验证分数')
    before = view['round']['chips']
    while actions:
        j = int(rng.choice(np.flatnonzero(logits == logits.max())))
        try:game.step(actions[j].engine())
        except IllegalActionError:
            del actions[j];logits = np.delete(logits,j);continue
        return max(0, project(game.player_view(key))['round']['chips'] - before)
    raise RuntimeError('首手验证没有可执行出牌')


def probe(model, back, stake, stop, pool=None):
    if pool is not None:
        scores = pool.opening_probe(model, range(PROBES), stop)
        if scores is None:return None
    else:
        scores = []
        for i in range(PROBES):
            if stop():return None
            scores.append(probe_score(model, back, stake, i))
    return dict(n=len(scores), mean=sum(scores)/len(scores))


def gradient_sum(model, back, stake, indices, stop=None):
    """Accumulate in float64 like the RL minibatch reducer."""
    model.train()
    params = list(model.teacher_module().parameters())
    acc = None;n = 0
    for i in indices:
        if stop is not None and stop():return None
        _, _, view, actions = opening(back, stake, seed_for('OPENING_TEACHER', i))
        scores = play_scores(view, actions)
        if not scores:continue
        loss = teacher_loss(model.teacher_logits(view, actions), scores)
        grads = torch.autograd.grad(loss, params)
        if acc is None:acc = [-g.to(torch.float64) for g in grads]
        else:torch._foreach_add_(acc, grads, alpha=-1.)
        n += 1
    return n, acc


def needs_warmup(back, progress, total):
    return back != 'b_plasma' and (not progress or progress['status'] == 'running' or total > progress['total'])


def warmup(model, back, stake, progress, stop, commit, *, total=DEFAULT_SAMPLES, batch=8, pool=None, on_progress=None):
    """Update in memory; atomically commit once on completion or a graceful pause."""
    from player_attention import PRIOR_HEAD
    if getattr(model,'head_kind',None)==PRIOR_HEAD:raise ValueError('先验模型须使用按牌型验收的 opening_mastery 课程')
    if not needs_warmup(back, progress, total):return True
    if stop():return False
    state = dict(progress or dict(samples=0, attempts=0))
    # Lowering the budget never undoes updates; raising it extends this dataset.
    state.update(status='running', total=max(total,state['samples']))
    state.pop('after',None)
    limit = state['total']*ATTEMPTS_PER_SAMPLE
    saved_cursor = state['attempts']
    def paused():
        if state['attempts'] != saved_cursor:commit(state)
        return False
    if 'before' not in state:
        before = probe(model, back, stake, stop, pool)
        if before is None:return False
        state['before'] = before
    if on_progress is not None:on_progress(state)
    while state['samples'] < state['total'] and state['attempts'] < limit:
        target = min(batch,state['total']-state['samples'])
        if stop():return paused()
        cursor=state['attempts'];n=0;acc=None
        while n < target and cursor < limit:
            stop_at = min(cursor+target-n,limit)
            indices = range(cursor,stop_at)
            result = (pool.opening_train(model,indices,stop) if pool is not None else
                      gradient_sum(model,back,stake,indices,stop))
            # Roll back the whole uncommitted minibatch on pause, even after exclusions.
            if result is None or stop():return paused()
            used,updates = result
            n += used;cursor = stop_at
            if updates is not None:
                if acc is None:acc=updates
                else:torch._foreach_add_(acc,updates)
        if n:
            target_module=model.teacher_module()
            apply_update(target_module, [(g/n).to(p.dtype) for g,p in zip(acc,target_module.parameters())], RATE)
            state['samples'] += n
        state['attempts'] = cursor
        if on_progress is not None:on_progress(state)
    after = probe(model, back, stake, stop, pool)
    if after is None or stop():return paused()
    state.update(status='done' if state['samples'] == state['total'] else 'limited', after=after)
    commit(state)
    return True


def clean_progress(p):
    if not isinstance(p, dict) or p.get('status') not in ('running','done','limited'):
        raise ValueError('无效的首盲预训练进度')
    if any(type(p.get(k)) != int for k in ('samples','attempts','total')) or not (
            0 < p['total'] <= MAX_SAMPLES and 0 <= p['samples'] <= p['total'] and p['samples'] <= p['attempts'] <= MAX_SAMPLES*ATTEMPTS_PER_SAMPLE):
        raise ValueError('无效的首盲预训练样本数')
    status = p['status']
    if (status == 'done' and p['samples'] != p['total']) or (status == 'limited' and not (p['samples'] < p['total'] and p['attempts'] >= p['total']*ATTEMPTS_PER_SAMPLE)):
        raise ValueError('无效的首盲预训练状态')
    out = {k:p[k] for k in ('status','samples','attempts','total')}
    for k in ('before',) if status == 'running' else ('before','after'):
        m = p.get(k)
        if not isinstance(m,dict) or type(m.get('n')) != int or not 1 <= m['n'] <= PROBES or type(m.get('mean')) not in (int,float) or not 0 <= m['mean'] < math.inf:
            raise ValueError('无效的首手验证记录')
        out[k] = dict(n=m['n'],mean=m['mean'])
    return out
