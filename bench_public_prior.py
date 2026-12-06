"""Fixed-seed PublicPrior CPU benchmark; no experiment files or weight updates."""
import argparse
import json
from statistics import median
from time import perf_counter

import numpy as np
import torch

from attention_spec import AttentionSpec
from lab_experiment import _prefer_performance_cores
from lab_reward import first_ante_rewards
from lab_workers import EpisodePool
from opening_pretrain import opening
from player_attention import PRIOR_HEAD, SPLIT_HEAD, fresh_model
from player_choice import choose
from train import seed_for


def time_step(model, view, actions, repeats):
    rng = np.random.default_rng(67128)
    params = tuple(model.parameters())
    model.train()
    times = []
    for i in range(repeats + 5):
        t = perf_counter()
        ctx = model.board_context(view)
        if model.head_kind == PRIOR_HEAD:
            batches = []
            raw, gate, groups = model.decision_scores(ctx, actions, True, batches=batches)
            _, logp = choose(raw, gate, groups, True, rng, family_logits=[b.logits for b in batches])
        else:
            raw, gate, groups = model.decision_scores(ctx, actions, True)
            _, logp = choose(raw, gate, groups, True, rng)
        torch.autograd.grad(logp, params, allow_unused=True)
        if i >= 5:
            times.append((perf_counter() - t) * 1000)
    return round(median(times), 3)


def time_pool(model, workers, batches):
    # Exclude startup; use the same immutable weights and index/seed pairs in
    # both versions so different survival times don't hide per-step cost.
    with EpisodePool(workers, model, first_ante_rewards(), 'b_red', 1) as pool:
        for start in range(0, 3 * workers, workers):
            pool.train_batch(model, [(i, seed_for('PRIOR-WARM', i), False) for i in range(start, start + workers)])
        steps = 0
        t = perf_counter()
        for j in range(batches):
            items = [(i, seed_for('PRIOR-BENCH', i), False) for i in range(j * workers, (j + 1) * workers)]
            results, _ = pool.train_batch(model, items)
            steps += sum(stats['steps'] for _, _, stats, _, _ in results)
        elapsed = perf_counter() - t
    return dict(games=workers * batches, steps=steps, seconds=round(elapsed, 3),
                games_min=round(60 * workers * batches / elapsed), steps_s=round(steps / elapsed))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--spec', choices=('small', 'wide', 'both'), default='both')
    p.add_argument('--head', choices=('prior', 'split', 'both'), default='both')
    p.add_argument('--steps', type=int, default=40)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--batches', type=int, default=3)
    p.add_argument('--mastery', action='store_true', help='time the course starting from fresh weights')
    args = p.parse_args()
    if min(args.steps, args.workers) < 1 or args.batches < 0:
        p.error('steps and workers must be positive and batches cannot be negative')
    _prefer_performance_cores(1)
    torch.set_num_threads(1)
    _, _, view, _ = opening('b_red', 1, seed_for('PRIOR-STEP', 0))
    from player_actions import moves
    actions = moves(view, allow_swap=False)
    for name, spec in [('small', AttentionSpec(1, 4, 32)), ('wide', AttentionSpec(2, 4, 64))]:
        if args.spec not in (name, 'both'):
            continue
        for head, kind in [('split', SPLIT_HEAD), ('prior', PRIOR_HEAD)]:
            if args.head not in (head, 'both'):
                continue
            model = fresh_model(spec, head_kind=kind)
            out = dict(spec=spec.to_dict(), head=head, actions=len(actions),
                       step_ms=time_step(model, view, actions, args.steps))
            if args.batches:
                out.update(time_pool(model, args.workers, args.batches))
            if args.mastery and kind == PRIOR_HEAD:
                import opening_mastery as course
                state = {}
                t = perf_counter()
                passed = course.warmup(model, None, lambda: False, state.update, batch=8)
                out.update(mastery_seconds=round(perf_counter() - t, 3), mastery_samples=state['samples'], mastery_passed=passed)
            print(json.dumps(out), flush=True)


if __name__ == '__main__':
    main()
