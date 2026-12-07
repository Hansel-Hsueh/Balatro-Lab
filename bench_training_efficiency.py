"""Reproducible CPU A/B benchmarks. All checkpoints and caches are scratch files."""
import argparse
import json
import os
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter


def rl(args):
    import torch
    from attention_spec import AttentionSpec
    from lab_experiment import _prefer_performance_cores, DEFAULT
    from lab_workers import EpisodePool
    from player_attention import BC_HEAD, PRIOR_HEAD, SPLIT_HEAD, fresh_model
    from train import seed_for

    spec, kind = {'bc': (AttentionSpec(3, 4, 64), BC_HEAD),
                  'split': (AttentionSpec(2, 4, 64), SPLIT_HEAD),
                  'prior': (AttentionSpec(1, 4, 32), PRIOR_HEAD)}[args.head]
    _prefer_performance_cores(1)
    torch.set_num_threads(1)
    model = fresh_model(spec, head_kind=kind)
    cfg = DEFAULT | dict(sample_steps=args.sample_steps)
    items = [(i, seed_for('EFF-TRAIN', i), False) for i in range(args.games)]
    times, totals = [], []
    with EpisodePool(args.workers, model, cfg, 'b_black', 1) as pool:
        for i in range(2):
            pool.train_batch(model, [(j, seed_for('EFF-WARM', i*args.batch_size+j), False)
                                     for j in range(args.batch_size)])
        for _ in range(args.repeats):
            steps = 0
            start = perf_counter()
            for i in range(0, len(items), args.batch_size):
                output, _ = pool.train_batch(model, items[i:i+args.batch_size])
                steps += sum(r['steps'] for _, _, r, _, _ in output)
            times.append(perf_counter() - start)
            totals.append(steps)
    if len(set(totals)) != 1:
        raise RuntimeError('fixed RL workload changed between repeats')
    return dict(suite='rl', spec=spec.to_dict(), head=kind, games=args.games, steps=totals[0],
                workers=pool.workers, batch_size=args.batch_size, sample_steps=args.sample_steps,
                seconds=times, steps_s=totals[0]/median(times))


def bc(args):
    import black_white_bc as trainer
    from lab_files import read_json

    paths = sorted(p for p in args.dataset.iterdir() if p.name.endswith(('.jsonl.gz', '.jsonl')))[:args.episodes]
    if len(paths) != args.episodes:
        raise ValueError('not enough complete trajectories in the supplied dataset')
    times, reports = [], []
    for _ in range(args.repeats):
        with TemporaryDirectory(prefix='balatro-bc-bench-') as tmp:
            out = Path(tmp)/'model'
            settings = trainer.parser().parse_args(['--train', *map(str, paths), '--output', str(out),
                                                   '--epochs', str(args.rounds), '--batch-size', str(args.batch_size)])
            settings.workers = args.workers  # older trainers simply ignore it
            start = perf_counter()
            trainer.train(settings)
            times.append(perf_counter() - start)
            progress = read_json(out/'latest.json')['behavior_clone']
            reports.append(progress['last_metrics'])
    decisions = sum(x['decisions'] for x in reports[-1].values()) * args.rounds
    return dict(suite='bc', episodes=len(paths), rounds=args.rounds, batch_size=args.batch_size,
                decisions=decisions, last_metrics=reports[-1], seconds=times, decisions_s=decisions/median(times))


def fixed(args):
    from lab_fixed_pretrain import run

    os.environ['BALATRO_LAB_WORKERS'] = str(args.workers)
    os.environ['BALATRO_LAB_TORCH_THREADS'] = '1'
    settings = dict(back='b_black', stake=1, slot='bench', seed=67128, train_size=args.train_size,
                    valid_size=args.valid_size, rounds=args.rounds)
    times = []
    for _ in range(args.repeats):
        with TemporaryDirectory(prefix='balatro-fixed-bench-') as tmp:
            start = perf_counter()
            report = run(Path(tmp), settings, resume=False)
            times.append(perf_counter() - start)
    assert report['status'] == 'done'
    return dict(suite='fixed', settings=settings, seconds=times, history=report['history'],
                games_s=args.rounds*(args.train_size+args.valid_size)/median(times))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('suite', choices=('rl', 'bc', 'fixed'))
    p.add_argument('--repeats', type=int, default=2)
    p.add_argument('--workers', type=int, choices=range(1, 17), default=8)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--games', type=int, default=128)
    p.add_argument('--sample-steps', type=int, default=0)
    p.add_argument('--head', choices=('bc', 'split', 'prior'), default='bc')
    p.add_argument('--dataset', type=Path, help='trusted local BC trajectory directory')
    p.add_argument('--episodes', type=int, default=32)
    p.add_argument('--rounds', type=int, default=2)
    p.add_argument('--train-size', type=int, default=8)
    p.add_argument('--valid-size', type=int, default=32)
    args = p.parse_args()
    if min(args.repeats, args.batch_size, args.rounds, args.episodes, args.games, args.train_size, args.valid_size) < 1:
        p.error('workload sizes must be positive')
    if args.suite == 'bc' and args.dataset is None:
        p.error('BC requires --dataset')
    print(json.dumps(dict(rl=rl, bc=bc, fixed=fixed)[args.suite](args)), flush=True)


if __name__ == '__main__':
    main()
