"""Evaluate a frozen BC checkpoint on complete games with unused seeds.

Example: python black_white_bc_eval.py --checkpoint runs/my-bc/latest.json
             --output runs/my-bc-eval --panel bc-c-eval-01 --games 128

The panel is independent of training/validation tapes. Errors invalidate the
reported win rate; they are never silently removed from its denominator.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
from multiprocessing import get_context
from pathlib import Path
import time

import numpy as np
import torch

from bc_data import digest_file, fingerprint, check_evaluation_seeds as checked_seeds
from lab_cpu import prefer_performance, worker_limit
from lab_files import read_json, save_json
from outcome import final_proof
from player_attention import BC_HEAD, restore
from player_runner import episode

_STATE = {}


def panel_seeds(panel, count, start=0):
    if not panel or count < 1 or start < 0:
        raise ValueError('a nonempty panel, positive game count and nonnegative start are required')
    return [hashlib.sha256(f'black-white-bc-eval/1/{panel}/{i}'.encode()).hexdigest()[:8].upper()
            for i in range(start, start + count)]


def _init_evaluation(network, back, stake, threads, pool_worker=False):
    torch.set_num_threads(prefer_performance(threads, pool_worker=pool_worker))
    model = restore(network)
    if model.head_kind != BC_HEAD:
        raise ValueError('evaluation requires a behavior-clone checkpoint')
    model.eval()
    _STATE.update(model=model, back=back, stake=stake)


def _evaluate_one(seed):
    from lab_experiment import Bill, DEFAULT
    evidence = {}

    def observe(view, method, args, next_view, reward):
        evidence['proof'] = final_proof(view, method, next_view)

    # The environment seed never enters the model input. This separate stream
    # makes ties in the existing category-first greedy decoder reproducible.
    draw_seed = int(hashlib.sha256(('bc-eval-ties/' + seed).encode()).hexdigest()[:16], 16)
    try:
        with torch.inference_mode():
            result, _ = episode(_STATE['model'], seed, np.random.default_rng(draw_seed),
                                back=_STATE['back'], stake=_STATE['stake'],
                                bill=Bill(DEFAULT), training=False, observe=observe)
        proof = evidence.get('proof')
        if proof is None or bool(proof['clear']) != bool(result['win']):
            raise RuntimeError('episode result disagrees with the final-transition proof')
        return dict(seed=seed, **result, proof=proof)
    except Exception as exc:
        return dict(seed=seed, error=f'{type(exc).__name__}: {exc}', **evidence)


def wilson(wins, count):
    z = 1.96
    rate = wins/count
    denominator = 1 + z*z/count
    center = rate + z*z/(2*count)
    radius = z*math.sqrt(rate*(1-rate)/count + z*z/(4*count*count))
    return [(center-radius)/denominator, (center+radius)/denominator]


def evaluate(args):
    import lab_experiment as lab
    from importlib.metadata import version

    if not 1 <= args.workers <= 16 or not 1 <= args.threads <= 16:
        raise ValueError('workers and threads must be between 1 and 16')
    checkpoint = lab.clean_checkpoint(read_json(args.checkpoint))
    model = restore(checkpoint['network'])
    if model.head_kind != BC_HEAD:
        raise ValueError('evaluation requires a behavior-clone checkpoint')
    progress = checkpoint.get('behavior_clone')
    if args.seed_file:
        source = read_json(args.seed_file)
        seeds = source.get('seeds') if isinstance(source, dict) else source
    else:
        seeds = panel_seeds(args.panel, args.games, args.start)
    seeds = checked_seeds(seeds, progress)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    workers = worker_limit(min(args.workers, len(seeds)))
    threads = 1 if workers > 1 else prefer_performance(args.threads)
    plan = dict(schema='balatro-bc-eval/1', checkpoint_sha256=digest_file(args.checkpoint),
                network_sha256=fingerprint(checkpoint['network']),
                architecture=checkpoint['network']['architecture'], model_spec=model.spec.to_dict(),
                parameters=sum(p.numel() for p in model.parameters()),
                back=checkpoint['back'], stake=checkpoint['stake'], seeds=seeds,
                panel=None if args.seed_file else args.panel,
                workers=workers, threads=threads, engine=version('jackdaw'),
                action_contract=model.action_contract, decoder='category-first-greedy',
                bc_manifest_sha256=progress['manifest_sha256'] if progress else None)
    save_json(output/'plan.json', plan)
    init = (checkpoint['network'], checkpoint['back'], checkpoint['stake'], threads, workers > 1)
    rows = []
    started = time.perf_counter()

    def record(results):
        with (output/'results.jsonl').open('x', encoding='utf8') as stream:
            for row in results:
                rows.append(row)
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n')
                stream.flush()
                print(json.dumps(dict(event='bc_eval_game', **row), ensure_ascii=False), flush=True)

    if workers == 1:
        _init_evaluation(*init)
        record(map(_evaluate_one, seeds))
    else:
        with ProcessPoolExecutor(workers, mp_context=get_context('spawn'),
                                 initializer=_init_evaluation, initargs=init) as pool:
            record(pool.map(_evaluate_one, seeds))
    errors = sum('error' in row for row in rows)
    wins = sum(row.get('win', 0) for row in rows)
    valid = not errors and len(rows) == len(seeds)
    report = dict(schema=plan['schema'], n=len(seeds), completed=len(rows)-errors,
                  errors=errors, wins=wins, valid=valid,
                  rate=wins/len(seeds) if valid else None,
                  wilson95=wilson(wins, len(seeds)) if valid else None,
                  seconds=time.perf_counter()-started, results=rows)
    save_json(output/'report.json', report)
    print(json.dumps({k: v for k, v in report.items() if k != 'results'}), flush=True)
    return report


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True, help='new evaluation directory')
    source = p.add_mutually_exclusive_group()
    source.add_argument('--seed-file', type=Path, help='JSON list or plan with a seeds list')
    source.add_argument('--panel', default='bc-c-eval-01')
    p.add_argument('--games', type=int, default=128, help='number of generated panel seeds')
    p.add_argument('--start', type=int, default=0)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--threads', type=int, default=1)
    return p


if __name__ == '__main__':
    result = evaluate(parser().parse_args())
    raise SystemExit(0 if result['valid'] else 1)
