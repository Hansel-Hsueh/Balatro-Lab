"""Independent, resumable fixed-panel policy-gradient pretraining for the BC head."""
import base64
from contextlib import ExitStack
import hashlib
import math
from pathlib import Path
import random
from sys import float_info
from time import monotonic

import numpy as np
import torch

from attention_spec import AttentionSpec
from bc_policy import BC_SPEC
import lab_experiment as lab
from lab_cpu import prefer_performance, worker_limit
from lab_files import read_json, save_json
from lab_workers import EpisodePool
from lab_reward import Bill
from player_attention import BC_HEAD, dump, fresh_model, restore
from player_runner import episode


_FORMAT = 'balatro-fixed-pretrain/1'
_DEFAULTS = dict(train_size=32, valid_size=16, rounds=10, epsilon=.05, rate=.0003)
_ALPHABET = '123456789ABCDEFGHJKLMNPQRSTUVWXYZ'
_MOMENTS = ('exp_avg', 'exp_avg_sq')


def _settings(raw):
    settings = {k: raw[k] for k in ('back', 'stake', 'slot', 'seed')}
    settings.update({k: raw.get(k, default) for k, default in _DEFAULTS.items()})
    # Missing fields are part of the old on-disk contract; don't backfill them.
    settings.update({k: raw[k] for k in ('model_spec', 'config') if k in raw})
    lab.selection(settings['back'], settings['stake'], settings['slot'])  # no filesystem access
    if type(settings['seed']) is not int:
        raise ValueError('固定预训练种子须为整数')
    for key in ('train_size', 'valid_size', 'rounds'):
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError(f'{key} 须为正整数')
    for key in ('epsilon', 'rate'):
        if type(settings[key]) not in (int, float):
            raise ValueError(f'{key} 须为数字')
    if not 0 <= settings['epsilon'] <= 1 or not 0 < settings['rate'] <= float_info.max:
        raise ValueError('探索概率或学习率超出范围')
    return settings


def _seed(domain, seed, index=0):
    return int.from_bytes(hashlib.blake2s(f'{_FORMAT}/{domain}/{seed}/{index}'.encode(),
                                          digest_size=8).digest(), 'little')


def _panel(seed, prefix, count):
    # Sampling without replacement gives unique seeds within a panel, while
    # different prefixes make overlap between the panels impossible.
    radix = len(_ALPHABET)
    numbers = random.Random(_seed(prefix, seed)).sample(range(radix**7), count)
    return [prefix + ''.join(_ALPHABET[n // radix**i % radix] for i in range(7)) for n in numbers]


def _pack_adam(optimizer, params):
    if not optimizer.state:
        return None
    return {key: base64.b64encode(torch.cat([optimizer.state[p][key].flatten() for p in params])
                                  .numpy().astype('<f4', copy=False)).decode('ascii') for key in _MOMENTS}


def _restore_adam(optimizer, params, saved, games):
    if not games and saved is None:
        return
    if not games or not isinstance(saved, dict) or saved.keys() != set(_MOMENTS):
        raise ValueError('固定预训练快照缺少 Adam 状态')
    size = sum(p.numel() for p in params)
    for key in _MOMENTS:
        raw = base64.b64decode(saved[key], validate=True)
        if len(raw) != 4 * size:
            raise ValueError('Adam 状态长度错误')
        array = np.frombuffer(raw, dtype='<f4')
        if not np.isfinite(array).all() or (key == 'exp_avg_sq' and np.any(array < 0)):
            raise ValueError('无效的 Adam 状态')
        offset = 0
        for p in params:
            end = offset + p.numel()
            optimizer.state[p][key] = torch.from_numpy(array[offset:end].copy()).view_as(p)
            offset = end
    # Every training episode steps every parameter, including zero gradients.
    for p in params:
        optimizer.state[p]['step'] = torch.tensor(float(games))


def run(directory: Path, settings: dict, *, resume: bool):
    """Run until finished or directory/pause exists at an episode boundary.

    Only this server-created directory is written. Latest commits at startup,
    after each full round and on pause; a crash can replay an uncommitted round.
    Progress round counts *validated* rounds; games counts only training games.
    The caller clears the pause marker before relaunching with resume=True.
    """
    settings = _settings(settings)
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    latest, base, progress, pause = (directory / name for name in
                                     ('latest.json', 'best.json', 'progress.json', 'pause'))
    if not resume and any(p.exists() for p in (latest, base, progress)):
        raise FileExistsError('固定预训练目录已有存档，请续跑或使用新目录')

    ident = {k: settings[k] for k in ('back', 'stake', 'slot')}
    game_args = {k: ident[k] for k in ('back', 'stake')}
    # Only use pinned settings, never the current workbench defaults. Legacy
    # jobs retain the factory recipe and the runner's original implicit options.
    spec = AttentionSpec.parse(settings['model_spec']) if 'model_spec' in settings else BC_SPEC
    cfg = lab.config(settings.get('config', lab.DEFAULT))
    episode_options = {}
    if 'config' in settings:
        if cfg['opening_assist'] or cfg['rate'] != settings['rate']:
            raise ValueError('固定预训练配方须禁用开局辅助并使用本任务的学习率')
        episode_options = lab.rl_options(cfg)
    torch.set_num_threads(prefer_performance(lab.torch_threads()))
    seed = settings['seed']
    train_size, valid_size, rounds = (settings[k] for k in ('train_size', 'valid_size', 'rounds'))
    init_seed = _seed('init', seed) % 2**53
    if resume:
        state = read_json(latest)
        if state.get('format') != _FORMAT or state.get('settings') != settings:
            raise ValueError('固定预训练续跑须使用原设置与对应的 latest.json')
        model = restore(state['network'], spec)
        if model.head_kind != BC_HEAD:
            raise ValueError('固定预训练须使用行为克隆架构')
    else:
        model = fresh_model(spec, seed=init_seed, head_kind=BC_HEAD)
        state = dict(format=_FORMAT, settings=settings, games=0, history=[], best_network=None,
                     train_seeds=_panel(seed, 'T', train_size), valid_seeds=_panel(seed, 'V', valid_size),
                     train_rewards=[], valid_rewards=[])

    games, history = state['games'], state['history']
    train_seeds, valid_seeds = state['train_seeds'], state['valid_seeds']
    train_rewards, valid_rewards = state['train_rewards'], state['valid_rewards']
    best = max(history, key=lambda row: row['valid_reward'], default=None)
    if (len(history) > rounds or games != len(history) * train_size + len(train_rewards)
            or len(train_rewards) > train_size or len(valid_rewards) >= valid_size
            or (valid_rewards and len(train_rewards) != train_size)
            or (len(history) == rounds and train_rewards)
            or len(train_seeds) != train_size or len(valid_seeds) != valid_size
            or len(set(train_seeds + valid_seeds)) != train_size + valid_size
            or (best is None) != (state['best_network'] is None)):
        raise ValueError('固定预训练快照的面板或进度不一致')

    params = list(model.parameters())
    optimizer = torch.optim.Adam(params, lr=settings['rate'], maximize=True, foreach=True)
    if resume:
        _restore_adam(optimizer, params, state['adam'], games)

    def snapshot(network=None):
        state.update(games=games, network=dump(model) if network is None else network,
                     adam=_pack_adam(optimizer, params))
        save_json(latest, state)

    def export_best():
        cp = lab.blank_checkpoint(**ident, cfg=cfg, spec=spec)
        cp.update(network=state['best_network'], init_seed=init_seed,
                  fixed_pretrain=dict(settings=settings, **best))
        save_json(base, cp)

    due = 0.
    previous = None

    def report(status):
        nonlocal due, previous
        phase = ('done' if len(history) == rounds else
                 'train' if len(train_rewards) < train_size else 'validate')
        now = monotonic()
        if status == 'running' and phase == previous and now < due:
            return None
        due, previous = now + .5, phase
        result = dict(status=status, phase=phase, round=len(history), rounds=rounds, games=games,
                      total_games=rounds * train_size, validated=len(valid_rewards), valid_size=valid_size,
                      best=best, history=history.copy())
        save_json(progress, result)
        return result

    if not resume:
        snapshot()
    elif best is not None:
        # latest owns the selection and weights. Rebuild the importable base if
        # a previous process stopped after committing latest but before export.
        export_best()

    remaining_validations = (rounds-len(history))*valid_size-len(valid_rewards)
    # Do not start a pool for a tiny smoke panel; spawn is a one-off cost.
    workers = (worker_limit(min(lab.worker_processes(), valid_size))
               if valid_size >= 4 and remaining_validations >= 16 else 1)
    pool = None
    with ExitStack() as resources:
        while True:
            if len(history) == rounds:
                return report('done')
            if pause.exists():
                snapshot()
                return report('paused')
            report('running')
            if len(train_rewards) < train_size:
                bill = Bill(cfg)
                rng = np.random.default_rng(_seed('actions', seed, games))
                _, updates = episode(model, train_seeds[len(train_rewards)], rng, **game_args,
                                     bill=bill, training=True, epsilon=settings['epsilon'],
                                     limit_clone_swaps=True, **episode_options)
                # One Adam step per training game, on the same pinned recipe.
                for p, update in zip(params, updates, strict=True):
                    p.grad = update
                torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                games += 1
                train_rewards.append(math.fsum(bill.parts))
                continue

            i = len(valid_rewards)
            if workers > 1 and valid_size - i > 1:
                if pool is None:
                    pool = resources.enter_context(EpisodePool(
                        workers, model, cfg, **game_args,
                        valid_options=dict(limit_clone_swaps=True, **episode_options),
                    ))
                def record(result):
                    # Consume the completed prefix in panel order. A pause can
                    # save that prefix without committing an incomplete round.
                    valid_rewards.append(math.fsum(result[3]['parts']))
                    report('running')

                items = [(j, valid_seeds[j], False, _seed('validation-ties', seed, j))
                         for j in range(i, valid_size)]
                if pool.validate(model, items, should_stop=pause.exists, on_result=record) is None:
                    snapshot()
                    return report('paused')
            else:
                bill = Bill(cfg)
                rng = np.random.default_rng(_seed('validation-ties', seed, i))
                with torch.inference_mode():
                    episode(model, valid_seeds[i], rng, **game_args, bill=bill, training=False,
                            limit_clone_swaps=True, **episode_options)
                valid_rewards.append(math.fsum(bill.parts))
                if len(valid_rewards) != valid_size:
                    continue
            # Rank by the full reward actually paid, not discounted returns.
            row = dict(round=len(history) + 1, games=games,
                       train_reward=math.fsum(train_rewards) / train_size,
                       valid_reward=math.fsum(valid_rewards) / valid_size)
            history.append(row)
            train_rewards.clear()
            valid_rewards.clear()
            improved = best is None or row['valid_reward'] > best['valid_reward']
            network = dump(model)
            if improved:
                best = row
                state['best_network'] = network
            snapshot(network)
            if improved:
                export_best()
