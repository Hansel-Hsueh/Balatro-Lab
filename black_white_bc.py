"""Train architecture C from executed actions in complete public trajectories.

Example: python black_white_bc.py --train TRAIN_DIR --validation VALID_DIR
             --output runs/my-bc --epochs 10

The objective is one hard-label CE per decision, with no teacher probabilities.
Epochs are a total target; --resume requires the exact data manifest/settings and
restores AdamW from a non-pickle NPZ. best-bc.json means lowest validation CE,
not highest game win rate. No game or certified evaluation panel is run here.
"""
import argparse
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
import tempfile

import numpy as np
import torch
from bc_data import batches, digest_file, fingerprint, manifest, scan, split_episodes
from bc_features import FeatureCache, load_batch
from lab_cpu import prefer_performance, worker_limit
from lab_files import publish_temp, read_json, save_json
from player_attention import BC_HEAD, dump, fresh_model, restore
from player_choice import joint_family_logits, merge_families

SCHEMA = 'balatro-behavior-clone/1'
_HASH = re.compile(r'[0-9a-f]{64}')
_OPTIMIZER = re.compile(r'optimizer-[0-9]+-[0-9a-f]{12}\.npz')


def clean_progress(value):
    """Validate portable provenance when a workbench checkpoint is imported."""
    if not isinstance(value, dict):
        raise ValueError('invalid behavior-cloning progress')
    if value.get('schema') == 'balatro-behavior-clone/games-2':
        from bc_game_schedule import provenance
        return provenance(value)
    value = json.loads(json.dumps(value, allow_nan=False))
    if (value.get('schema') != SCHEMA or value.get('objective') != 'executed-action-ce'
            or value.get('action_contract') != 'public-view-choice/1'):
        raise ValueError('unsupported behavior-cloning contract')
    for key in ('epochs', 'updates'):
        if type(value.get(key)) is not int or value[key] < 1:
            raise ValueError('invalid BC epoch/update count')
    all_seeds = []
    for key in ('train_seeds', 'validation_seeds'):
        seeds = value.get(key)
        if (not isinstance(seeds, list) or not seeds
                or any(not isinstance(s, str) or not s or len(s) > 64 for s in seeds)):
            raise ValueError('invalid BC seed manifest')
        if seeds != sorted(seeds):
            raise ValueError('BC seed lists must be sorted')
        all_seeds.extend(s.upper() for s in seeds)
        if value.get(key[:-1]+'_sha256') != fingerprint(seeds):
            raise ValueError('BC seed hash mismatch')
    if len(set(all_seeds)) != len(all_seeds):
        raise ValueError('BC train/validation seeds overlap')
    for key in ('manifest_sha256', 'optimizer_sha256', 'network_sha256'):
        if not isinstance(value.get(key), str) or not _HASH.fullmatch(value[key]):
            raise ValueError('invalid BC content digest')
    if not isinstance(value.get('optimizer_file'), str) or not _OPTIMIZER.fullmatch(value['optimizer_file']):
        raise ValueError('invalid BC optimizer filename')
    settings = value.get('settings')
    expected = {'batch_size', 'buffer_size', 'rate', 'weight_decay', 'clip_grad', 'seed', 'threads'}
    if not isinstance(settings, dict) or settings.keys() != expected:
        raise ValueError('invalid BC training settings')
    for key in ('batch_size', 'buffer_size', 'threads'):
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError('invalid BC batch/thread settings')
    if settings['buffer_size'] < settings['batch_size']:
        raise ValueError('BC shuffle buffer is smaller than a batch')
    if type(settings['seed']) is not int or not 0 <= settings['seed'] < 2**53:
        raise ValueError('invalid BC initialization seed')
    for key in ('rate', 'weight_decay', 'clip_grad'):
        x = settings[key]
        if type(x) not in (int, float) or not math.isfinite(x) or x < 0 or (key != 'weight_decay' and x == 0):
            raise ValueError('invalid BC optimizer setting')
    best = value.get('best_validation_loss')
    if type(best) not in (int, float) or not math.isfinite(best) or best < 0:
        raise ValueError('invalid BC validation loss')
    metrics = value.get('last_metrics')
    if not isinstance(metrics, dict) or set(metrics) != {'train', 'validation'}:
        raise ValueError('missing BC diagnostic metrics')
    for result in metrics.values():
        if (not isinstance(result, dict) or type(result.get('decisions')) is not int or result['decisions'] < 1
                or type(result.get('loss')) not in (int, float) or not math.isfinite(result['loss']) or result['loss'] < 0
                or type(result.get('accuracy')) not in (int, float) or not 0 <= result['accuracy'] <= 1):
            raise ValueError('invalid BC diagnostic metrics')
    return value


def _hard_ce(model, batch, *, want_logits=False):
    samples = load_batch(batch)
    scores = model.encoded_scores(samples)
    losses, logits = [], []
    hits = 0
    for sample, (vals, gate, groups) in zip(samples, scores):
        if not 0 <= sample.target < sum(len(v) for v in vals):
            raise IndexError('BC executed-action index is out of range')
        if gate is None:
            raw = merge_families(vals, groups)
            losses.append(-raw.log_softmax(0)[sample.target])
            if not want_logits:
                hits += int(raw.detach().argmax()) == sample.target
        else:
            at, within = next((i, rows.index(sample.target)) for i, (_, rows) in enumerate(groups)
                              if sample.target in rows)
            present = gate[[f for f, _ in groups]]
            losses.append(-present.log_softmax(0)[at] - vals[at].log_softmax(0)[within])
            if not want_logits:
                # Decode category first, without reconstructing a flat tensor.
                f = int(present.detach().argmax())
                hits += groups[f][1][int(vals[f].detach().argmax())] == sample.target
        if want_logits:
            logits.append(joint_family_logits(vals, gate, groups))
    return torch.stack(losses).mean(), logits if want_logits else hits


def hard_action_loss(model, batch):
    """Hard-label CE and diagnostic joint logits in original candidate order."""
    return _hard_ce(model, batch, want_logits=True)


@torch.inference_mode()
def evaluate_batch(model, batch):
    loss, hits = _hard_ce(model, batch)
    return float(loss), hits


def train_batch(model, optimizer, batch, *, clip_grad=1.):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss, hits = _hard_ce(model, batch)
    if not torch.isfinite(loss):
        raise RuntimeError('non-finite BC loss; no optimizer update applied')
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad, error_if_nonfinite=True)
    optimizer.step()
    return float(loss.detach()), hits


def run_epoch(model, episodes, settings, *, epoch=0, optimizer=None, on_batch=None, lanes=None):
    train = optimizer is not None
    model.train(train)
    total = correct = updates = 0
    loss_sum = 0.
    stream = batches(episodes, settings['batch_size'],
                     seed=settings['seed']+epoch if train else None,
                     buffer_size=settings['buffer_size'])
    step = lanes.train_batch if lanes is not None else train_batch
    evaluate = lanes.evaluate_batch if lanes is not None else evaluate_batch
    for batch in stream:
        if train:
            loss, hits = step(model, optimizer, batch, clip_grad=settings['clip_grad'])
            updates += 1
        else:
            loss, hits = evaluate(model, batch)
        total += len(batch)
        correct += hits
        loss_sum += loss * len(batch)
        if on_batch is not None:
            on_batch(dict(loss=loss_sum/total, accuracy=correct/total, decisions=total))
    if not total:
        raise ValueError('dataset contains no decisions with more than one candidate')
    return dict(loss=loss_sum/total, accuracy=correct/total, decisions=total), updates


def save_optimizer(optimizer, directory, epoch):
    state = optimizer.state_dict()
    arrays = {}
    tensor_keys = {}
    for param, values in state['state'].items():
        tensor_keys[str(param)] = list(values)
        for key, tensor in values.items():
            if not isinstance(tensor, torch.Tensor):
                raise ValueError('unexpected non-tensor AdamW state')
            arrays[f'{param}/{key}'] = tensor.detach().cpu().numpy()
    meta = dict(param_groups=state['param_groups'], state=tensor_keys)
    arrays['metadata'] = np.frombuffer(json.dumps(meta, allow_nan=False).encode(), dtype=np.uint8)
    buf = BytesIO()
    np.savez_compressed(buf, **arrays)
    raw = buf.getvalue()
    import hashlib
    digest = hashlib.sha256(raw).hexdigest()
    name = f'optimizer-{epoch:04d}-{digest[:12]}.npz'
    path = Path(directory)/name
    # Content-addressed snapshots are immutable; latest.json commits the pair.
    if not path.exists():
        fd, temporary = tempfile.mkstemp(dir=path.parent, prefix='optimizer-', suffix='.tmp')
        try:
            with os.fdopen(fd, 'wb') as f:
                f.write(raw)
                f.flush()
                os.fsync(f.fileno())
            publish_temp(temporary, path)
        finally:
            if Path(temporary).exists():
                Path(temporary).unlink()
    elif digest_file(path) != digest:
        raise ValueError('optimizer snapshot filename collision')
    return name, digest


def load_optimizer(optimizer, path, expected_digest):
    if digest_file(path) != expected_digest:
        raise ValueError('optimizer snapshot digest mismatch')
    current = optimizer.state_dict()
    parameters = [p for group in optimizer.param_groups for p in group['params']]
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(archive['metadata'].tobytes())
        groups = meta['param_groups']
        for group in groups:
            group['betas'] = tuple(group['betas'])
        if (len(groups) != len(current['param_groups'])
                or [g['params'] for g in groups] != [g['params'] for g in current['param_groups']]):
            raise ValueError('optimizer parameter layout mismatch')
        state = {}
        for param, keys in meta['state'].items():
            index = int(param)
            if not 0 <= index < len(parameters) or set(keys) != {'step', 'exp_avg', 'exp_avg_sq'}:
                raise ValueError('unexpected AdamW snapshot entry')
            values = {}
            for key in keys:
                a = archive[f'{param}/{key}']
                expected = () if key == 'step' else tuple(parameters[index].shape)
                if tuple(a.shape) != expected or a.dtype not in (np.dtype('float32'), np.dtype('float64')) or not np.isfinite(a).all():
                    raise ValueError('invalid optimizer tensor')
                values[key] = torch.from_numpy(a.copy())
            state[index] = values
    optimizer.load_state_dict(dict(state=state, param_groups=groups))


def train(args):
    output = args.output.resolve()
    if output.exists() and not args.resume:
        raise ValueError('output already exists; use a new directory or --resume')
    if args.resume and not (output/'latest.json').is_file():
        raise ValueError('--resume requires output/latest.json')
    settings = dict(batch_size=args.batch_size, buffer_size=args.buffer_size, rate=args.rate,
                    weight_decay=args.weight_decay, clip_grad=args.clip_grad, seed=args.seed, threads=args.threads)
    if (args.epochs < 1 or args.batch_size < 1 or args.buffer_size < args.batch_size
            or args.threads < 1 or not 0 <= args.seed < 2**53
            or not all(math.isfinite(x) for x in (args.rate, args.weight_decay, args.clip_grad))
            or args.rate <= 0 or args.weight_decay < 0 or args.clip_grad <= 0):
        raise ValueError('invalid BC training settings')
    from lab_experiment import worker_processes
    workers = getattr(args, 'workers', None)
    output.parent.mkdir(parents=True, exist_ok=True)
    prefer_performance(settings['threads'])
    with FeatureCache(output.parent, workers or worker_processes()) as cache:
        training = scan(args.train, feature_cache=cache)
        validation = scan(args.validation, feature_cache=cache) if args.validation else None
        training, validation = split_episodes(training, validation, fraction=args.validation_fraction, seed=args.seed)
        return fit(training, validation, output, settings, epochs=args.epochs, resume=args.resume, workers=workers)


def fit(training, validation, output, settings, *, epochs, resume, spec=None,
        on_progress=None, after_epoch=None, workers=None):
    """Train an already validated split. A truthy after_epoch stops after commit.

    on_progress(epoch, phase, metrics) reports at phase start (metrics=None)
    and after each minibatch. latest.json owns the committed epoch and history.
    spec changes only the BC model shape; when omitted, use the CLI/legacy shape.
    """
    from bc_lanes import BCLanes
    from bc_policy import BC_SPEC
    import lab_experiment as lab

    spec = BC_SPEC if spec is None else spec
    if workers is None:
        workers = min(lab.worker_processes(), max(1, settings['batch_size']//4),
                      max(1, sum(e.steps for e in training)//256))
    workers = worker_limit(workers)
    threads = prefer_performance(settings['threads'] if workers == 1 else 1)
    torch.set_num_threads(threads)
    data = manifest(training, validation)
    identity = fingerprint(data)
    manifest_path = output/'manifest.json'
    best_path = output/'best-bc.json'
    prior = None
    if resume:
        checkpoint = read_json(output/'latest.json')
        prior = clean_progress(checkpoint.get('behavior_clone'))
        if (prior['manifest_sha256'] != identity or fingerprint(read_json(manifest_path)) != identity
                or prior['settings'] != settings):
            raise ValueError('resume requires exactly the same data split and training settings')
        if (checkpoint.get('games') != 0 or fingerprint(checkpoint.get('network')) != prior['network_sha256']
                or (checkpoint.get('back'), checkpoint.get('stake')) != (training[0].back, training[0].stake)):
            raise ValueError('checkpoint changed outside BC; its optimizer can no longer be resumed')
        if 'model_spec' in checkpoint and checkpoint['model_spec'] != spec.to_dict():
            raise ValueError('resume requires the original BC model shape')
        model = restore(checkpoint['network'], spec)
        if model.head_kind != BC_HEAD:
            raise ValueError('resume checkpoint is not architecture C')
    else:
        model = fresh_model(spec, seed=settings['seed'], head_kind=BC_HEAD)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings['rate'], weight_decay=settings['weight_decay'])
    if prior:
        load_optimizer(optimizer, output/prior['optimizer_file'], prior['optimizer_sha256'])
    else:
        output.mkdir(parents=True, exist_ok=True)
        if manifest_path.exists():
            if fingerprint(read_json(manifest_path)) != identity:
                raise ValueError('uncommitted BC run has a different data manifest')
        else:
            save_json(manifest_path, data)
    completed = prior['epochs'] if prior else 0
    updates = prior['updates'] if prior else 0
    best = prior['best_validation_loss'] if prior else float('inf')
    history = checkpoint.get('bc_history', []) if prior else []
    best_epoch = prior.get('best_epoch') if prior else None
    if prior and (best_epoch == completed or
                  (best_epoch is None and not best_path.is_file()
                   and prior['last_metrics']['validation']['loss'] == best)):
        # Repair the export if the process stopped between latest and best.
        saved_best = read_json(best_path) if best_path.is_file() else {}
        if saved_best.get('behavior_clone') != prior:
            save_json(best_path, checkpoint)
    train_seeds = [e.seed for e in training]
    validation_seeds = [e.seed for e in validation]
    print(json.dumps(dict(event='bc_start', parameters=sum(p.numel() for p in model.parameters()),
                          train_episodes=len(training), validation_episodes=len(validation),
                          completed_epochs=completed, target_epochs=epochs, workers=workers)), flush=True)

    def observer(epoch, phase):
        if on_progress is None:
            return None
        on_progress(epoch, phase, None)
        return lambda metrics: on_progress(epoch, phase, metrics)

    with BCLanes(workers, threads) as lanes:
        for epoch in range(completed+1, epochs+1):
            train_metrics, count = run_epoch(model, training, settings, epoch=epoch, optimizer=optimizer,
                                             on_batch=observer(epoch, 'train'), lanes=lanes)
            validation_metrics, _ = run_epoch(model, validation, settings, on_batch=observer(epoch, 'validation'),
                                               lanes=lanes)
            updates += count
            improved = validation_metrics['loss'] < best
            if improved:
                best, best_epoch = validation_metrics['loss'], epoch
            optimizer_file, optimizer_hash = save_optimizer(optimizer, output, epoch)
            network = dump(model)
            progress = clean_progress(dict(schema=SCHEMA, objective='executed-action-ce', action_contract='public-view-choice/1',
                             epochs=epoch, updates=updates, train_seeds=train_seeds, validation_seeds=validation_seeds,
                             train_seed_sha256=fingerprint(train_seeds), validation_seed_sha256=fingerprint(validation_seeds),
                             manifest_sha256=identity, settings=settings, optimizer_file=optimizer_file,
                             optimizer_sha256=optimizer_hash, network_sha256=fingerprint(network),
                             last_metrics=dict(train=train_metrics, validation=validation_metrics),
                             best_validation_loss=best, best_epoch=best_epoch))
            row = dict(round=epoch, **{phase: dict(loss=m['loss'], accuracy=m['accuracy'])
                                      for phase, m in progress['last_metrics'].items()})
            history.append(row)
            cp = lab.blank_checkpoint(training[0].back, training[0].stake, 'bc-c',
                                      dict(lab.DEFAULT, opening_assist=False), spec)
            cp.update(network=network, init_seed=settings['seed'], behavior_clone=progress, bc_history=history)
            save_json(output/'latest.json', cp)
            if improved:
                save_json(best_path, cp)
            print(json.dumps(dict(event='bc_epoch', epoch=epoch, updates=updates,
                                  train=train_metrics, validation=validation_metrics)), flush=True)
            if after_epoch is not None and after_epoch(row, validation_metrics):
                break
    return output/'latest.json'


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train', nargs='+', required=True, type=Path)
    p.add_argument('--validation', nargs='+', type=Path)
    p.add_argument('--validation-fraction', type=float, default=.1)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--epochs', type=int, default=10, help='total completed epochs, also when resuming')
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--buffer-size', type=int, default=128)
    p.add_argument('--rate', type=float, default=3e-4)
    p.add_argument('--weight-decay', type=float, default=1e-4)
    p.add_argument('--clip-grad', type=float, default=1.)
    p.add_argument('--seed', type=int, default=67128)
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--workers', type=int, choices=range(1, 17), help='CPU lanes (auto by default; not part of the resume contract)')
    p.add_argument('--resume', action='store_true')
    return p


if __name__ == '__main__':
    train(parser().parse_args())
