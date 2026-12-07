"""Workbench adapter for offline executed-action behavior cloning."""
from pathlib import Path
from sys import float_info
from time import monotonic, perf_counter

from attention_spec import AttentionSpec
import lab_experiment as lab
from lab_files import read_json, save_json
from lab_speed import BatchRate

_BUILTIN = 'train-transfer-5000'
_SELECTION = 'balatro-bc-source-selection/1'
_SUFFIXES = ('.jsonl', '.jsonl.gz')


def _plain(path):
    # Compare the full path so that symlinks/junctions in parent components
    # cannot turn a whitelisted relative name into a path outside the registry.
    try:
        return not path.is_symlink() and path.resolve(strict=True) == path
    except (OSError, RuntimeError):
        return False


def _training_dir(path):
    if not _plain(path) or not path.is_dir():
        return False
    plan = path/'plan.json'
    if not plan.exists() and not plan.is_symlink():
        return True
    try:
        if not _plain(plan) or not plan.is_file() or plan.stat().st_size > 1024*1024:
            return False
        value = read_json(plan)
    except (OSError, ValueError):
        return False
    return (isinstance(value, dict) and not value.get('formal')
            and value.get('split') in (None, 'train', 'training'))


def sources():
    """Server IDs for local training directories; never enumerate episodes here."""
    runs = Path(lab.ROOT).resolve()/'runs'
    result = {}
    builtin = runs/'black-white-goal60'/_BUILTIN
    if _training_dir(builtin):
        result[_BUILTIN] = builtin
    extra = runs/'bc-data'
    if _plain(extra) and extra.is_dir():
        for path in sorted(extra.iterdir()):
            if (path.name.startswith('train-') and path.name != _BUILTIN
                    and _training_dir(path)):
                result[path.name] = path
    return result


GAME_SCHEDULE='games-v2'
# Shared by the local API and worker; legacy settings never acquire these fields on resume.
GAME_OPTIONS=dict(lanes=(1,1,8),verify_every=(100,0,500000),verify_games=(8,1,256),
                  verify_seed=(800000,0,2**31-1),verify_cap=(1200,1,10000),save_every=(500,0,500000))


def game_options(raw):
    options = {}
    for key,(default,low,high) in GAME_OPTIONS.items():
        v=raw.get(key,default)
        if type(v) is not int or not low<=v<=high:raise ValueError(f'{key} 须为 {low} 至 {high} 的整数')
        options[key]=v
    return dict(options,schedule=GAME_SCHEDULE)


def _settings(raw):
    keys = ('source', 'episodes', 'rounds', 'batch_size', 'rate', 'seed', 'threads')
    if not isinstance(raw, dict) or any(k not in raw for k in keys):
        raise ValueError('incomplete BC pretraining settings')
    s = {key: raw[key] for key in keys}
    if 'schedule' in raw:
        if raw['schedule']!=GAME_SCHEDULE:raise ValueError('unknown BC training schedule')
        s.update(game_options(raw))
    minimum=1 if 'schedule' in s else 2
    if (not isinstance(s['source'], str)
            or type(s['episodes']) is not int or not minimum <= s['episodes'] <= 5000
            or any(type(s[k]) is not int or s[k] < 1 for k in ('rounds', 'batch_size', 'threads'))
            or type(s['seed']) is not int or not 0 <= s['seed'] < 2**53
            or type(s['rate']) not in (int, float) or not 0 < s['rate'] <= float_info.max):
        raise ValueError('invalid BC pretraining settings')
    # Keep old selection.json contracts byte-for-byte on disk.
    if 'model_spec' in raw:
        s['model_spec'] = AttentionSpec.parse(raw['model_spec']).to_dict()
    return s


def _episode_path(source, name):
    if (not isinstance(name, str) or name != Path(name).name or ':' in name
            or '/' in name or '\\' in name or not name.endswith(_SUFFIXES)):
        raise ValueError('invalid BC trajectory filename')
    path = source/name
    if not _plain(path) or not path.is_file():
        raise ValueError(f'{path}: expected a local trajectory file, not a link')
    return path


def _committed(latest, rounds):
    if not latest.exists():
        return [], None
    from black_white_bc import clean_progress

    cp = read_json(latest)
    bc = clean_progress(cp.get('behavior_clone'))
    history = cp.get('bc_history')
    if not isinstance(history, list) or len(history) != bc['epochs'] or len(history) > rounds:
        raise ValueError('BC checkpoint history does not match its completed rounds')
    for i, row in enumerate(history, 1):
        if not isinstance(row, dict) or row.keys() != {'round', 'train', 'validation'} or row['round'] != i:
            raise ValueError('invalid BC round history')
        for phase in ('train', 'validation'):
            metrics = row[phase]
            if (not isinstance(metrics, dict) or metrics.keys() != {'loss', 'accuracy'}
                    or type(metrics['loss']) not in (int, float) or not 0 <= metrics['loss'] <= float_info.max
                    or type(metrics['accuracy']) not in (int, float) or not 0 <= metrics['accuracy'] <= 1):
                raise ValueError('invalid BC round metrics')
    return history, bc['last_metrics']['validation']


def run(directory: Path, settings: dict, *, resume: bool):
    """Run until the target or the first committed round with a pause marker.

    Round counts completed rounds; train/validation metrics cover the active
    phase. A caller clears ``pause`` before resuming. If no latest exists but
    selection.json was committed, resume restarts round 1 with the pinned
    files and initialization. A crash before selection commits needs a new
    job directory. Uncommitted minibatches are never resumed mid-round.
    """
    s = _settings(settings)
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    output, pin, progress, pause = (directory/name for name in
                                    ('model', 'selection.json', 'progress.json', 'pause'))
    latest = output/'latest.json'
    if resume:
        if not pin.is_file():
            raise ValueError('BC selection was not committed; start a new job')
        selected = read_json(pin)
        if not isinstance(selected, dict) or selected.get('schema') != _SELECTION or selected.get('settings') != s:
            raise ValueError('BC resume requires the original settings')
        if not latest.exists() and (output/'best-bc.json').exists():
            raise ValueError('BC latest checkpoint is missing despite an existing best checkpoint')
    elif any(p.exists() for p in (output, pin, progress)):
        raise FileExistsError('BC job already exists; resume it or use a new directory')

    source = sources().get(s['source'])
    if source is None:
        raise ValueError('unknown or unavailable BC training source')
    source_key = source.relative_to(Path(lab.ROOT).resolve()).as_posix()
    if resume and selected.get('source_path') != source_key:
        raise ValueError('BC resume requires the original registered source')

    game_scheduled=s.get('schedule')==GAME_SCHEDULE
    history, last = ([],None) if game_scheduled else _committed(latest, s['rounds'])
    rounds = s['rounds']
    rate = BatchRate()

    def report(status, phase, metrics=None, *, decisions=0):
        stats = metrics if metrics is not None else dict(decisions=decisions, loss=None, accuracy=None)
        result = dict(status=status, round=len(history), rounds=rounds, phase=phase,
                      decisions=stats['decisions'], loss=stats['loss'], accuracy=stats['accuracy'],
                      history=history, steps_s=rate.steps_s())
        save_json(progress, result)
        return result

    report('running', 'scan')
    # Import the model stack only inside a worker, after reporting startup.
    from bc_data import digest_file, scan, split_episodes
    from bc_features import FeatureCache
    from black_white_bc import fit
    from lab_cpu import prefer_performance

    prefer_performance(s['threads'])

    if not resume:
        # Choose by filename alone: wins, lengths, and index metadata cannot
        # affect the selection. Holdout is applied later at episode granularity.
        names = sorted(p.name for p in source.iterdir() if p.name.endswith(_SUFFIXES))[:s['episodes']]
        if len(names) != s['episodes']:
            raise ValueError(f'BC source has fewer than {s["episodes"]} trajectories')
        files = [[name, digest_file(_episode_path(source, name))] for name in names]
        selected = dict(schema=_SELECTION, settings=s, source_path=source_key, files=files)
        save_json(pin, selected)

    files = selected.get('files')
    if not isinstance(files, list) or len(files) != s['episodes']:
        raise ValueError('invalid pinned BC trajectory list')
    pinned = {}
    for entry in files:
        if (not isinstance(entry, list) or len(entry) != 2 or not isinstance(entry[1], str)
                or len(entry[1]) != 64 or any(c not in '0123456789abcdef' for c in entry[1])):
            raise ValueError('invalid pinned BC trajectory entry')
        path = _episode_path(source, entry[0])
        if path in pinned:
            raise ValueError('duplicate pinned BC trajectory')
        pinned[path] = entry[1]

    due = 0.
    scanned = 0

    def scan_progress(episode):
        nonlocal due, scanned
        scanned += episode.steps
        now = monotonic()
        if now >= due:
            due = now + .5
            report('running', 'scan', decisions=scanned)

    engine_settings = dict(batch_size=s['batch_size'], buffer_size=max(128, s['batch_size']),
                           rate=s['rate'], weight_decay=1e-4, clip_grad=1., seed=s['seed'], threads=s['threads'])

    started, previous = 0., 0
    def observe(_epoch, phase, metrics):
        nonlocal due, started, previous
        now = monotonic()
        if phase == 'train':
            if metrics is None:
                previous = 0
            else:
                rate.record(metrics['decisions'] - previous, perf_counter() - started)
                previous = metrics['decisions']
        if metrics is None or now >= due:
            # Always expose phase changes and the first minibatch, then throttle.
            due = 0. if metrics is None else now + .5
            report('running', phase, metrics)
        if phase == 'train':started = perf_counter()

    def committed(row, metrics):
        nonlocal last
        history.append(row)
        last = metrics
        if pause.exists() and len(history) < rounds:
            return True
        if len(history) < rounds:
            report('running', 'validation', metrics)
        return False

    spec = AttentionSpec.parse(s['model_spec']) if 'model_spec' in s else None
    with FeatureCache(directory, max(s.get('lanes', 1), lab.worker_processes())) as cache:
        episodes = scan(pinned, expected_digests=pinned, on_episode=scan_progress, feature_cache=cache)
        if game_scheduled:
            from bc_game_schedule import run as train_games
            return train_games(directory, s, episodes, resume=resume)
        train, validation = split_episodes(episodes, fraction=.1, seed=s['seed'])
        fit(train, validation, output, engine_settings, epochs=rounds, resume=latest.is_file(),
            spec=spec, on_progress=observe, after_epoch=committed)
    if len(history) == rounds:
        return report('done', 'done', last)
    return report('paused', 'validation', last)
