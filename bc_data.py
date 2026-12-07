"""Complete public episodes and hard executed-action labels for offline BC.

No teacher scores, probabilities, hidden state, or terminal labels enter a model
sample. A recorded candidate index is only historical bookkeeping: the label is
resolved again from the executed engine action in the current public candidates.
"""
from dataclasses import dataclass
import gzip
import hashlib
from io import BytesIO, TextIOWrapper
import json
from pathlib import Path
import random
from sys import float_info

from player_actions import behavior_choices
from player_observation import SCHEMA


def canonical_action(value):
    if isinstance(value, (list, tuple)):
        return tuple(canonical_action(x) for x in value)
    if value is None or type(value) in (str, int):
        return value
    raise ValueError('action must contain only engine operation names and slot indices')


def digest_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def check_evaluation_seeds(seeds, progress):
    """Use the same episode-isolation check in CLI and workbench evaluation."""
    if (not isinstance(seeds, list) or not seeds
            or any(not isinstance(s, str) or not s or len(s) > 64 for s in seeds)):
        raise ValueError('evaluation seeds must be a nonempty list of strings')
    seeds = [s.upper() for s in seeds]
    if len(set(seeds)) != len(seeds):
        raise ValueError('evaluation contains duplicate seeds')
    used = {s.upper() for key in ('train_seeds', 'validation_seeds')
            for s in (progress or {}).get(key, [])}
    if used.intersection(seeds):
        raise ValueError('evaluation seeds overlap the BC training or validation data')
    return seeds


@dataclass(frozen=True)
class Decision:
    view: dict
    actions: tuple
    target: int


@dataclass(frozen=True)
class Episode:
    path: Path
    seed: str
    steps: int
    sha256: str
    back: str
    stake: int
    cache: object = None  # private session-local feature index; never part of the manifest

    def identity(self):
        # Relocating identical tapes does not change the train/validation split.
        return dict(seed=self.seed, steps=self.steps, sha256=self.sha256,
                    back=self.back, stake=self.stake)


def decision(row):
    view = row.get('view')
    if not isinstance(view, dict) or view.get('schema') != SCHEMA:
        raise ValueError('BC requires a projected public player view')
    actions = tuple(behavior_choices(view))
    if not actions:
        raise ValueError('a recorded decision has no public candidate actions')
    target = canonical_action(row.get('action'))
    op = target[0] if isinstance(target, tuple) and target else None
    if op in ('PlayHand', 'Discard') and len(target) == 2 and isinstance(target[1], tuple):
        # The hand action is already a tuple of public slots. Avoid building
        # and recursively canonicalizing hundreds of identical engine wrappers.
        slots = tuple(('hand', index) for index in target[1])
        indices = [i for i, a in enumerate(actions) if a.op == op and a.targets == slots]
    else:
        indices = [i for i, a in enumerate(actions)
                   if a.op == op and canonical_action(a.engine()) == target]
    if len(indices) != 1:
        raise ValueError('executed action must match exactly one public candidate')
    return Decision(view, actions, indices[0])


def _nonnegative_score(value):
    return type(value) in (int, float) and 0 <= value <= float_info.max


def _terminal_proof(end, last):
    proof = end.get('proof')
    required = {'clear', 'before_ante', 'after_ante', 'state', 'boss_status',
                'target', 'score', 'raw_won', 'mr_bones'}
    if (type(end.get('win')) is not bool or not isinstance(proof, dict)
            or not required <= proof.keys() or type(proof.get('clear')) is not bool
            or proof['clear'] != end['win']):
        raise ValueError('terminal win and final-transition proof disagree')
    view = last['view']
    uncredited = end.get('uncredited', False)
    if (type(uncredited) is not bool or (end['win'] and uncredited)
            or type(proof['before_ante']) is not int or type(view.get('ante_num')) is not int
            or proof['before_ante'] != view['ante_num']
            or ('ante' in end and (type(end['ante']) is not int or end['ante'] != proof['before_ante']))
            or type(proof['after_ante']) is not int or proof['after_ante'] < 1
            or type(proof['raw_won']) is not bool or type(proof['mr_bones']) is not bool
            or not _nonnegative_score(proof['score'])):
        raise ValueError('terminal proof does not match the last public state')
    if not end['win'] and not uncredited:
        if proof['state'] != 'GAME_OVER' or proof['after_ante'] > 8:
            raise ValueError('a losing episode must end at GAME_OVER unless marked uncredited')
        return

    current = [b for b in view.get('blinds', {}).values() if b.get('status') == 'CURRENT']
    boss = current[0] if len(current) == 1 and current[0].get('type') == 'BOSS' else {}
    target, score = proof['target'], proof['score']
    before_score = view.get('round', {}).get('chips')
    action = canonical_action(last.get('action'))
    if not (isinstance(action, tuple) and action and action[0] == 'PlayHand'
            and view.get('state') == 'SELECTING_HAND' and proof['before_ante'] == 8
            and proof['after_ante'] == 9 and proof['state'] == 'ROUND_EVAL'
            and proof['boss_status'] == 'DEFEATED' and proof['raw_won'] and boss
            and ('blind' not in proof or proof['blind'] == boss.get('name'))
            and _nonnegative_score(target) and target > 0 and _nonnegative_score(boss.get('score'))
            and target == boss['score'] and _nonnegative_score(before_score)
            and before_score < target and score >= before_score):
        raise ValueError('invalid completed Ante 8 Boss transition')
    bones = (proof['mr_bones'] and score >= .25*target
             and any(j.get('key') == 'j_mr_bones' for j in view.get('jokers', [])))
    if (proof['mr_bones'] and not bones) or end['win'] != (score >= target or bones):
        raise ValueError('terminal credit disagrees with the score and Mr. Bones proof')
    # The referee counts a completed but unpaid transition as a loss, even if
    # the engine sets raw_won. Its last play must be a real public candidate.
    decision(last)


def read_episode(path, *, raw=None):
    """Validate one entire file before exposing any of its decisions to training."""
    path = Path(path)
    compressed = path.name.endswith('.gz')
    if raw is None:
        stream = (gzip.open if compressed else open)(path, 'rt', encoding='utf8')
    else:
        source = BytesIO(raw)
        stream = TextIOWrapper(gzip.GzipFile(fileobj=source) if compressed else source, encoding='utf8')
    rows = []
    end = None
    condition = None
    with stream as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            if end is not None:
                raise ValueError(f'{path}:{lineno}: record after terminal metadata')
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f'{path}:{lineno}: expected a JSON object')
            if 'end' in row:
                end = row['end']
                continue
            view = row.get('view')
            if not isinstance(view, dict) or view.get('schema') != SCHEMA:
                raise ValueError(f'{path}:{lineno}: not a public-view trajectory')
            current = (view.get('deck'), view.get('stake'))
            if not isinstance(current[0], str) or type(current[1]) is not int or not 1 <= current[1] <= 8:
                raise ValueError(f'{path}:{lineno}: invalid deck/stake')
            if condition is not None and current != condition:
                raise ValueError(f'{path}:{lineno}: deck/stake changed inside an episode')
            condition = current
            rows.append(row)
    if not rows or not isinstance(end, dict):
        raise ValueError(f'{path}: missing complete episode and terminal record')
    if type(end.get('steps')) is not int or end['steps'] != len(rows):
        raise ValueError(f'{path}: terminal step count does not match trajectory')
    if not isinstance(end.get('seed'), str) or not end['seed'] or len(end['seed']) > 64:
        raise ValueError(f'{path}: missing episode seed for data isolation')
    _terminal_proof(end, rows[-1])
    return rows, end, condition


def discover(inputs):
    paths = []
    for item in inputs:
        path = Path(item).resolve()
        if path.is_dir():
            found = sorted((*path.glob('*.jsonl.gz'), *path.glob('*.jsonl')))
            if not found:
                raise ValueError(f'{path}: no episode .jsonl[.gz] files')
            paths.extend(found)
        elif path.is_file() and (path.name.endswith('.jsonl.gz') or path.suffix == '.jsonl'):
            paths.append(path)
        else:
            raise ValueError(f'{path}: expected an episode file or its directory')
    if len(set(paths)) != len(paths):
        raise ValueError('the same trajectory file was supplied more than once')
    return paths


def scan(inputs, *, expected_digests=None, on_episode=None, feature_cache=None):
    paths = discover(inputs)

    def raw_episodes():
        for path in paths:
            digest = digest_file(path)
            if expected_digests is not None and digest != expected_digests.get(path):
                raise ValueError(f'{path}: trajectory changed after source selection')
            rows, end, (back, stake) = read_episode(path)
            for row in rows:
                decision(row)  # Fail before training if the label is unrepresentable.
            yield Episode(path, end['seed'].upper(), len(rows), digest, back, stake)

    stream = raw_episodes() if feature_cache is None else feature_cache.prepare(paths, expected_digests)
    episodes = []
    try:
        for episode in stream:
            episodes.append(episode)
            if on_episode is not None:
                on_episode(episode)
    finally:
        stream.close()
    return episodes


def split_episodes(training, validation=None, *, fraction=.1, seed=67128):
    combined = list(training) + list(validation or [])
    if not combined:
        raise ValueError('no complete episodes were supplied')
    keys = [episode.seed for episode in combined]
    if len(set(keys)) != len(keys):
        raise ValueError('duplicate episode seed, including across train and validation')
    if len({(e.back, e.stake) for e in combined}) != 1:
        raise ValueError('train and validation must use the same deck and stake')
    if validation is not None:
        train, valid = list(training), list(validation)
    else:
        if not 0 < fraction < 1 or len(training) < 2:
            raise ValueError('an automatic split requires two episodes and 0 < fraction < 1')
        ordered = sorted(training, key=lambda e: fingerprint([seed, e.seed]))
        n = max(1, min(len(ordered)-1, round(len(ordered)*fraction)))
        valid, train = ordered[:n], ordered[n:]
    if not train or not valid:
        raise ValueError('training and validation both require at least one complete episode')
    return sorted(train, key=lambda e: e.seed), sorted(valid, key=lambda e: e.seed)


def manifest(training, validation):
    return {'schema': 'balatro-bc-data/1',
            'train': [e.identity() for e in sorted(training, key=lambda e: e.seed)],
            'validation': [e.identity() for e in sorted(validation, key=lambda e: e.seed)]}


def batches(episodes, batch_size, *, seed=None, buffer_size=128):
    """Bounded-memory shuffling: one raw episode plus a small decision buffer."""
    if batch_size < 1 or buffer_size < batch_size:
        raise ValueError('buffer_size must be at least the positive batch_size')
    rng = random.Random(seed)
    order = list(episodes)
    if seed is not None:
        rng.shuffle(order)
    pending = []
    for episode in order:
        if episode.cache is None:
            if digest_file(episode.path) != episode.sha256:
                raise ValueError(f'{episode.path}: trajectory changed after manifest validation')
            rows, _, _ = read_episode(episode.path)
            resolve = decision
        else:
            rows = list(episode.cache.offsets)
            resolve = episode.cache.reader(episode.path)
        if seed is not None:
            rng.shuffle(rows)
        for row in rows:
            sample = resolve(row)
            if sample is None or (episode.cache is None and len(sample.actions) == 1):
                continue  # Preserve forced steps in the shuffle, but not in the loss.
            pending.append(sample)
            if len(pending) >= buffer_size:
                if seed is not None:
                    rng.shuffle(pending)
                whole = len(pending)//batch_size*batch_size
                for i in range(0, whole, batch_size):
                    yield pending[i:i+batch_size]
                del pending[:whole]
    if seed is not None:
        rng.shuffle(pending)
    for i in range(0, len(pending), batch_size):
        yield pending[i:i+batch_size]
