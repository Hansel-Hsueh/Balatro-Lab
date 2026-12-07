"""Private, bounded-memory shards of already validated public BC features.

A job builds these once, from the exact bytes checked against its dataset pin.
Only file offsets travel to training lanes; no view dictionaries, teacher
scores or terminal records are cached. Shards are scratch data, not snapshots.
"""
from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
from multiprocessing import get_context
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import zlib

import numpy as np
import torch

from bc_data import Episode, decision, read_episode
from bc_policy import CloneFamily, EncodedDecision, encode_decision
from lab_cpu import prefer_performance, worker_limit
from player_attention import CATS, NUMS
from player_preview import DRAW_FEATURES, selection_from_slots

_HEADER = struct.Struct('<III?IB4d')  # tokens, hand start/count, selecting, label, families, public resources
_FAMILY = struct.Struct('<BIB')  # family, candidates, target width
_INDEX = '<u4'


def _pack(sample):
    parts = [_HEADER.pack(len(sample.cat), sample.hand_start, sample.hand_count, sample.selecting,
                          sample.target, len(sample.families), *sample.resources)]

    def add(array, dtype):
        parts.append(np.asarray(array, dtype=dtype).tobytes())

    add(sample.cat, '<u2')  # pinned vocabulary; numeric columns already float32
    add(sample.num, '<f4')
    for part in sample.families:
        pointers = part.selection.slots if part.kind < 2 else part.layout[1]
        parts.append(_FAMILY.pack(part.kind, len(part.indices), pointers.shape[1]))
        add(part.indices, _INDEX)
        add(pointers, _INDEX)
        if part.kind < 2:
            # All workbench/CLI models consume these panels in float32.
            add(part.features, '<f4')
            if part.kind == 0:
                add(part.kinds, 'u1')
        else:
            add(part.layout[0], 'u1')
    return zlib.compress(b''.join(parts), level=1)


def _unpack(blob):
    # Own writable storage for torch.from_numpy; no pickle deserialization.
    data = bytearray(zlib.decompress(blob))
    tokens, start, hand, selecting, target, count, *resources = _HEADER.unpack_from(data)
    offset = _HEADER.size

    def take(dtype, *shape):
        nonlocal offset
        array = np.ndarray(shape, dtype=dtype, buffer=data, offset=offset)
        offset += array.nbytes
        return array

    cat = torch.from_numpy(take('<u2', tokens, len(CATS)).astype(np.int64))
    num = torch.from_numpy(take('<f4', tokens, 2*len(NUMS)))
    families = []
    for _ in range(count):
        f, n, k = _FAMILY.unpack_from(data, offset)
        offset += _FAMILY.size
        ix = take(_INDEX, n).tolist()
        pointers = take(_INDEX, n, k)
        if f < 2:
            selection = selection_from_slots(pointers, hand)
            hints = take('<f4', n, 5 if f == 0 else DRAW_FEATURES)
            kinds = take('u1', n) if f == 0 else None
            families.append(CloneFamily(f, ix, selection, features=hints, kinds=kinds))
        else:
            ids = torch.from_numpy(take('u1', n).astype(np.int64))
            p = torch.from_numpy(pointers.astype(np.int64))
            families.append(CloneFamily(f, ix, layout=(ids, p)))
    if offset != len(data):
        raise ValueError('invalid BC feature record length')
    return EncodedDecision(cat, num, start, hand, selecting, tuple(resources), tuple(families), target)


def _stamp(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@dataclass(frozen=True, slots=True)
class FeatureRef:
    path: str
    offset: int
    length: int


@dataclass(frozen=True, slots=True)
class _Shard:
    path: str
    stamp: tuple
    offsets: tuple

    def reader(self, source):
        try:
            unchanged = _stamp(source.stat()) == self.stamp
        except FileNotFoundError:
            unchanged = False
        if not unchanged:
            raise ValueError(f'{source}: trajectory changed after manifest validation')
        return lambda address: None if address is None else FeatureRef(self.path, *address)


def _prepare(task):
    path, expected, check, output = task
    stamp = _stamp(path.stat())
    raw = path.read_bytes()
    # Windows fstat and pathlib.stat need not expose the same file identity.
    if _stamp(path.stat()) != stamp:
        raise ValueError(f'{path}: trajectory changed during source validation')
    digest = hashlib.sha256(raw).hexdigest()
    if check and digest != expected:
        raise ValueError(f'{path}: trajectory changed after source selection')
    rows, end, (back, stake) = read_episode(path, raw=raw)
    offsets = []
    with open(output, 'xb') as stream:
        for row in rows:
            sample = decision(row)
            if len(sample.actions) == 1:
                offsets.append(None)
                continue
            blob = _pack(encode_decision(sample.view, sample.actions, sample.target))
            offsets.append((stream.tell(), len(blob)))
            stream.write(blob)
    shard = _Shard(output, stamp, tuple(offsets))
    return Episode(path, end['seed'].upper(), len(rows), digest, back, stake, shard)


def _init_worker():
    torch.set_num_threads(prefer_performance(pool_worker=True))


class FeatureCache(TemporaryDirectory):
    def __init__(self, directory, workers):
        super().__init__(dir=directory, prefix='.bc-features-')
        self.workers = worker_limit(workers)
        self._next = 0

    def __enter__(self):
        return self

    def prepare(self, paths, expected):
        start = self._next
        self._next += len(paths)
        tasks = ((path, expected.get(path) if expected is not None else None, expected is not None,
                  str(Path(self.name)/f'{i}.bin')) for i, path in enumerate(paths, start))
        # Don't pay for spawned Torch interpreters on small smoke tests.
        workers = min(self.workers, len(paths)//8)
        if workers < 2:
            yield from map(_prepare, tasks)
        else:
            with get_context('spawn').Pool(workers, initializer=_init_worker) as pool:
                yield from pool.imap(_prepare, tasks, chunksize=1)


def load_batch(samples):
    """Resolve a minibatch in its original order, opening each shard at most once."""
    with ExitStack() as resources:
        streams = {}
        result = []
        for sample in samples:
            if isinstance(sample, FeatureRef):
                stream = streams.get(sample.path)
                if stream is None:
                    stream = streams[sample.path] = resources.enter_context(open(sample.path, 'rb'))
                stream.seek(sample.offset)
                result.append(_unpack(stream.read(sample.length)))
            elif isinstance(sample, EncodedDecision):
                result.append(sample)
            else:
                result.append(encode_decision(sample.view, sample.actions, sample.target))
        return result
