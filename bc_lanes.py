"""Synchronous executed-action BC batches and independent fixed-panel validation."""
from concurrent.futures import ProcessPoolExecutor, wait
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import math
from multiprocessing import get_context
from multiprocessing.shared_memory import SharedMemory

import numpy as np
import torch

import black_white_bc as bc
from attention_spec import AttentionSpec
from bc_features import FeatureRef
from lab_cpu import prefer_performance, worker_limit
from player_attention import BC_HEAD, fresh_model


_DTYPES = {torch.float32: np.dtype('float32'), torch.float64: np.dtype('float64')}


@dataclass(frozen=True)
class _Snapshot:
    version: int
    name: str
    spec: AttentionSpec
    dtype: np.dtype
    size: int
    trainable: tuple

    def row(self, memory, index):
        return np.ndarray((self.size,), dtype=self.dtype, buffer=memory.buf,
                          offset=index * self.size * self.dtype.itemsize)


# Only spawn workers use these globals. The controller never installs a model here.
_worker_shape = _worker_weights = _worker_model = _worker_memory = None
_worker_flat = _worker_trainable = None


def _init_worker():
    torch.set_num_threads(prefer_performance(pool_worker=True))


def _arena(snapshot):
    global _worker_memory
    if _worker_memory is None or _worker_memory.name != snapshot.name:
        if _worker_memory is not None:
            _worker_memory.close()
        _worker_memory = SharedMemory(name=snapshot.name)
    return _worker_memory


def _sync_worker(snapshot):
    global _worker_shape, _worker_weights, _worker_model, _worker_flat, _worker_trainable
    shape = (snapshot.spec, snapshot.dtype)
    version = (snapshot.name, snapshot.version)
    if _worker_shape != shape:
        model = fresh_model(snapshot.spec, head_kind=BC_HEAD)
        _worker_model = model.to(dtype=torch.from_numpy(np.empty(0, dtype=snapshot.dtype)).dtype)
        # Private contiguous parameter storage: a single memcpy refreshes the
        # whole replica. Never alias the shared arena across publications.
        _worker_flat = torch.empty(snapshot.size, dtype=next(_worker_model.parameters()).dtype)
        torch.nn.utils.vector_to_parameters(_worker_flat, _worker_model.parameters())
        _worker_shape, _worker_weights, _worker_trainable = shape, None, None
    if _worker_weights != version:
        np.copyto(_worker_flat.numpy(), snapshot.row(_arena(snapshot), 0))
        if _worker_trainable != snapshot.trainable:
            for p, trainable in zip(_worker_model.parameters(), snapshot.trainable, strict=True):
                p.requires_grad_(trainable)
            _worker_trainable = snapshot.trainable
        _worker_weights = version
    return _worker_model


def _store_gradients(row, params):
    offset = 0
    used = []
    for p in params:
        stop = offset + p.numel()
        grad = p.grad
        row[offset:stop] = grad.detach().reshape(-1).numpy() if grad is not None else 0
        used.append(grad is not None)
        offset = stop
    return used


def _train_shard(snapshot, slot, shard):
    model = _sync_worker(snapshot)
    model.train()
    model.zero_grad(set_to_none=True)
    loss, hits = bc._hard_ce(model, shard)
    if not torch.isfinite(loss):
        raise RuntimeError('non-finite BC loss; no optimizer update applied')
    loss.backward()
    used = _store_gradients(snapshot.row(_arena(snapshot), slot), model.parameters())
    return float(loss.detach()), hits, used


def _evaluate_shard(snapshot, shard):
    model = _sync_worker(snapshot)
    model.eval()
    return bc.evaluate_batch(model, shard)


def _shards(batch, lanes):
    active = min(lanes, len(batch))
    q, extra = divmod(len(batch), active)
    # Consecutive decisions from one game often put the whole shop on one
    # lane and all hand decisions on another. Compressed record size is a
    # cheap cost proxy. Keep the shard sizes and original order within each.
    if q >= 2 and active > 1 and all(isinstance(s, FeatureRef) for s in batch):
        groups = [[] for _ in range(active)]
        loads = [0] * active
        for j in sorted(range(len(batch)), key=lambda i: -batch[i].length):
            slot = min((i for i in range(active) if len(groups[i]) < q+(i < extra)), key=loads.__getitem__)
            groups[slot].append(j)
            loads[slot] += batch[j].length
        for group in groups:
            yield tuple(batch[j] for j in sorted(group))
        return
    start = 0
    for i in range(active):
        end = start + q + (i < extra)
        yield batch[start:end]
        start = end


def _validation_game(model, seed, back, stake, step_cap):
    import lab_experiment as lab
    from player_runner import episode

    # Independent of task order, lane, training RNG, and Python's hash salt.
    tie_seed = int.from_bytes(hashlib.sha256(f'bc-eval-ties/{seed}'.encode('utf-8')).digest()[:8], 'big')
    bill = lab.Bill(lab.DEFAULT)
    try:
        with torch.inference_mode():
            result, _ = episode(model, seed, np.random.default_rng(tie_seed), back=back, stake=stake,
                                bill=bill, training=False, limit_clone_swaps=True, step_cap=step_cap)
        return result['win'], result['ante'], math.fsum(bill.parts)
    except Exception as exc:
        exc.add_note(f'BC validation seed: {seed!r}')
        raise


def _validate_seed(snapshot, seed, back, stake, step_cap):
    return _validation_game(_sync_worker(snapshot), seed, back, stake, step_cap)


class BCLanes:
    """Use inside a ``with`` block; operations on one context are synchronous.

    Parallel lanes use CPU architecture-C models. Workers reuse private model
    instances and one shared buffer carries an immutable weight snapshot and
    disjoint gradient rows. Only the caller owns the optimizer.
    """

    def __init__(self, lanes: int, threads: int):
        if type(lanes) is not int or lanes < 1 or type(threads) is not int or threads < 1:
            raise ValueError('lanes and threads must be positive integers')
        self.lanes = worker_limit(lanes)
        self.threads = threads
        self._old_threads = None
        self._version = 0
        self._pool = self._memory = None

    def __enter__(self):
        if self._old_threads is not None:
            raise RuntimeError('BC lanes context is already active')
        old_threads = torch.get_num_threads()
        torch.set_num_threads(prefer_performance(self.threads if self.lanes == 1 else 1))
        self._old_threads = old_threads
        return self

    def __exit__(self, *exc):
        try:
            if self._pool is not None:
                self._pool.shutdown(wait=True)
        finally:
            self._pool = None
            try:
                self._release_memory()
            finally:
                old_threads, self._old_threads = self._old_threads, None
                if old_threads is not None:
                    torch.set_num_threads(old_threads)

    def _require_context(self):
        if self._old_threads is None:
            raise RuntimeError('use BCLanes inside a with block')

    def _release_memory(self):
        memory, self._memory = self._memory, None
        if memory is not None:
            try:
                memory.close()
            finally:
                memory.unlink()

    def _publish(self, model, params, gradient_rows=0):
        if model.head_kind != BC_HEAD or next(model.buffers(), None) is not None:
            raise ValueError('parallel BC requires an architecture-C model without buffers')
        dtype = _DTYPES.get(params[0].dtype)
        if dtype is None or any(p.device.type != 'cpu' or p.dtype != params[0].dtype for p in params):
            raise ValueError('parallel BC requires uniform CPU float32 or float64 parameters')
        size = sum(p.numel() for p in params)
        nbytes = (1 + gradient_rows) * size * dtype.itemsize
        if self._memory is None or self._memory.size < nbytes:
            self._release_memory()
            self._memory = SharedMemory(create=True, size=nbytes)
        self._version += 1
        snapshot = _Snapshot(self._version, self._memory.name, model.spec, dtype, size,
                             tuple(p.requires_grad for p in params))
        with torch.no_grad():
            snapshot.row(self._memory, 0)[:] = torch.nn.utils.parameters_to_vector(params).numpy()
        return snapshot

    def _map(self, function, tasks):
        if self._pool is None:
            self._pool = ProcessPoolExecutor(self.lanes, mp_context=get_context('spawn'),
                                             initializer=_init_worker)
        futures = []
        try:
            for task in tasks:
                futures.append(self._pool.submit(function, *task))
            return [future.result() for future in futures]
        finally:
            # Even on a failed shard/game, no task may read or write this
            # snapshot after control returns and the next call republishes it.
            if futures:
                wait(futures)

    def train_batch(self, model, optimizer, batch, *, clip_grad=1.):
        self._require_context()
        batch = tuple(batch)
        if not batch:
            raise ValueError('a BC batch must contain at least one decision')
        if min(self.lanes, len(batch)) == 1:
            return bc.train_batch(model, optimizer, batch, clip_grad=clip_grad)

        shards = list(_shards(batch, self.lanes))
        sizes = list(map(len, shards))
        params = tuple(model.parameters())
        snapshot = self._publish(model, params, gradient_rows=len(shards))
        results = self._map(_train_shard, ((snapshot, slot, shard) for slot, shard in enumerate(shards, 1)))

        # Reduce shard means in a fixed order. A parameter unused by all
        # decisions stays grad=None (AdamW must not decay or step it).
        rows = np.ndarray((len(shards), snapshot.size), dtype=snapshot.dtype,
                          buffer=self._memory.buf, offset=snapshot.size*snapshot.dtype.itemsize)
        # Avoid allocating a float64 product the size of the network per lane.
        acc = np.einsum('i,ij->j', sizes, rows, dtype=np.float64, optimize=False)
        acc /= len(batch)
        mean = torch.from_numpy(acc.astype(snapshot.dtype, copy=False))
        model.train()
        optimizer.zero_grad(set_to_none=True)
        for i, (p, grad) in enumerate(zip(params, mean.split([p.numel() for p in params]))):
            if any(used[i] for _, _, used in results):
                if p.grad is None:
                    p.grad = grad.view_as(p)
                else:
                    p.grad.add_(grad.view_as(p))
        torch.nn.utils.clip_grad_norm_(params, clip_grad, error_if_nonfinite=True)
        optimizer.step()
        return (math.fsum(size * loss for size, (loss, _, _) in zip(sizes, results)) / len(batch),
                sum(hits for _, hits, _ in results))

    def evaluate_batch(self, model, batch):
        self._require_context()
        if min(self.lanes, len(batch)) <= 1:
            return bc.evaluate_batch(model, batch)
        shards = tuple(_shards(batch, self.lanes))
        snapshot = self._publish(model, tuple(model.parameters()))
        results = self._map(_evaluate_shard, ((snapshot, shard) for shard in shards))
        return (math.fsum(len(shard)*loss for shard, (loss, _) in zip(shards, results)) / len(batch),
                sum(hits for _, hits in results))

    def validate(self, model, seeds, *, back, stake, step_cap):
        """Evaluate exactly the supplied ordered panel, or propagate any failure."""
        self._require_context()
        if isinstance(seeds, (str, bytes)):
            raise ValueError('expected an ordered collection of validation seeds')
        seeds = tuple(seeds)
        if not seeds or any(not isinstance(seed, str) or not seed for seed in seeds):
            raise ValueError('a fixed validation panel must contain nonempty seed strings')
        if self.lanes == 1:
            # episode switches module mode in-place; never give it the caller's model.
            replica = deepcopy(model)
            results = [_validation_game(replica, seed, back, stake, step_cap) for seed in seeds]
        else:
            snapshot = self._publish(model, tuple(model.parameters()))
            results = self._map(_validate_seed, ((snapshot, seed, back, stake, step_cap) for seed in seeds))
        n = len(seeds)
        return dict(n=n, wins=sum(win for win, _, _ in results),
                    mean_ante=math.fsum(ante for _, ante, _ in results) / n,
                    mean_reward=math.fsum(reward for _, _, reward in results) / n)
