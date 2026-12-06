"""Multiprocessing episode pool for synchronous minibatch REINFORCE and parallel validation."""
from multiprocessing import get_context
from multiprocessing.shared_memory import SharedMemory
import os
import numpy as np
import torch
from torch import nn

_STATE = {}


def _disable_eco_qos():
    if os.name != 'nt':
        return
    try:
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.WinDLL('kernel32', use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.GetCurrentThread.restype = wintypes.HANDLE
        k32.SetProcessInformation.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)
        k32.SetProcessInformation.restype = wintypes.BOOL
        k32.SetThreadInformation.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)
        k32.SetThreadInformation.restype = wintypes.BOOL
        class _PowerThrottle(ctypes.Structure):
            _fields_ = [('Version', ctypes.c_uint32), ('ControlMask', ctypes.c_uint32), ('StateMask', ctypes.c_uint32)]
        opt = _PowerThrottle(1, 1, 0)
        k32.SetProcessInformation(k32.GetCurrentProcess(), 4, ctypes.byref(opt), ctypes.sizeof(opt))
        k32.SetThreadInformation(k32.GetCurrentThread(), 3, ctypes.byref(opt), ctypes.sizeof(opt))
    except Exception:
        pass


def _init_worker(shm_name, n_params, spec_dict, head_kind, cfg, back, stake, opening_shm_name):
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    _disable_eco_qos()
    torch.set_num_threads(1)
    from attention_spec import AttentionSpec
    from player_attention import fresh_model
    shm = SharedMemory(name=shm_name)
    model = fresh_model(AttentionSpec.parse(spec_dict), head_kind=head_kind)
    opening_shm = SharedMemory(name=opening_shm_name) if opening_shm_name else None
    _STATE.update(shm=shm, n_params=n_params, model=model, cfg=cfg, back=back, stake=stake,
                  opening_shm=opening_shm, version=-1)


def _sync_weights(version):
    if _STATE['version'] == version:
        return
    arr = np.ndarray((_STATE['n_params'],), dtype='<f4', buffer=_STATE['shm'].buf)
    nn.utils.vector_to_parameters(torch.from_numpy(arr.copy()), _STATE['model'].parameters())
    _STATE['version'] = version


def _run_train_episode(task):
    version, game_idx, seed, record_trace = task
    from lab_experiment import Bill
    from lab_trace import Tape
    from player_runner import episode
    _sync_weights(version)
    cfg = _STATE['cfg']
    bill = Bill(cfg)
    tape = Tape() if record_trace else None
    r, updates = episode(
        _STATE['model'], seed, np.random.default_rng(67128 + game_idx),
        training=True,
        bill=bill, observe=tape, back=_STATE['back'], stake=_STATE['stake'],
    )
    with torch.no_grad():
        grad = nn.utils.parameters_to_vector(updates).cpu().numpy().astype('<f4', copy=False).tobytes()
    trace_data = (list(tape.frames), tape.steps, tape.last_input) if tape is not None else None
    bill_data = dict(progress=bill.progress, first_small=bill.first_small,
                     counts=bill.counts, clears=bill.clears, chips=bill.chips, loss_discards=bill.loss_discards, parts=bill.parts)
    return game_idx, seed, r, bill_data, trace_data, grad


def _run_valid_episode(task):
    version, idx, seed, record_trace = task
    from lab_experiment import Bill
    from lab_trace import Tape
    from player_runner import episode
    _sync_weights(version)
    cfg = _STATE['cfg']
    bill = Bill(cfg)
    tape = Tape() if record_trace else None
    r, _ = episode(
        _STATE['model'], seed, np.random.default_rng(idx),
        training=False, bill=bill, observe=tape, back=_STATE['back'], stake=_STATE['stake'],
    )
    trace_data = (list(tape.frames), tape.steps, tape.last_input) if tape is not None else None
    bill_data = dict(first_small=bill.first_small, clears=bill.clears, chips=bill.chips, loss_discards=bill.loss_discards, parts=bill.parts)
    return idx, seed, r, bill_data, trace_data


def _run_opening_train(task):
    version, slot, indices = task
    from opening_pretrain import gradient_sum
    _sync_weights(version)
    n, updates = gradient_sum(_STATE['model'], _STATE['back'], _STATE['stake'], indices)
    if n:
        size = sum(p.numel() for p in _STATE['model'].teacher_module().parameters())
        dst = np.ndarray((size,), dtype=np.float64, buffer=_STATE['opening_shm'].buf, offset=slot*size*8)
        dst[:] = nn.utils.parameters_to_vector(updates).numpy()
    return n


def _run_opening_probe(task):
    version, i = task
    from opening_pretrain import probe_score
    _sync_weights(version)
    return probe_score(_STATE['model'], _STATE['back'], _STATE['stake'], i)


class EpisodePool:
    """Reusable spawned worker pool sharing a float32 parameter buffer."""

    def __init__(self, workers, model, cfg, back, stake, *, opening=False):
        self.workers = workers
        self.params = list(model.parameters())
        self.n_params = sum(p.numel() for p in self.params)
        self.opening_params=list(model.teacher_module().parameters()) if opening else []
        self.opening_size=sum(p.numel() for p in self.opening_params)
        self.shm = SharedMemory(create=True, size=max(4, self.n_params * 4))
        self.version = 0
        self.opening_shm = None
        try:
            self._publish(model)
            if opening:
                self.opening_shm = SharedMemory(create=True, size=workers*self.opening_size*8)
            self.pool = get_context('spawn').Pool(
                processes=workers,
                initializer=_init_worker,
                initargs=(self.shm.name, self.n_params, model.spec.to_dict(), model.head_kind, cfg, back, stake,
                          self.opening_shm.name if opening else None),
            )
        except BaseException:
            self._close_memory()
            raise

    def _publish(self, model):
        self.version += 1
        with torch.no_grad():
            vec = nn.utils.parameters_to_vector(self.params).cpu().numpy().astype('<f4', copy=False)
        dst = np.ndarray((self.n_params,), dtype='<f4', buffer=self.shm.buf)
        dst[:] = vec

    def train_batch(self, model, items):
        """Run `items` = [(game_idx, seed, record_trace), ...] on one model snapshot.

        Returns (results_in_order, mean_updates) where gradients are averaged in fixed index order.
        """
        self._publish(model)
        v = self.version
        tasks = [(v, g, seed, trace) for g, seed, trace in items]
        raw = self.pool.map(_run_train_episode, tasks, chunksize=1)
        acc = np.zeros(self.n_params, dtype=np.float64)
        results = []
        for g, seed, r, bill_data, trace_data, grad_bytes in raw:
            acc += np.frombuffer(grad_bytes, dtype='<f4')
            results.append((g, seed, r, bill_data, trace_data))
        mean_vec = torch.from_numpy((acc / len(raw)).astype(np.float32))
        updates = []
        off = 0
        for p in self.params:
            n = p.numel()
            updates.append(mean_vec[off:off + n].view_as(p))
            off += n
        return results, updates

    def opening_train(self, model, indices, should_stop):
        if not indices:return 0,None
        self._publish(model)
        chunk = (len(indices)+self.workers-1)//self.workers
        tasks = [(self.version,slot,indices[i:i+chunk]) for slot,i in enumerate(range(0,len(indices),chunk))]
        # Each task owns a row; pipe messages carry only the accepted sample count.
        src = np.ndarray((self.workers,self.opening_size), dtype=np.float64, buffer=self.opening_shm.buf)
        acc = np.zeros(self.opening_size, dtype=np.float64);n = 0;paused=False
        for slot,used in enumerate(self.pool.imap(_run_opening_train,tasks,chunksize=1)):
            paused=paused or should_stop()
            if used and not paused:acc += src[slot];n += used
        if paused:return None  # drain all writes before reusing shared slots or weights
        if not n:return 0,None
        return n,[g.view_as(p) for g,p in zip(torch.from_numpy(acc).split([p.numel() for p in self.opening_params]),self.opening_params)]

    def opening_probe(self, model, indices, should_stop):
        self._publish(model)
        out=[];paused=False
        for score in self.pool.imap(_run_opening_probe,[(self.version,i) for i in indices],chunksize=1):
            paused=paused or should_stop()
            if not paused:out.append(score)
        return None if paused else out

    def validate(self, model, items, on_done=None, should_stop=None):
        """Run validation `items` = [(idx, seed, record_trace), ...] in parallel."""
        self._publish(model)
        v = self.version
        tasks = [(v, idx, seed, trace) for idx, seed, trace in items]
        out = []
        for res in self.pool.imap(_run_valid_episode, tasks, chunksize=1):
            if should_stop is not None and should_stop():
                return None
            out.append(res)
            if on_done is not None:
                on_done()
        return out

    def close(self):
        try:
            self.pool.terminate()
            self.pool.join()
        finally:
            self._close_memory()

    def _close_memory(self):
        for shm in (self.opening_shm,self.shm):
            if shm is None:continue
            try:shm.close()
            finally:
                try:shm.unlink()
                except FileNotFoundError:pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
