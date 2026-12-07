"""CPU scheduling for small, synchronous PyTorch training jobs."""
from functools import lru_cache
import os


def _groups(cpus):
    # CPU set records: ID, processor group, physical core, LLC, efficiency class.
    # Keep E cores which share the fast LLC. A separate low-efficiency island
    # can stall a whole synchronous batch; homogeneous machines stay unpinned.
    classes = {eff for _, _, _, _, eff in cpus}
    if len(classes) <= 1:
        return [], []
    fast = [cpu for cpu in cpus if cpu[-1] == max(classes)]
    llcs = {(group, cache) for _, group, _, cache, _ in fast}
    shared = [cpu for cpu in cpus if (cpu[1], cpu[3]) in llcs]
    return fast, shared


@lru_cache(1)
def _windows_groups():
    if os.name != 'nt':
        return [], []
    import ctypes as C
    import struct
    from ctypes import wintypes as W

    try:
        k32 = C.WinDLL('kernel32', use_last_error=True)
        k32.GetCurrentProcess.restype = W.HANDLE
        query = k32.GetSystemCpuSetInformation
        query.argtypes = (C.c_void_p, W.ULONG, C.POINTER(W.ULONG), W.HANDLE, W.ULONG)
        query.restype = W.BOOL
        size = W.ULONG()
        proc = k32.GetCurrentProcess()
        query(None, 0, C.byref(size), proc, 0)
        if not size.value:
            return [], []
        buf = C.create_string_buffer(size.value)
        if not query(buf, size.value, C.byref(size), proc, 0):
            return [], []
        cpus, off = [], 0
        while off + 8 <= size.value:
            length, kind = struct.unpack_from('<II', buf, off)
            if length < 8 or off + length > size.value:
                break
            if kind == 0 and length >= 20:
                cid, group, _, core, cache, _, eff, flags = struct.unpack_from('<IH6B', buf, off + 8)
                # Do not select cores reserved for a different process.
                if not flags & 2 or flags & 4:
                    cpus.append((cid, group, core, cache, eff))
            off += length
        return _groups(cpus)
    except (AttributeError, OSError):
        return [], []


def _physical(cpus):
    return len({(group, core) for _, group, core, _, _ in cpus})


def worker_limit(requested):
    _, shared = _windows_groups()
    available = getattr(os, 'process_cpu_count', os.cpu_count)() or 1
    if shared:
        available = min(available, max(1, _physical(shared) - 2))
    return min(requested, available)


def prefer_performance(threads=1, *, pool_worker=False):
    """Disable EcoQoS; return the effective intra-op budget on hybrid Windows."""
    if os.name != 'nt':
        return threads
    import ctypes as C
    from ctypes import wintypes as W

    k32 = C.WinDLL('kernel32', use_last_error=True)
    k32.GetCurrentProcess.restype = k32.GetCurrentThread.restype = W.HANDLE
    proc, thread = k32.GetCurrentProcess(), k32.GetCurrentThread()
    try:
        class PowerThrottle(C.Structure):
            _fields_ = [('Version', W.ULONG), ('ControlMask', W.ULONG), ('StateMask', W.ULONG)]

        power = PowerThrottle(1, 1, 0)  # override execution-speed throttling only
        for api, handle, cls in ((k32.SetProcessInformation, proc, 4),
                                 (k32.SetThreadInformation, thread, 3)):
            api.argtypes = (W.HANDLE, C.c_int, C.c_void_p, W.DWORD)
            api.restype = W.BOOL
            api(handle, cls, C.byref(power), C.sizeof(power))
    except (AttributeError, OSError):
        pass
    fast, shared = _windows_groups()
    cpus = shared if pool_worker else fast
    if not cpus:
        return threads
    try:
        ids = (W.ULONG * len(cpus))(*(cpu[0] for cpu in cpus))
        for api, handle in ((k32.SetProcessDefaultCpuSets, proc), (k32.SetThreadSelectedCpuSets, thread)):
            api.argtypes = (W.HANDLE, C.POINTER(W.ULONG), W.ULONG)
            api.restype = W.BOOL
            api(handle, ids, len(ids))
    except (AttributeError, OSError):
        pass
    return min(threads, max(1, _physical(fast))) if not pool_worker else 1
