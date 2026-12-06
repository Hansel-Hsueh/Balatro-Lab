"""Atomic workbench JSON storage. Windows readers allow renaming an open file."""
import json
import os
from pathlib import Path
import tempfile
import time

if os.name == 'nt':
    import ctypes
    from ctypes import wintypes
    import msvcrt
    _kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    _open = _kernel.CreateFileW
    _open.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                      wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
    _open.restype = wintypes.HANDLE
    _kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    _kernel.CloseHandle.restype = wintypes.BOOL
    _rename = _kernel.SetFileInformationByHandle
    _rename.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)
    _rename.restype = wintypes.BOOL

    class _RenameInfo(ctypes.Structure):
        _fields_ = [('Flags', wintypes.DWORD), ('RootDirectory', wintypes.HANDLE),
                    ('FileNameLength', wintypes.DWORD), ('FileName', wintypes.WCHAR * 1)]


def shared_reader(path):
    if os.name != 'nt':
        return Path(path).open('rb')
    # GENERIC_READ, FILE_SHARE_READ | WRITE | DELETE, OPEN_EXISTING, NORMAL.
    handle = _open(str(path), 0x80000000, 7, None, 3, 0x80, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except BaseException:
        _kernel.CloseHandle(handle)
        raise
    return os.fdopen(fd, 'rb')  # descriptor now owns the handle


def read_json(path):
    with shared_reader(path) as f:
        raw = f.read()
    return json.loads(raw)  # parse off-handle; accepts UTF-8 with/without BOM


def _replace_file(tmp, path):
    try:
        os.replace(tmp, path)
        return
    except OSError as exc:
        if os.name != 'nt' or getattr(exc, 'winerror', None) not in (5, 32, 33):
            raise
        # MoveFileEx can reject an *open destination* even with SHARE_DELETE.
        # FileRenameInfoEx can atomically switch it while readers finish the old
        # version. Older filesystems fall back to retrying the ordinary replace.
        handle = _open(str(tmp), 0x10000, 7, None, 3, 0x80, None)  # DELETE access
        if handle == ctypes.c_void_p(-1).value:
            raise
        try:
            name = str(Path(path).absolute()).encode('utf-16-le')
            off = _RenameInfo.FileName.offset
            buf = ctypes.create_string_buffer(max(ctypes.sizeof(_RenameInfo), off + len(name) + 2))
            info = _RenameInfo.from_buffer(buf)
            info.Flags = 3  # FILE_RENAME_REPLACE_IF_EXISTS | FILE_RENAME_POSIX_SEMANTICS
            info.FileNameLength = len(name)
            ctypes.memmove(ctypes.addressof(buf)+off, name, len(name))
            if not _rename(handle, 22, buf, len(buf)):  # FileRenameInfoEx
                raise exc
        finally:
            _kernel.CloseHandle(handle)


def publish_temp(tmp, path, timeout=4.):
    """Never delete/truncate the live destination. Only retry Win32 sharing/access failures."""
    deadline = time.monotonic() + timeout
    delay = .01
    while True:
        try:
            _replace_file(tmp, path)
            return
        except OSError as exc:
            left = deadline - time.monotonic()
            if getattr(exc, 'winerror', None) not in (5, 32, 33) or left <= 0:
                raise
            time.sleep(min(delay, left)); delay = min(.25, delay * 2)


def save_json(path, obj, *, timeout=4.):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(obj, ensure_ascii=False, allow_nan=False).encode('utf8')
    checkpoint = path.name in ('latest.json', 'best.json')
    # A unique sibling also prevents two threads in one PID from sharing a temp file.
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.stem+'.', suffix='.tmp')
    complete = False
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(data)
            if checkpoint:
                f.flush(); os.fsync(f.fileno())
        complete = True
        publish_temp(tmp, path, timeout)
    except BaseException as exc:
        if complete and checkpoint:
            exc.add_note(f'原检查点未被删除；完整待保存文件：{tmp}')
        else:
            try:os.unlink(tmp)
            except OSError:pass
        raise
