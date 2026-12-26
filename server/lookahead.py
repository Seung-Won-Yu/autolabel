"""One speculative feature slot. Never stores proposals, classes or reference boxes."""
from threading import Lock

from PIL import Image

from server import dinov3, examples

_worker = Lock()
_guard = Lock()
_slot = None


def _key(pid, iid, path, engine):
    st = path.stat()
    version = dinov3.WEIGHTS.stat().st_mtime_ns if engine == "dinov3" else None
    return (pid, iid, path, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns, engine, version)


def prepare(pid, iid, path, engine):
    global _slot
    if not _worker.acquire(blocking=False):
        return False
    try:
        key = _key(pid, iid, path, engine)
        with _guard:
            if _slot is not None and _slot[0] == key:
                return True
            _slot = None
        with Image.open(path) as raw:
            if raw.width * raw.height > 12_000_000:
                return False
            image = raw.convert("RGB")
        value = dinov3.try_prepare(image, key[-1]) if engine == "dinov3" else examples.spots(image)
        if value is None or key != _key(pid, iid, path, engine):
            return False
        with _guard:
            _slot = (key, value)
        return True
    finally:
        _worker.release()


def take(pid, iid, path, engine):
    global _slot
    try:
        key = _key(pid, iid, path, engine)
    except OSError:
        return None
    with _guard:
        if _slot is not None and _slot[0] == key:
            _, value = _slot
            _slot = None
            return value
    return None
