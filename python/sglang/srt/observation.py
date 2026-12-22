"""Record ingress only. No changes to payloads or clocks."""
import hashlib
import json
import os
import time

fd = None


def _log_dir():
    return os.environ.get("LOG_DIR")


def emit(kind, **kwargs):
    global fd
    log_dir = _log_dir()
    if not log_dir:
        return
    if fd is None:
        fd = open(os.path.join(log_dir, f"admission_{os.getpid()}.jsonl"),
                  "a", buffering=1)
    print(json.dumps({"stage": kind, "stamp":time.perf_counter_ns(), **kwargs},
                     separators=(",", ":")), file=fd)


def complete(req, output):
    if not _log_dir():
        return
    import orjson
    digest = hashlib.sha256(orjson.dumps(list(req.input_ids) if req.input_ids is not None else None)).hexdigest()
    emit("complete", rid=req.rid, input_sha=digest, ids=output)


# The generated codec remains byte-for-byte unchanged. Count convert calls only
# within this module's synchronous HTTP contract check, not in other msgspec users.
class CodecProbe:
    def __init__(self, library):
        self.library = library
        self.reset()

    def __getattr__(self, name):
        return getattr(self.library, name)

    def reset(self):
        self.calls = 0
        self.hits = 0
        self.elapsed = 0

    def convert(self, *args, **kwargs):
        self.calls += 1
        t = time.perf_counter_ns()
        out = self.library.convert(*args, **kwargs)
        self.elapsed += time.perf_counter_ns() - t
        self.hits += 1
        return out


def service_setting():
    # An atomic rename at quiescence changes the setting for the entire API.
    log_dir = _log_dir()
    if not log_dir:
        return int(os.environ.get("AX41_REQUEST_MODE", "0"))
    try:
        with open(os.path.join(log_dir, "request_mode")) as f:
            return int(f.read())
    except FileNotFoundError:
        return int(os.environ.get("AX41_REQUEST_MODE", "0"))


def contract(obj, body, scope, check):
    from sglang.api.v1 import api_types
    import threading

    global decoded_ids
    decoded_ids = None
    setting = service_setting()
    mode = setting % 4
    if mode not in (0, 1, 2):
        mode = 0
    if not _log_dir():
        api_types._X_FAST_TOKEN_IDS = bool(mode)
        return check(body)
    if not isinstance(api_types.msgspec, CodecProbe):
        api_types.msgspec = CodecProbe(api_types.msgspec)
    codec = api_types.msgspec
    codec.reset()
    api_types._X_FAST_TOKEN_IDS = bool(mode)
    cpu = time.thread_time_ns()
    before = time.perf_counter_ns()
    error = check(body)
    done = time.perf_counter_ns()
    active = time.thread_time_ns() - cpu
    matched = decoded_ids == body.get("input_ids") == obj.input_ids if error is None else None
    decoded_ids = None
    emit("http", rid=obj.rid, route=scope.get("_admit_http"),
         body=scope.get("_admit_body"), parsed=scope.get("_admit_json"),
         before=before, done=done, cpu=active, mode=mode, setting=setting,
         thread=threading.get_native_id(), calls=codec.calls, hits=codec.hits,
         convert_ns=codec.elapsed, matched=matched, error=error)
    return error
