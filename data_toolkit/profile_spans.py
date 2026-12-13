"""Optional hierarchical CPU/wall spans, separate from non-overlapping timers.

No CUDA synchronization or numerical work is introduced. Inclusive nested times
must never be summed. Linux I/O counters describe process activity, not disk wait.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
import json
import os
from pathlib import Path
import resource
import time
import uuid

_current = ContextVar("curation_profile", default=None)


class Profile:
    def __init__(self, path, identity, coarse=None):
        self.path, self.identity, self.coarse = Path(path), identity, coarse
        self.stack = []
        self.sequence = 0
        self.run_id = uuid.uuid4().hex
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = None

    @contextmanager
    def activate(self):
        token = _current.set(self)
        try:
            with self.path.open("a", buffering=65536) as self.stream:
                yield self
        finally:
            self.stream = None
            _current.reset(token)

    @contextmanager
    def span(self, name, **metadata):
        self.sequence += 1
        span_id = f"{self.run_id}:{self.sequence}"
        parent_id = self.stack[-1] if self.stack else None
        self.stack.append(span_id)
        started, cpu = time.perf_counter_ns(), time.process_time_ns()
        usage = resource.getrusage(resource.RUSAGE_SELF)
        status = "pass"
        detail = dict(metadata)
        try:
            yield detail
        except BaseException:
            status = "error"
            raise
        finally:
            ended, cpu_end = time.perf_counter_ns(), time.process_time_ns()
            final = resource.getrusage(resource.RUSAGE_SELF)
            self.stack.pop()
            row = dict(schema="hierarchical-profile-v1", identity=self.identity, span_id=span_id,
                       parent_id=parent_id, name=name, pid=os.getpid(), start_ns=started,
                       end_ns=ended, inclusive_seconds=(ended-started)/1e9,
                       cpu_seconds=(cpu_end-cpu)/1e9, max_rss_kib=final.ru_maxrss,
                       minor_faults=final.ru_minflt-usage.ru_minflt, major_faults=final.ru_majflt-usage.ru_majflt,
                       input_blocks=final.ru_inblock-usage.ru_inblock, output_blocks=final.ru_oublock-usage.ru_oublock,
                       status=status, metadata=detail)
            self.stream.write(json.dumps(row, sort_keys=True) + "\n")
            if parent_id is None:
                self.stream.flush()


@contextmanager
def span(name, **metadata):
    profile = _current.get()
    if profile is None:
        yield metadata
    else:
        with profile.span(name, **metadata) as detail:
            yield detail


def profiled(name):
    def decorate(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            if _current.get() is None:
                return fn(*args, **kwargs)
            with span(name) as detail:
                if args and isinstance(args[0], (str, Path)):
                    detail["input_path"] = str(args[0])
                result = fn(*args, **kwargs)
                if isinstance(result, dict) and "source_sha256" in result:
                    detail["source_sha256"] = result["source_sha256"]
                return result
        return wrapper
    return decorate


def read_bytes(path):
    with span("file.read_bytes", path=str(path), kind="logical file reads, not physical disk I/O") as event:
        data = Path(path).read_bytes()
        event.update(read_calls=1, bytes=len(data))
        return data


@contextmanager
def wait_span(name):
    """Pause the active coarse execution timer while acquiring a resource lease."""
    profile = _current.get()
    rec = profile.coarse if profile else None
    prior = rec.active[0] if rec and rec.active else None
    if rec:
        rec.boundary(name)
    try:
        with span(name, kind="permit_wait"):
            yield
    finally:
        if rec:
            rec.boundary(prior)
