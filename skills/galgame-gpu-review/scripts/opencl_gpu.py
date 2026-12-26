"""Small, synchronous OpenCL 1.2 binding. Only enumerate hardware GPUs on Windows."""
import ctypes as c
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter as clock
import numpy as np

P, I, U, Z, Q = c.c_void_p, c.c_int32, c.c_uint32, c.c_size_t, c.c_uint64
MiB = 1024 ** 2
SOURCE = Path(__file__).with_name("pixels.cl").read_bytes()


def check(code):
    if code:
        raise RuntimeError(f"OpenCL error {code}")


def api():
    lib = c.WinDLL("OpenCL.dll", winmode=0x800)  # LOAD_LIBRARY_SEARCH_SYSTEM32
    def bind(name, result, *args):
        fn = getattr(lib, "cl" + name)
        fn.argtypes, fn.restype = args, result
        setattr(lib, name, fn)
    bind("GetPlatformIDs", I, U, P, P)
    bind("GetDeviceIDs", I, P, Q, U, P, P)
    bind("GetDeviceInfo", I, P, U, Z, P, P)
    bind("CreateContext", P, P, U, P, P, P, P)
    bind("CreateCommandQueue", P, P, P, Q, P)
    bind("CreateProgramWithSource", P, P, U, P, P, P)
    bind("BuildProgram", I, P, U, P, c.c_char_p, P, P)
    bind("GetProgramBuildInfo", I, P, P, U, Z, P, P)
    bind("CreateKernel", P, P, c.c_char_p, P)
    bind("CreateBuffer", P, P, Q, Z, P, P)
    bind("SetKernelArg", I, P, U, Z, P)
    for op in ("Write", "Read"):
        bind("Enqueue" + op + "Buffer", I, P, P, U, Z, Z, P, U, P, P)
    bind("EnqueueNDRangeKernel", I, P, P, U, P, P, P, U, P, P)
    bind("GetEventProfilingInfo", I, P, U, Z, P, P)
    for name in ("Event", "MemObject", "Kernel", "Program", "Context", "CommandQueue"):
        bind("Release" + name, I, P)
    return lib


def devices(lib):
    count = U()
    check(lib.GetPlatformIDs(0, None, c.byref(count)))
    platforms = (P * count.value)()
    check(lib.GetPlatformIDs(count, platforms, None))
    for platform in platforms:
        err = lib.GetDeviceIDs(platform, 4, 0, None, c.byref(count))
        if err == -1:
            continue
        check(err)
        ids = (P * count.value)()
        check(lib.GetDeviceIDs(platform, 4, count, ids, None))
        for d in ids:
            def query(key, default=None):
                n = Z()
                if lib.GetDeviceInfo(d, key, 0, None, c.byref(n)):
                    return default
                buf = c.create_string_buffer(n.value)
                check(lib.GetDeviceInfo(d, key, n, buf, None))
                return buf.raw
            def string(key):
                return query(key, b"").rstrip(b"\0").decode(errors="replace")
            name = string(0x102B)
            yield d, dict(board=string(0x4038) or name, device=name,
                          driver=string(0x102D), total_bytes=int.from_bytes(query(0x101F), "little"),
                          max_buffer_bytes=int.from_bytes(query(0x1010), "little"))


class _Item(c.Structure):
    _fields_ = [("name", c.c_wchar_p), ("status", U), ("value", c.c_int64)]


class Dedicated:
    """Use total Windows dedicated usage across adapters as a conservative bound."""
    def __init__(self, owner):
        self.pdh = dll = c.WinDLL("pdh.dll", winmode=0x800)
        self.query, self.counter = P(), P()
        if dll.PdhOpenQueryW(None, Z(0), c.byref(self.query)):
            self.query = None
            return
        owner.callback(dll.PdhCloseQuery, self.query)
        path = r"\GPU Adapter Memory(*)\Dedicated Usage"
        if dll.PdhAddEnglishCounterW(self.query, path, Z(0), c.byref(self.counter)):
            self.query = None

    def used(self):
        if not self.query or self.pdh.PdhCollectQueryData(self.query):
            return None
        size, count = U(), U()
        get = self.pdh.PdhGetFormattedCounterArrayW
        get(self.counter, 0x400, c.byref(size), c.byref(count), None)
        if not size.value:
            return None
        data = c.create_string_buffer(size.value)
        if get(self.counter, 0x400, c.byref(size), c.byref(count), data):
            return None
        items = (_Item * count.value).from_buffer(data)
        if not count.value or any(item.status > 1 for item in items):
            return None
        return sum(item.value for item in items)


class GPU(ExitStack):
    def __init__(self, target="9070", *, source=SOURCE, kernel_name=b"compare"):
        super().__init__()
        self.lib = lib = api()
        found = list(devices(lib))
        match = [(d, info) for d, info in found if target.lower() in
                 (info["board"] + " " + info["device"]).lower()]
        if len(match) != 1:
            raise RuntimeError(f"Expected one GPU matching {target!r}, found {[i for _,i in found]}")
        self.device, self.info = match[0]
        self.upload_s = self.kernel_s = self.read_s = 0.0
        self.peak_bytes = self.dispatches = 0
        try:
            self.windows = Dedicated(self)
            self.info["windows_dedicated_before_bytes"] = self.windows.used()
            dev = P(self.device)
            self.ctx = self.make(self, "Context", None, 1, c.byref(dev), None, None)
            self.queue = self.make(self, "CommandQueue", self.ctx, dev, 2)
            src = c.c_char_p(source)
            prog = self.make(self, "ProgramWithSource", self.ctx, 1, c.byref(src), None)
            if lib.BuildProgram(prog, 1, c.byref(dev), b"-cl-std=CL1.2", None, None):
                buf = c.create_string_buffer(65536)
                lib.GetProgramBuildInfo(prog, dev, 0x1183, len(buf), buf, None)
                raise RuntimeError(buf.value.decode(errors="replace"))
            self.kernel = self.make(self, "Kernel", prog, kernel_name)
        except BaseException:
            self.close()
            raise

    def make(self, stack, kind, *args):
        err = I()
        handle = getattr(self.lib, "Create" + kind)(*args, c.byref(err))
        check(err.value)
        release = {"ProgramWithSource": "Program", "Buffer": "MemObject"}.get(kind, kind)
        stack.callback(getattr(self.lib, "Release" + release), handle)
        return handle

    def memory(self):
        free = (Q * 2)()
        if self.lib.GetDeviceInfo(self.device, 0x4039, c.sizeof(free), free, None):
            return None
        value = free[0] * 1024
        return value if value <= self.info["total_bytes"] else None

    def budget(self, limit_mib):
        free = self.memory()
        limit = min(limit_mib * MiB, self.info["max_buffer_bytes"], self.info["total_bytes"] // 2)
        used = self.windows.used()
        if used is None:
            limit = min(limit, 256 * MiB)
        else:
            win_free = self.info["total_bytes"] - used
            free = min(free, win_free) if free is not None else win_free
        if free is None:
            return limit
        return max(0, min(limit, free - 2048 * MiB))

    def write(self, buf, arr):
        t = clock()
        check(self.lib.EnqueueWriteBuffer(self.queue, buf, 1, 0, arr.nbytes, arr.ctypes.data, 0, None, None))
        self.upload_s += clock() - t

    def compute(self, frames, jobs, margin, limit_mib=1024):
        n, h, w, channels = frames.shape
        if (channels != 4 or frames.dtype != np.uint8 or not frames.flags.c_contiguous or
            w > 65535 or w*h > 2**30 or not 0 <= 2*margin < min(h,w)):
            raise ValueError("Invalid RGBA frame buffer or radius")
        if (jobs.dtype != np.int32 or not jobs.flags.c_contiguous or jobs.shape[1:] != (4,) or
            len(jobs) == 0 or jobs[:,:2].min() < 0 or jobs[:,:2].max() >= n or
            jobs[:,2:].min() < -margin or jobs[:,2:].max() > margin):
            raise ValueError("Invalid comparison jobs")
        bands = (h-2*margin + 15)//16
        batch = min(len(jobs), 4096, max(1, 192_000_000//(w*h)))
        result = np.empty(len(jobs), dtype=np.uint64)
        partials = np.empty((batch, bands), dtype=np.uint32)
        cost = frames.nbytes + partials.nbytes + 16*batch
        if cost > self.budget(limit_mib):
            raise MemoryError(f"Batch needs {cost/MiB:.1f} MiB, lower batch size or check GPU headroom")
        self.peak_bytes = max(self.peak_bytes, cost)
        with ExitStack() as stack:
            def buffer(flags, size):
                return P(self.make(stack, "Buffer", self.ctx, flags, size, None))
            pixels = buffer(4, frames.nbytes)
            work = buffer(4, 16 * batch)
            out = buffer(2, partials.nbytes)
            self.write(pixels, frames)
            for i, arg in enumerate((pixels, work, out, I(w), I(h), I(margin))):
                check(self.lib.SetKernelArg(self.kernel, i, c.sizeof(arg), c.byref(arg)))
            for k in range(0, len(jobs), batch):
                chunk = jobs[k:k+batch]
                self.write(work, chunk)
                event = P()
                check(self.lib.EnqueueNDRangeKernel(self.queue, self.kernel, 2, None,
                      (Z*2)(128 * bands, len(chunk)), (Z*2)(128,1), 0, None, c.byref(event)))
                try:
                    dst = partials[:len(chunk)]
                    read = P()
                    check(self.lib.EnqueueReadBuffer(self.queue, out, 1, 0, dst.nbytes,
                                                     dst.ctypes.data, 0, None, c.byref(read)))
                    try:
                        self.kernel_s += self.duration(event)
                        self.read_s += self.duration(read)
                    finally:
                        self.lib.ReleaseEvent(read)
                    self.dispatches += 1
                    result[k:k+len(chunk)] = dst.sum(axis=1, dtype=np.uint64)
                finally:
                    self.lib.ReleaseEvent(event)
        return result

    def duration(self, event):
        t = Q()
        def stamp(k):
            check(self.lib.GetEventProfilingInfo(event, k, 8, c.byref(t), None))
            return t.value
        return (stamp(0x1283) - stamp(0x1282)) * 1e-9

    def stats(self):
        return dict(**self.info, dispatches=self.dispatches, max_buffer_total_bytes=self.peak_bytes,
                    blocking_upload_s=self.upload_s, device_kernel_s=self.kernel_s,
                    device_read_s=self.read_s)
