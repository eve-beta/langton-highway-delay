"""Minimal OpenCL binding through ctypes (driver-provided OpenCL.dll only)."""
import ctypes as C, numpy as np
cl = C.WinDLL("OpenCL.dll")
P = C.c_void_p; U = C.c_uint32; SZ = C.c_size_t; L = C.c_uint64
for name, res, args in [
    ("clGetPlatformIDs", C.c_int32, [U, P, P]), ("clGetPlatformInfo", C.c_int32, [P, U, SZ, P, P]),
    ("clGetDeviceIDs", C.c_int32, [P, L, U, P, P]), ("clGetDeviceInfo", C.c_int32, [P, U, SZ, P, P]),
    ("clCreateContext", P, [P, U, P, P, P, P]), ("clCreateCommandQueue", P, [P, P, L, P]),
    ("clCreateProgramWithSource", P, [P, U, P, P, P]), ("clBuildProgram", C.c_int32, [P, U, P, C.c_char_p, P, P]),
    ("clGetProgramBuildInfo", C.c_int32, [P, P, U, SZ, P, P]), ("clCreateKernel", P, [P, C.c_char_p, P]),
    ("clSetKernelArg", C.c_int32, [P, U, SZ, P]), ("clCreateBuffer", P, [P, L, SZ, P, P]),
    ("clEnqueueNDRangeKernel", C.c_int32, [P, P, U, P, P, P, U, P, P]),
    ("clEnqueueReadBuffer", C.c_int32, [P, P, U, SZ, SZ, P, U, P, P]),
    ("clEnqueueWriteBuffer", C.c_int32, [P, P, U, SZ, SZ, P, U, P, P]), ("clFinish", C.c_int32, [P]),
    ("clReleaseMemObject", C.c_int32, [P]), ("clFlush", C.c_int32, [P]),
]:
    f = getattr(cl, name); f.restype = res; f.argtypes = args

def info(fn, obj, key, kind=str):
    n = SZ(); fn(obj, key, 0, None, C.byref(n)); b = C.create_string_buffer(n.value); fn(obj, key, n.value, b, None)
    return b.value.decode(errors="replace") if kind is str else int.from_bytes(b.raw[:n.value], "little")

def devices():
    n = U(); cl.clGetPlatformIDs(0, None, C.byref(n)); ps = (P * n.value)(); cl.clGetPlatformIDs(n, ps, None); out = []
    for p in ps:
        m = U()
        if cl.clGetDeviceIDs(p, 0xFFFFFFFF, 0, None, C.byref(m)): continue
        ds = (P * m.value)(); cl.clGetDeviceIDs(p, 0xFFFFFFFF, m, ds, None)
        out += [(info(cl.clGetPlatformInfo, p, 0x0902), info(cl.clGetDeviceInfo, d, 0x102B), d) for d in ds]
    return out

class Gpu:
    def __init__(self, match="NVIDIA"):
        self.name, self.dev = next((n, d) for p, n, d in devices() if match in p or match in n)
        d = (P * 1)(self.dev); e = C.c_int32()
        self.ctx = cl.clCreateContext(None, 1, d, None, None, C.byref(e)); assert e.value == 0, e.value
        self.q = cl.clCreateCommandQueue(self.ctx, self.dev, 0, C.byref(e)); assert e.value == 0, e.value
    def build(self, src, opts=""):
        s = src.encode(); a = (C.c_char_p * 1)(s); e = C.c_int32()
        p = cl.clCreateProgramWithSource(self.ctx, 1, a, None, C.byref(e)); assert e.value == 0
        r = cl.clBuildProgram(p, 0, None, opts.encode(), None, None)
        log = info(lambda o, k, n, b, m: cl.clGetProgramBuildInfo(o, self.dev, k, n, b, m), p, 0x1183)
        if r: raise RuntimeError(f"build {r}\n{log[:6000]}")
        self.log = log; return p
    def kernel(self, prog, name):
        e = C.c_int32(); k = cl.clCreateKernel(prog, name.encode(), C.byref(e)); assert e.value == 0, e.value; return k
    def buf(self, arr=None, size=None, flags=1):
        e = C.c_int32()
        b = cl.clCreateBuffer(self.ctx, flags, arr.nbytes if arr is not None else size, None, C.byref(e)); assert e.value == 0, e.value
        if arr is not None: self.write(b, arr)
        return b
    def write(self, b, arr):
        arr = np.ascontiguousarray(arr); r = cl.clEnqueueWriteBuffer(self.q, b, 1, 0, arr.nbytes, arr.ctypes.data_as(P), 0, None, None); assert r == 0, r
    def read(self, b, arr):
        r = cl.clEnqueueReadBuffer(self.q, b, 1, 0, arr.nbytes, arr.ctypes.data_as(P), 0, None, None); assert r == 0, r; return arr
    def args(self, k, *a):
        for i, v in enumerate(a):
            if isinstance(v, tuple): r = cl.clSetKernelArg(k, i, v[0], None)         # local memory: (bytes,)
            elif isinstance(v, np.generic): r = cl.clSetKernelArg(k, i, v.nbytes, v.tobytes())
            else: h = P(v); r = cl.clSetKernelArg(k, i, C.sizeof(P), C.byref(h))
            assert r == 0, (i, r)
    def run(self, k, g, l=None):
        G = (SZ * 1)(g); Lc = (SZ * 1)(l) if l else None
        r = cl.clEnqueueNDRangeKernel(self.q, k, 1, None, G, Lc, 0, None, None); assert r == 0, r
        r = cl.clFinish(self.q); assert r == 0, r

if __name__ == "__main__":
    for p, n, d in devices():
        g = lambda k: info(cl.clGetDeviceInfo, d, k, int)
        print(p, "|", n, "| units", g(0x1002), "| MHz", g(0x100C), "| local KB", g(0x1023) // 1024, "| global MB", g(0x101F) // 2**20, "| max wg", g(0x1004))
