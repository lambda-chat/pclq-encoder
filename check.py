"""Kumiko C++ archive decoder for locally produced packets only."""

from pclq import ROOT, N, T
import ctypes as ct
import numpy as np

lib = ct.CDLL(str(ROOT / "oracle.so"))
ptr = ct.c_void_p
lib.planes.argtypes = [ptr] * 4
lib.stream.argtypes = [ptr, ct.c_int, ct.c_int] + [ptr] * 6 + [ct.c_int, ptr]
lib.planes.restype = lib.stream.restype = None


def decode(packet, scale):
    p = np.ascontiguousarray(packet, dtype="u1").reshape(8192)
    words = np.empty(1024, "u4")
    lib.planes(
        p.ctypes.data,
        T["info_mask_br"].ctypes.data,
        T["dither_br"].ctypes.data,
        words.ctypes.data,
    )
    a, b = np.unpackbits(words.view("u1"), bitorder="little").reshape(2, N)
    q = np.empty(N, "i4")
    for s in range(2):
        idx = (a ^ b) == s
        spec = np.array(T[f"sp{s}"], dtype="i4")
        c = T[f"can{s}"]
        out = np.empty(idx.sum(), "i1")
        lib.stream(
            p.ctypes.data,
            s,
            len(out),
            spec.ctypes.data,
            *(
                c[k].ctypes.data
                for k in (
                    "fast_lut",
                    "first_code",
                    "first_idx",
                    "count_len",
                    "sorted_syms",
                )
            ),
            c["max_len"],
            out.ctypes.data,
        )
        q[idx] = out
    return (
        np.where(b, -1, 1)
        * (8 * q + 2 * (a ^ b) + 1)
        * (0.5 * float(T["delta_list"][p[0]]) * float(scale))
    )
