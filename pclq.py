"""4 bpw PCLQ reference encoder, archive order [K,N]."""

from assets import TABLE, TABLE_SHA, checked
import ctypes as ct
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
KRT = ROOT / "vendor/kumiko"
sys.path.insert(0, str(KRT / "krt"))
import pclq_tables

T = pclq_tables.load_pclq_n16k_table(checked(TABLE, TABLE_SHA))
N = 16384
START = 8 + T["k0"] + T["k1"]
MASK, FROZEN = [
    np.unpackbits(T[k].view("u1"), bitorder="little").reshape(2, N)
    for k in ("info_mask_br", "dither_br")
]
REV = pclq_tables._bitrev14_table()
SEARCH = ct.CDLL(str(ROOT / "scl.so")).search_plane
SEARCH.argtypes = [ct.c_void_p] * 3 + [ct.c_int, ct.c_void_p]
SEARCH.restype = None
BITS = np.unpackbits(np.arange(256, dtype="u1")[:, None], axis=1)


def polar(x):
    u = x.copy()
    for j in range(14):
        h = 1 << j
        a = u.reshape(-1, 2 * h)
        a[:, :h] ^= a[:, h:]
    return u


def plane(z, stage, sigma, width):
    # Marginalise over all nearby lattice translates, conditioned on earlier bits.
    period = 2 << stage
    r = z % period

    def mass(bit):
        return sum(
            np.exp(-0.5 * ((r - period * (i + bit / 2)) / sigma) ** 2)
            for i in range(-2, 4)
        )

    x = np.ascontiguousarray(np.log(mass(0) / mass(1)), dtype="f4")
    mask, frozen = MASK[stage, REV].copy(), FROZEN[stage, REV].copy()
    b = np.empty(N, "u1")
    SEARCH(x.ctypes.data, mask.ctypes.data, frozen.ctypes.data, width, b.ctypes.data)
    return b


def group(q, s, d):
    # G2: first index is least significant, index 18 escapes to signed byte.
    if len(q) % 2:
        q = np.pad(q, (0, 1))
    idx = np.where((q >= -9) & (q <= 8), q + 9, 18).reshape(-1, 2)
    sym = idx[:, 0] + 19 * idx[:, 1]
    key = sym + 361 * d
    size = T[f"lens{s}"][key].astype(int)
    esc = idx == 18
    return size.sum() + 8 * esc.sum(), size, T[f"can{s}"]["codes"][key], esc, q


def write(g):
    total, size, code, esc, q = g
    out = np.empty(total, "u1")
    starts = np.cumsum(size + 8 * esc.sum(axis=1)) - size - 8 * esc.sum(axis=1)
    rows, shift = np.nonzero(np.arange(18) < size[:, None])
    out[starts[rows] + size[rows] - 1 - shift] = (code[rows] >> shift) & 1
    rows, cols = np.nonzero(esc)
    pos = starts[rows] + size[rows] + 8 * cols * esc[rows, 0]
    out[pos[:, None] + np.arange(8)] = BITS[q[2 * rows + cols] & 255]
    return out


def candidate(x, d, width):
    delta = float(T["delta_list"][d])
    z = x / delta - 0.5
    sigma = 0.0625 / delta
    a = plane(z, 0, sigma, width)
    b = plane(z - a, 1, sigma, width)
    q = np.rint((z - a - 2 * b) / 4).astype("i4")
    folded = np.where(b, -q - 1, q)
    if folded.min() < -128 or folded.max() > 127:
        return 65536, None
    streams = [group(folded[(a ^ b) == s], s, d) for s in range(2)]
    excess = sum(g[0] for g in streams) + START - 65536
    if excess > 0:
        return excess, None
    u = polar(np.stack((a, b)))
    info = MASK.astype(bool)
    assert np.array_equal(u[~info], FROZEN[~info])
    buf = np.zeros(65536, "u1")
    buf[8:START] = u[info]
    f, r = map(write, streams)
    buf[START : START + len(f)] = f
    buf[::-1][: len(r)] = r
    packet = np.packbits(buf, bitorder="little")
    packet[0] = d
    return excess, (packet, (4 * q + a + 2 * b + 0.5) * delta)


def encode(weights, width=8):
    x = np.asarray(weights, dtype="f8").reshape(-1)
    if (
        x.size != N
        or not np.isfinite(x).all()
        or not isinstance(width, int)
        or not 1 <= width <= 64
    ):
        raise ValueError("expected 16384 finite values and width 1..64")
    # At the largest step the signed escape byte must cover the peak.
    # Leave margin for coset selection and FP16 rounding.
    rms = max(np.sqrt(np.mean(x * x)), np.max(np.abs(x)) / 54)
    if rms > 65504 or (0 < rms < 2**-24):
        raise ValueError("RMS outside FP16 range")
    scale = np.float16(rms)
    if not rms:
        x = np.random.default_rng(0).standard_normal(N)
    else:
        x = x / float(scale)
    d = T["di_warm"]
    low, high = -1, 256
    best = None
    while low + 1 < high:
        excess, result = candidate(x, d, width)
        if result is None:
            low = d
        else:
            high = d
            if best is None or np.mean((x - result[1]) ** 2) < np.mean(
                (x - best[1]) ** 2
            ):
                best = result
        jump = int(round(excess * np.log(2) * T["inv_log_step"] / N))
        d = min(high - 1, max(low + 1, d + jump))
    if best is None:
        raise ValueError("no feasible packet")
    return best[0], scale, best[1] * float(scale)
