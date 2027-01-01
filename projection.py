"""Generate a single Kumiko archive projection from a dense matrix or Glimmer QAT weights."""

from assets import INDEX, HASHES, checked
import argparse
import json
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from pclq import encode, ROOT, KRT
import pclq_math as pm
import pclq_rt_format as rt

os.environ["PCLQ_RT_CPU_LIB"] = str(ROOT / "libpclq_rt_cpu.so")


def load_glimmer(base, name):
    from safetensors import safe_open

    index = json.loads(checked(base / INDEX, HASHES[INDEX]).read_text())["weight_map"]
    files = {}

    def get(suffix):
        key = name + ".weight_" + suffix
        shard = index[key]
        if shard not in files:
            files[shard] = checked(base / shard, HASHES[shard])
        with safe_open(files[shard], framework="pt") as f:
            return f.get_tensor(key)

    p = get("packed")
    q = torch.stack((p & 15, p >> 4), -1).reshape(len(p), -1, 256).float()
    w = (q + get("offset").float()[..., None]) * get("scale").float()[..., None]
    return w.flatten(1).bfloat16().float()


def compress(w, width=16, jobs=3, seed=42):
    n, k = w.shape
    if n % 128 or k % 128 or min(n, k) == 0:
        raise ValueError("both dimensions must be positive multiples of 128")
    x, su, sv = pm.sinkhorn_1d(w.T.contiguous())
    signs = pm.make_s2_signs(k, seed, w.device)
    perm, _ = pm.make_stride_perm(k, w.device)
    rot = pm.apply_ql_2pass(x, signs, perm)
    tiles = (
        rot.reshape(k // 128, 128, n // 128, 128)
        .transpose(1, 2)
        .reshape(-1, 16384)
        .numpy()
    )
    with ThreadPoolExecutor(jobs) as pool:
        packets, rms, recon = zip(*pool.map(lambda tile: encode(tile, width), tiles))
    pd = dict(
        format="pclq_n16k_prefix_v1",
        rate=4.0,
        shape=[n, k],
        blk_k=128,
        blk_n=128,
        seed=seed,
        su=su.half(),
        sv=sv.half(),
        pkt=torch.from_numpy(np.stack(packets)),
        tile_rms=torch.from_numpy(np.array(rms)),
    )
    ref = (
        np.stack(recon)
        .reshape(k // 128, n // 128, 128, 128)
        .transpose(0, 2, 1, 3)
        .reshape(k, n)
        .T
    )
    return pd, ref


def verify(pd, ref, w):
    rp = rt.transcode_proj_to_pclq_rt(pd, verify=True, tables_dir=KRT / "tables")
    decoded = rt.decode_pclq_rt_to_f32_cpu(rp)
    np.testing.assert_allclose(decoded, ref, rtol=2e-7, atol=0)
    k = w.shape[1]
    s = pm.make_s2_signs(k, pd["seed"], w.device)
    perm, inv = pm.make_stride_perm(k, w.device)
    restored = pm.apply_ql_2pass_T(torch.from_numpy(decoded.T.copy()), s, inv).T
    restored = restored * pd["su"].float() * pd["sv"].float()[:, None]
    a = torch.randn(16, k, generator=torch.Generator().manual_seed(123))
    y = pm.apply_ql_2pass(
        (a * pd["su"].float()).T.contiguous(), s, perm
    ).T @ torch.from_numpy(decoded.T)
    y *= pd["sv"].float()
    torch.testing.assert_close(
        y, a @ restored.T, atol=2e-5 * float(w.norm()), rtol=1e-4
    )
    return dict(
        shape=list(w.shape),
        packets=len(pd["pkt"]),
        archive_rt_max_diff=rp["verify_max_diff"],
        encoder_max_diff=float(abs(decoded - ref).max()),
        weight_relative_rmse=float((restored - w).norm() / w.norm()),
        output_relative_rmse=float((y - a @ w.T).norm() / (a @ w.T).norm()),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "source", type=Path, help="Glimmer QAT directory or dense [N,K] .npy"
    )
    ap.add_argument("output", type=Path)
    ap.add_argument("--name", default="model.language_model.layers.0.self_attn.k_proj")
    ap.add_argument("--width", default=16, type=int)
    ap.add_argument("--jobs", default=3, type=int)
    args = ap.parse_args()
    w = (
        load_glimmer(args.source, args.name)
        if args.source.is_dir()
        else torch.from_numpy(np.load(args.source)).float()
    )
    pd, ref = compress(w, args.width, args.jobs)
    with args.output.open("xb") as f:
        torch.save(pd, f)
    loaded = torch.load(args.output, weights_only=True)
    print(json.dumps(verify(loaded, ref, w), indent=2))
