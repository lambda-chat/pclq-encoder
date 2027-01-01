import sys
import numpy as np
from projection import torch, pm, rt, KRT


def restore(path):
    pd = torch.load(path, weights_only=True)
    rp = rt.transcode_proj_to_pclq_rt(pd, verify=True, tables_dir=KRT / "tables")
    z = torch.from_numpy(rt.decode_pclq_rt_to_f32_cpu(rp).T.copy())
    k = z.shape[0]
    s = pm.make_s2_signs(k, pd["seed"], z.device)
    _, inv = pm.make_stride_perm(k, z.device)
    return (
        pm.apply_ql_2pass_T(z, s, inv).T * pd["su"].float() * pd["sv"].float()[:, None]
    )


if __name__ == "__main__":
    np.save(sys.argv[2], restore(sys.argv[1]).numpy())
