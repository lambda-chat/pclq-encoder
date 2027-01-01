import json
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from pclq import encode, N
from check import decode


def test(x):
    p, s, y = encode(x, 16)
    assert p.nbytes == 8192 and s.nbytes == 2
    np.testing.assert_array_equal(decode(p, s), y)
    return np.sum((x - y) ** 2), np.sum(x * x)


if __name__ == "__main__":
    results = []
    with ThreadPoolExecutor(3) as pool:
        for seed in (0, 1, 2):
            blocks = np.random.default_rng(seed).standard_normal((16, N))
            results.extend(pool.map(test, blocks))
    err, power = np.sum(results, axis=0)
    gap = 10 * np.log10(256 * err / power)
    assert gap < 0.5
    print(
        json.dumps(
            dict(
                seeds=[0, 1, 2],
                width=16,
                blocks=len(results),
                weights=len(results) * N,
                mse=err / (N * len(results)),
                gap_packet_db=gap,
                gap_with_rms_db=gap + 20 * np.log10(2) * 16 / N,
                decoder_max_diff=0,
            ),
            indent=2,
        )
    )
