"""Pinned external data. No third-party imports needed during bootstrap."""
import hashlib
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path

TABLE = Path(__file__).resolve().parent / "vendor/kumiko/tables/pclq_n16k_4p00b.bin"
TABLE_SHA = "a7e65e5a38ca78474ba2b680160eb4b36574442297e17212cc12a9a2a8a0418d"
MODEL = "meta-models/Muse-Glimmer-1.5-30B-INT4"
REV = "a40eef960bfbb0afd41ced4ba1fc168f46d968bf"
INDEX = "model.safetensors.index.json"
SHARD = "model-00001-of-00004.safetensors"
HASHES = {
    INDEX: "c1dc3841b27efd919ea124e048b4222a1091caa250a2caf1ade50bc515a804c0",
    SHARD: "86f1da0b23f94cb766313474d805bf10638b0e6fe5506bc3a3562404023b84c5",
    "model-00002-of-00004.safetensors": "2c2ada974242d0d6b67197770fcbe385422a58d6cd1aaa1277f98f2827b3d926",
    "model-00003-of-00004.safetensors": "f2e095e0014e501e72918e99f9c3dbd87198326778285f4b4df0ee9c051a0b03",
    "model-00004-of-00004.safetensors": "6508c18bc571cbda27c20d9108741641b9ac0cf4bc180efc1cf032512650acd5",
}


def checked(path, expected):
    with path.open("rb") as f:
        actual = hashlib.file_digest(f, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}: {actual}")
    return path


def fetch(base, name):
    expected = HASHES[name]
    target = base / name
    if target.exists():
        return checked(target, expected)
    base.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/{MODEL}/resolve/{REV}/{name}"
    with tempfile.TemporaryDirectory(dir=base) as folder:
        tmp = Path(folder) / name
        with urllib.request.urlopen(url, timeout=120) as src, tmp.open("xb") as dst:
            shutil.copyfileobj(src, dst, 1024 * 1024)
        checked(tmp, expected)
        target.hardlink_to(tmp)
    return target


if __name__ == "__main__":
    if sys.argv[1:] == ["table"]:
        print(checked(TABLE, TABLE_SHA).name, "OK")
    elif sys.argv[1:] == ["glimmer"]:
        for filename in (INDEX, SHARD):
            print(fetch(Path("models/glimmer"), filename).name, "OK")
    else:
        sys.exit("usage: assets.py table|glimmer")
