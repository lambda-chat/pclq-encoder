#!/bin/sh
set -eu
cd "$(dirname "$0")"
rev=4069692aee320c4e007b87b5269e4024f279851b
if [ ! -d vendor/kumiko ]; then
    git clone --no-checkout https://github.com/Altena-Works/kumiko-runtime.git vendor/kumiko
    git -C vendor/kumiko checkout --detach "$rev"
fi
if [ "$(git -C vendor/kumiko rev-parse HEAD)" != "$rev" ] || [ -n "$(git -C vendor/kumiko status --porcelain)" ]; then
    echo "Expected clean Kumiko checkout at $rev" >&2
    exit 1
fi
if [ ! -d .venv ]; then
    uv venv --python 3.12
fi
uv pip install --python .venv/bin/python -r requirements.txt
make -B
