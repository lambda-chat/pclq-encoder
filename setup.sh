#!/bin/sh
set -eu
cd "$(dirname "$0")"
test -s mise.lock && test -s uv.lock || { echo "Missing lockfile" >&2; exit 1; }
mise install --locked python uv
python=$(mise which python)
uv=$(mise which uv)
rev=4069692aee320c4e007b87b5269e4024f279851b
if [ ! -d vendor/kumiko ]; then
    git clone --no-checkout https://github.com/Altena-Works/kumiko-runtime.git vendor/kumiko
    git -C vendor/kumiko checkout --detach "$rev"
fi
if [ "$(git -C vendor/kumiko rev-parse HEAD)" != "$rev" ] || [ -n "$(git -C vendor/kumiko status --porcelain)" ]; then
    echo "Expected clean Kumiko checkout at $rev" >&2
    exit 1
fi
"$python" assets.py table
UV_PROJECT_ENVIRONMENT="$PWD/.venv" "$uv" sync --locked --no-build --no-python-downloads --python "$python"
make -B
