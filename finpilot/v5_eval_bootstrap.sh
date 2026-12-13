#!/usr/bin/env bash
set -euo pipefail

archive=$1
digest=$2
shift 2
stage=$(mktemp -d /tmp/b40-kit.XXXXXX)
trap 'rm -rf "$stage"' EXIT
cp "$archive" "$stage/kit.tar.gz"
printf '%s  %s\n' "$digest" "$stage/kit.tar.gz" | sha256sum -c -
tar -xzf "$stage/kit.tar.gz" -C "$stage"
if [[ "$1" != smoke ]]; then
    test -s /mini/config.json
    test -s /mini/model.safetensors.index.json
    df -h /tmp
    mkdir /tmp/mini-local
    cp -r /mini/. /tmp/mini-local/
fi
bash "$stage/worker.sh" "$stage" "$@"
