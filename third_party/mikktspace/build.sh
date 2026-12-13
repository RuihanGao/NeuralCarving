#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source_sha=$(cat mikktspace.c mikktspace.h mikk_wrapper.c | sha256sum | cut -d ' ' -f 1)
case "$(uname -s)" in
  Darwin) out=libmikktspace_wrapper.dylib; flags=(-dynamiclib) ;;
  *) out=libmikktspace_wrapper.so; flags=(-fPIC -shared) ;;
esac
cc -O3 "${flags[@]}" "-DINHERITED_UV_MIKK_SHA256=\"$source_sha\"" mikktspace.c mikk_wrapper.c -o "$out" -lm
echo "built $(pwd)/$out ($source_sha)"
