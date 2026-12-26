#!/bin/sh
# Build the CCA1 _enclosure Python extension. Put its output directory on PYTHONPATH.
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
out="$root/.venv/lib"
for arg in "$@"; do
    case "$arg" in
        --core) ;;
        *) out="$arg" ;;
    esac
done
py=${PY:-python3}
mkdir -p "$out"
out=$(cd "$out" && pwd)
includes=$("$py" -c 'import sysconfig; print(sysconfig.get_path("include"))')
binding=$("$py" -c 'import importlib.util as u, pathlib; print(pathlib.Path((u.find_spec("pybind11") or u.find_spec("torch")).origin).parent / "include")')
suffix=$("$py" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
link="-shared"
if [ "$(uname)" = Darwin ]; then link="-bundle -undefined dynamic_lookup"; fi
build=$(mktemp -d)
trap 'rm -rf -- "$build"' EXIT
${CXX:-c++} -std=c++20 -O3 ${CCC_CPU_FLAGS:-} -fPIC -fvisibility=hidden $link \
    -I"$binding" -I"$includes" "$root/src/data/enclosure_module.cc" -o "$build/_enclosure$suffix"
mv "$build/_enclosure$suffix" "$out/_enclosure$suffix"
