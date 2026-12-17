#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
python -I -B -c "import sys; assert sys.platform=='linux' and sys.version_info[:2]==(3,11)"
case "$(uname -m)" in
  x86_64)
    python -I -B -m pip install --require-hashes --only-binary=:all: -r ci/linux-x64.txt
    ;;
  aarch64)
    python -I -B -m pip install --require-hashes --only-binary=:all: --no-deps -r ci/linux-arm64.txt
    # numcodecs 0.15.2 has no CPython 3.11 manylinux wheel for aarch64.
    CFLAGS="-O1 -g0" CXXFLAGS="-O1 -g0" python -I -B -m pip install --require-hashes \
      --no-build-isolation --no-deps --no-binary=numcodecs -r ci/numcodecs-source.txt
    ;;
  *) echo 'Expected glibc Linux x86_64 or aarch64' >&2; exit 2 ;;
esac
python -I -B -m pip check
