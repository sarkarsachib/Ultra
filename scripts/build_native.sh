#!/bin/sh
# Build the native cores used by ultra/native.
#
# The C++ core is the one that always exists: one source file, a C++17 compiler,
# no third-party libraries. The Rust core is preferred when a toolchain is
# present because its byte search is SIMD (memchr) and it is the faster of the
# two on large buffers. Either one is optional: with neither, ultra/native
# falls back to the pure-Python reference and every tool still works.
#
# Usage: scripts/build_native.sh [--cpp-only]
set -eu

root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
out="$root/ultra/native/build"
mkdir -p "$out"

CXX=${CXX:-g++}
CXXFLAGS=${CXXFLAGS:--std=c++17 -O3 -fPIC -shared -fvisibility=hidden -Wall -Wextra}

# The library name carries the backend so both can sit in build/ at once; the
# loader picks one by capability and preference.
suffix=so
case "$(uname -s)" in
    Darwin) suffix=dylib ;;
esac

echo "==> C++ core ($CXX)"
# shellcheck disable=SC2086  # CXXFLAGS is intentionally word-split
$CXX $CXXFLAGS -o "$out/libuu_core_cpp.$suffix" "$root/ultra/native/cpp/uu_core.cpp"
echo "    $out/libuu_core_cpp.$suffix"

if [ "${1:-}" = "--cpp-only" ]; then
    echo "==> skipping Rust (--cpp-only)"
    exit 0
fi

# rustup installs to ~/.cargo/bin without touching PATH in a fresh shell, so
# look there too instead of reporting "no cargo" on a host that has one.
CARGO=$(command -v cargo 2>/dev/null || true)
if [ -z "$CARGO" ] && [ -x "${HOME:-/nonexistent}/.cargo/bin/cargo" ]; then
    CARGO="$HOME/.cargo/bin/cargo"
fi

if [ -n "$CARGO" ]; then
    echo "==> Rust core ($CARGO)"
    (cd "$root/ultra/native/rust" && "$CARGO" build --release --quiet)
    cp "$root/ultra/native/rust/target/release/libuu_core.$suffix" \
       "$out/libuu_core_rust.$suffix"
    echo "    $out/libuu_core_rust.$suffix"
else
    echo "==> no cargo on PATH; skipping the Rust core (C++ still works)"
fi

echo
echo "Verify with:"
echo "    PYTHONPATH=. python3 -c 'from ultra import native; print(native.status())'"
