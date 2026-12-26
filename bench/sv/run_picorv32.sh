#!/usr/bin/env bash
# All backends read the same picorv32_prog.hex. MEM_LAT controls extra wait cycles.
# Usage: bench/sv/run_picorv32.sh [CYCLES]   (default 5,000,000)
set -euo pipefail
cd "$(dirname "$0")"
CYCLES="${1:-5000000}"

expected=""
run_and_check() {
  local output reads
  output=$("$@")
  printf '%s\n' "$output"
  if [[ ! $output =~ ([0-9]+)\ mem\ reads ]]; then
    echo "Missing memory read count from $1" >&2
    exit 1
  fi
  reads=${BASH_REMATCH[1]}
  if [[ -n $expected && $reads != "$expected" ]]; then
    echo "Memory read count mismatch, expected $expected and got $reads" >&2
    exit 1
  fi
  expected=$reads
}

root=$(cd ../.. && pwd)
for example in picorv32_bench picorv32_aot; do
  echo "== RRTL $example =="
  run_and_check cargo run --locked --release --quiet --manifest-path "$root/Cargo.toml" \
    --features "jit aot" -p rrtl-sim-ir --example "$example" -- "$CYCLES"
done

build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT
echo
echo "== Verilator (5.x) =="
# -O3 / --x-assign 0 to match RRTL's 2-state semantics; -Wno-* to silence the
# core's UNOPTFLAT/WIDTH style warnings (picorv32 is intentionally written that way).
# -j 2 (not -j 0=all-cores): the generated picorv32 C++ compiled at -O3 by many
# parallel g++ processes OOMs on memory-constrained machines; 2 jobs is safe.
verilator --cc --exe --build -j 2 -O3 \
  --x-assign 0 --x-initial 0 \
  -Wno-fatal -Wno-WIDTH -Wno-UNOPTFLAT -Wno-CASEINCOMPLETE -Wno-UNUSED -Wno-PINMISSING \
  --top-module picorv32 \
  -CFLAGS "-O3" \
  --Mdir "$build" "$PWD/picorv32.v" "$PWD/picorv32_tb.cpp" >/dev/null
run_and_check "$build/Vpicorv32" "$CYCLES" picorv32_prog.hex
