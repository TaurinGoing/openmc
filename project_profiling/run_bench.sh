#!/usr/bin/env bash
# Usage: ./run_bench.sh [a_eV b_per_eV]
set -euo pipefail
for m in default boosted_maxwellian mcnp_rejection optimum_rejection shifted_normal; do
  OPENMC_WATT_METHOD=$m ./watt_bench "$@"
done