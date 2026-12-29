#!/bin/bash
# Upstream tests at four commits; per-test timeout; first as they are, then with OSQP in place of GUROBI.
out="${OUT_DIR:-/out}/upstream_tests"; mkdir -p "$out"
versions="${VERSIONS:-head mar22 dec21 sep21}"
for v in $versions; do
  for mode in asis osqp; do
    [ "$mode" = osqp ] && [ "$v" != sep21 ] && continue
    work="$(mktemp -d)"; cp -r "/opt/core_$v/." "$work"; cd "$work" || exit 1
    plug=(); [ "$mode" = osqp ] && plug=(-p gurobi_to_osqp)
    export PYTHONPATH="$work:/opt/demo"
    if [ "$mode" = osqp ] && [ -f "$OUT_DIR/pendulum_mpc_data.npz" ]; then
      # the authors' test loads this file, which is not in the repository
      python - <<'PY'
import os
import numpy as np
d = np.load(os.path.join(os.environ["OUT_DIR"], "pendulum_mpc_data.npz"))
os.makedirs("tests/data/test_gp_mpc/pendulum", exist_ok=True)
np.save("tests/data/test_gp_mpc/pendulum/xs.npy", d["xs"])
np.save("tests/data/test_gp_mpc/pendulum/us.npy", d["us"])
PY
    fi
    log="$out/$v-$mode.txt"
    timeout 900 python -m pytest tests --ignore=tests/test_gp_mpc.py -n 2 --timeout "${T:-150}" -q --tb=line -rA "${plug[@]}" > "$log" 2>&1
    timeout 600 python -m pytest tests/test_gp_mpc.py -n 2 --timeout "${T:-150}" -q --tb=line -rA "${plug[@]}" >> "$log" 2>&1
    echo "== $v $mode"; grep -aE "^(PASSED|FAILED|ERROR|SKIPPED) " "$log" | cut -c1-170 | sort | uniq
    grep -aE "^[0-9]+ .*in [0-9.]+s|^=+ .*in [0-9.]+s" "$log"
  done
done
