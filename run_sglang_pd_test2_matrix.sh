#!/usr/bin/env bash

set -euo pipefail

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
venv_path="${VENV_PATH:-$root_dir/devbali-sglang-venv}"
env_file="${ENV_FILE:-$root_dir/.env.dev}"

prefill_ip="${PREFILL_IP:-216.128.145.174}"
decode_ip="${DECODE_IP:-207.148.13.217}"
router_ip="${ROUTER_IP:-216.128.145.174}"

if [[ -f "$env_file" ]]; then
  # shellcheck disable=SC1090
  source "$env_file"
fi

if [[ -f "$venv_path/bin/activate" ]]; then
  # shellcheck disable=SC1090
  source "$venv_path/bin/activate"
fi

run_one() {
  local transport="$1"
  local csv_name="$2"
  echo "Running transport=$transport csv=$csv_name"
  SGLANG_PD_LATENCY_CSV="$csv_name" \
    "$venv_path/bin/python" "$root_dir/sglang_pd_test2.py" \
      --prefill-ip "$prefill_ip" \
      --decode-ip "$decode_ip" \
      --router-ip "$router_ip" \
      --transport "$transport"
}

rm sglang_pd_latency.*.csv || true
run_one "uccl-rdma" "sglang_pd_latency.uccl_rdma.csv"
run_one "mooncake-rdma" "sglang_pd_latency.mooncake_rdma.csv"
run_one "mooncake-tcp" "sglang_pd_latency.mooncake_tcp.csv"
python plot_sglang_pd_latency.py \
  sglang_pd_latency.uccl_rdma.csv \
  sglang_pd_latency.mooncake_rdma.csv \
  sglang_pd_latency.mooncake_tcp.csv \
  --labels uccl-rdma mooncake-rdma mooncake-tcp
echo "Done."
