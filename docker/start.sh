#!/usr/bin/env bash
# Usage examples:
#   ./start.sh --gpus 5 --cpus 88-95
#   ./start.sh --gpus 0,2,4-6 --cpus 0-15,32-39
#   ./start.sh --gpus 2-4 --cpus 88,90,92

set -euo pipefail

SERVICE_NAME="farm"
CONTAINER_NAME="${USER}-farm-container"
COMPOSE_FILE="docker-compose.yaml"

GPU_SPEC=""
CPU_SPEC=""

usage() {
  echo "Usage: $0 --gpus <ids|range> --cpus <ids|range>"
  echo ""
  echo "Examples:"
  echo "  $0 --gpus 5 --cpus 88-95"
  echo "  $0 --gpus 0,2,4-6 --cpus 0-15,32-39"
  echo "  $0 --gpus 2-4 --cpus 88,90,92"
  exit 1
}

# expand GPU ranges like "2-4,6" -> "2,3,4,6"
expand_gpu_spec() {
  local in="$1"
  local out=()
  IFS=',' read -r -a parts <<< "$in"
  for p in "${parts[@]}"; do
    p="${p//[[:space:]]/}"
    [[ -z "$p" ]] && continue
    if [[ "$p" == "all" ]]; then
      echo "all"
      return 0
    fi
    if [[ "$p" == *-* ]]; then
      IFS='-' read -r a b <<< "$p"
      for ((i=a; i<=b; i++)); do out+=("$i"); done
    else
      out+=("$p")
    fi
  done
  local IFS=,
  echo "${out[*]}"
}

while (( "$#" )); do
  case "$1" in
    --gpus) GPU_SPEC="${2:-}"; shift 2 ;;
    --cpus) CPU_SPEC="${2:-}"; shift 2 ;;
    -h|--help) usage ;;
    *) echo "Unknown arg: $1"; usage ;;
  esac
done

[[ -z "$GPU_SPEC" || -z "$CPU_SPEC" ]] && usage

GPU_VALUE="$(expand_gpu_spec "$GPU_SPEC")"
CPU_VALUE="$(echo "$CPU_SPEC" | tr -d '[:space:]')"

OVERRIDE_FILE="$(mktemp -t farm_override_XXXXXX.yaml)"
cat > "$OVERRIDE_FILE" <<EOF
services:
  ${SERVICE_NAME}:
    environment:
      NVIDIA_VISIBLE_DEVICES: "${GPU_VALUE}"
    cpuset: "${CPU_VALUE}"
EOF

echo "-> Starting '${SERVICE_NAME}' with:"
echo "   GPUs = ${GPU_VALUE}"
echo "   CPUs = ${CPU_VALUE}"

if docker compose version >/dev/null 2>&1; then
  docker compose -f "${COMPOSE_FILE}" -f "${OVERRIDE_FILE}" up -d
else
  docker-compose -f "${COMPOSE_FILE}" -f "${OVERRIDE_FILE}" up -d
fi

rm -f "$OVERRIDE_FILE"
