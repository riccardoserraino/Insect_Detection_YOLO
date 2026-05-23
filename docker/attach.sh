#!/usr/bin/env bash
set -euo pipefail
CONTAINER_NAME="${CONTAINER_NAME:-${USER:-user}-farm-container}"

# -it gives you an interactive shell; works even if stdin isn't a TTY
exec docker exec -it "$CONTAINER_NAME" /bin/bash
