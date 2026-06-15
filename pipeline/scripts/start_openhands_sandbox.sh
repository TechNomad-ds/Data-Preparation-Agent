#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  pipeline/scripts/start_openhands_sandbox.sh --staging-dir PATH [--max-sandboxes N] -- COMMAND...

Example:
  pipeline/scripts/start_openhands_sandbox.sh \
    --staging-dir /data/agentic/workspace_staging \
    --max-sandboxes 4 \
    -- bash -c 'cd OpenHands && exec python -m uvicorn openhands.app_server.app:app --host 0.0.0.0 --port 3000'

This wrapper enables OpenHands Docker sandbox mode for the batch pipeline.
It rejects global SANDBOX_VOLUMES and only allows per-conversation workspace
mounts under --staging-dir.
EOF
}

staging_dir=""
max_sandboxes="4"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --staging-dir)
      staging_dir="${2:-}"
      shift 2
      ;;
    --max-sandboxes)
      max_sandboxes="${2:-}"
      shift 2
      ;;
    --help|-h)
      usage
      exit 0
      ;;
    --)
      shift
      break
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -z "$staging_dir" ]]; then
  echo "--staging-dir is required" >&2
  usage >&2
  exit 2
fi

if [[ $# -eq 0 ]]; then
  echo "A command after -- is required" >&2
  usage >&2
  exit 2
fi

mkdir -p "$staging_dir"
staging_dir="$(cd "$staging_dir" && pwd -P)"

if [[ -n "${SANDBOX_VOLUMES:-}" ]]; then
  echo "SANDBOX_VOLUMES must be unset in secure pipeline mode" >&2
  exit 2
fi

export RUNTIME="docker"
export OH_WORKSPACE_MOUNT_ROOT="$staging_dir"
export OH_ENFORCE_WORKSPACE_MOUNTS_ONLY="true"
export OH_SANDBOX_MAX_NUM="$max_sandboxes"
export SANDBOX_KVM_ENABLED="${SANDBOX_KVM_ENABLED:-false}"
export AGENT_SERVER_USE_HOST_NETWORK="${AGENT_SERVER_USE_HOST_NETWORK:-false}"
export OH_SANDBOX_SECURITY_OPT="${OH_SANDBOX_SECURITY_OPT:-no-new-privileges:true}"
export OH_SANDBOX_CAP_DROP="${OH_SANDBOX_CAP_DROP:-NET_RAW}"
export OH_SANDBOX_PIDS_LIMIT="${OH_SANDBOX_PIDS_LIMIT:-512}"
export OH_SANDBOX_MEM_LIMIT="${OH_SANDBOX_MEM_LIMIT:-16g}"
export AGENT_SERVER_IMAGE_REPOSITORY="${AGENT_SERVER_IMAGE_REPOSITORY:-ghcr.io/openhands/agent-server}"
export AGENT_SERVER_IMAGE_TAG="${AGENT_SERVER_IMAGE_TAG:-1.28.1-python}"

exec "$@"
