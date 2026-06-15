# AgenticData Pipeline

This package runs the AgenticData batch pipeline:

- one local vLLM OpenAI-compatible API service per configured GPU
- OpenHands app conversations backed by Docker sandboxes
- one per-task workspace mounted as `/workspace`
- randomized source-data sampling across domains and mixed-domain queues
- checkpointed execution and trajectory export

The code is designed for a single multi-GPU Linux host first. A multi-host GPU
cluster needs additional remote process management around `nodes.yaml`.

## Official Environment References

Checked on 2026-06-10:

The CUDA 12.9 installation command below follows the current vLLM GPU
installation documentation:

- vLLM prebuilt wheels include CUDA 12.9 binaries.
- Recommended uv command: `uv pip install vllm --torch-backend=auto`.
- pip fallback for CUDA 12.9: `pip install vllm --extra-index-url https://download.pytorch.org/whl/cu129`.
- vLLM also publishes CUDA 12.8, CUDA 13.0, and nightly variants, but CUDA 12.9
  is the default target for this pipeline.
- Official doc: https://docs.vllm.ai/en/latest/getting_started/installation/gpu.html

Docker GPU access follows NVIDIA Container Toolkit:

- install `nvidia-container-toolkit`
- run `sudo nvidia-ctk runtime configure --runtime=docker`
- restart Docker
- Official doc: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html

## Repository Layout

```text
AgenticData/
  OpenHands/                 # patched OpenHands app server
  vllm/                      # local vLLM repo checkout, optional for source work
  pipeline/
    cli.py                   # python -m pipeline.cli entrypoint
    configs_yaml/
      models.yaml            # model path, max context, vLLM args
      nodes.yaml             # GPU indices and sandbox capacity
      pipeline.yaml          # source data, outputs, timeouts, concurrency
    scripts/
      start_openhands_sandbox.sh
```

## System Requirements

Recommended GPU host:

- Linux x86_64
- NVIDIA datacenter or workstation GPUs visible in `nvidia-smi`
- NVIDIA driver new enough for CUDA 12.9 user-space wheels
- Docker Engine
- NVIDIA Container Toolkit configured for Docker
- Python 3.11 or 3.12
- `uv` preferred for Python environment management
- enough disk for model cache, source data, staging workspaces, checkpoints, and trajectories

Quick host checks:

```bash
nvidia-smi
docker --version
docker run --rm --gpus all nvidia/cuda:12.9.1-base-ubuntu24.04 nvidia-smi
python3 --version
uv --version
```

If the Docker GPU test fails, fix NVIDIA Container Toolkit before running
OpenHands or vLLM.

## Install NVIDIA Container Toolkit

Ubuntu/Debian sketch:

```bash
sudo apt-get update
sudo apt-get install -y --no-install-recommends ca-certificates curl gnupg2

curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
  | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg

curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

Validate:

```bash
docker run --rm --gpus all nvidia/cuda:12.9.1-base-ubuntu24.04 nvidia-smi
```

## Python Environment

Create one Python environment for the pipeline, OpenHands server, and vLLM CLI
on the GPU machine.

```bash
cd /path/to/AgenticData
uv venv .venv --python 3.12
source .venv/bin/activate
python -m pip install -U pip setuptools wheel
```

Install common pipeline dependencies:

```bash
python -m pip install httpx pyyaml
```

Install OpenHands dependencies using the method required by the local
`OpenHands/` checkout. If the checkout already uses `uv`, run it from inside
`OpenHands/`:

```bash
cd /path/to/AgenticData/OpenHands
uv sync
```

Then return to the AgenticData root:

```bash
cd /path/to/AgenticData
```

## Install vLLM for CUDA 12.9

Recommended uv install:

```bash
source /path/to/AgenticData/.venv/bin/activate
uv pip install vllm --torch-backend=auto
```

pip fallback:

```bash
source /path/to/AgenticData/.venv/bin/activate
pip install vllm --extra-index-url https://download.pytorch.org/whl/cu129
```

Verify that torch sees CUDA and vLLM is importable:

```bash
python - <<'PY'
import torch
import vllm

print("torch:", torch.__version__)
print("torch cuda:", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())
print("gpu count:", torch.cuda.device_count())
print("vllm:", vllm.__version__)
PY
```

Expected:

- `torch.cuda.is_available()` is `True`
- `torch.version.cuda` is CUDA 12.x, normally `12.9` for this install path
- `torch.cuda.device_count()` matches the GPUs you plan to use

The pipeline resolves the vLLM CLI in this order:

1. `VLLM_EXECUTABLE`, when set
2. the `vllm` executable next to the active Python interpreter, for example
   `/path/to/AgenticData/.venv/bin/vllm`
3. `vllm` found on `PATH`

On shared GPU machines, set the absolute executable path before starting the
pipeline so conda/system vLLM versions cannot be selected accidentally:

```bash
export VLLM_EXECUTABLE=/path/to/AgenticData/.venv/bin/vllm
```

## Hugging Face Model Access

If the Qwen models are pulled from Hugging Face, configure cache and token on
the GPU host:

```bash
export HF_HOME=/data/hf_cache
export HF_TOKEN=<your_huggingface_token_if_required>
mkdir -p "$HF_HOME"
```

If models are already downloaded locally, set `model_path` in
`pipeline/configs_yaml/models.yaml` to local directories instead of Hub IDs.

## Configure Models

Edit `pipeline/configs_yaml/models.yaml`:

```yaml
models:
  Qwen3.5-9B:
    model_path: /data/models/Qwen3.5-9B
    tensor_parallel_size: 1
    gpu_memory_utilization: 0.90
    max_model_len: 32768
    vllm_startup_timeout: 3600.0
    vllm_extra_args: []

  Qwen3.5-27B:
    model_path: /data/models/Qwen3.5-27B
    tensor_parallel_size: 1
    gpu_memory_utilization: 0.90
    max_model_len: 32768
    vllm_startup_timeout: 3600.0
    vllm_extra_args: []
```

Notes:

- `tensor_parallel_size: 1` means one vLLM process per GPU.
- The pipeline starts one API endpoint per GPU for the active model.
- The served model name is the YAML key, for example `Qwen3.5-27B`.
- `vllm_startup_timeout` is the maximum seconds to wait for each vLLM
  endpoint's `/health` after launch. Increase it on shared or slow filesystems.
- `vllm_extra_args` is appended to `vllm serve`. For a first smoke test on slow
  startup paths, use `["--enforce-eager"]` to skip CUDA graph capture; remove
  it later if you want CUDA graph performance.
- If the 27B model does not fit one GPU at your chosen `max_model_len`, lower
  `max_model_len` or `gpu_memory_utilization`, or switch to a larger-memory GPU.

## Configure GPU Nodes

Edit `pipeline/configs_yaml/nodes.yaml` for a single multi-GPU host:

```yaml
nodes:
  - host: localhost
    gpu_indices:
      - 0
      - 1
      - 2
      - 3
    openhands_port: 3000
    sandbox_max: 4
```

Current behavior:

- GPU `0` serves on `http://localhost:8000/v1`
- GPU `1` serves on `http://localhost:8001/v1`
- GPU `2` serves on `http://localhost:8002/v1`
- GPU `3` serves on `http://localhost:8003/v1`

Keep `sandbox_max >= min(max_concurrent, number_of_unique_vllm_urls)`.

## Configure Pipeline

Edit `pipeline/configs_yaml/pipeline.yaml`:

```yaml
pipeline:
  source_data_dir: /data/source_data
  domains:
    - Law_md
    - Business_md
    - Math_md
    - Medicine_md
    - Science_md
    - text_md
  sample_sizes:
    - 5
    - 10
    - 15

  openhands:
    base_url: http://localhost:3000
    session_api_key: ""

  output:
    trajectories_dir: /data/agentic/trajectories
    checkpoint_dir: /data/agentic/checkpoints
    staging_dir: /data/agentic/workspace_staging

  timing:
    poll_interval_start_task: 5.0
    poll_interval_completion: 10.0
    start_task_timeout: 300.0
    completion_timeout: 1800.0

  random_seed: 42
  max_concurrent: 4
```

Use a local POSIX filesystem for `staging_dir` whenever possible, for example
local NVMe, `/tmp`, or another host-local path. Avoid FUSE/distributed
filesystems for `staging_dir`; Docker bind mounts from FUSE can deny writes
from the non-root user inside the OpenHands agent-server container even when
the host path appears writable.

Source data directory must eventually look like this:

```text
/data/source_data/
  Law_md/
    *.md
  Business_md/
    *.md
  Math_md/
    *.md
  Medicine_md/
    *.md
  Science_md/
    *.md
  text_md/
    *.md
```

Sampling behavior:

- per-domain queues: 6 domains x sample sizes 5/10/15
- mixed-domain queues: all 6 domains merged x sample sizes 5/10/15
- each sampled filename is stored as `domain/file.md` to avoid collisions
- sampling is random but reproducible with `random_seed`

## Secure OpenHands Docker Sandbox Startup

Start OpenHands through the wrapper. This is mandatory for secure per-task
workspace mounts.

```bash
cd /path/to/AgenticData
source .venv/bin/activate

pipeline/scripts/start_openhands_sandbox.sh \
  --staging-dir /data/agentic/workspace_staging \
  --max-sandboxes 4 \
  -- bash -c 'cd OpenHands && exec python -m uvicorn openhands.app_server.app:app --host 0.0.0.0 --port 3000'
```

`python -m openhands.server` is a deprecated compatibility entrypoint that
ignores CLI-style arguments such as `serve --port 3000`; use `uvicorn`
directly for explicit host and port control.

The wrapper sets:

```bash
RUNTIME=docker
OH_WORKSPACE_MOUNT_ROOT=/data/agentic/workspace_staging
OH_ENFORCE_WORKSPACE_MOUNTS_ONLY=true
OH_SANDBOX_MAX_NUM=4
SANDBOX_KVM_ENABLED=false
AGENT_SERVER_USE_HOST_NETWORK=false
OH_SANDBOX_SECURITY_OPT=no-new-privileges:true
OH_SANDBOX_CAP_DROP=NET_RAW
OH_SANDBOX_PIDS_LIMIT=512
OH_SANDBOX_MEM_LIMIT=16g
AGENT_SERVER_IMAGE_REPOSITORY=ghcr.io/openhands/agent-server
AGENT_SERVER_IMAGE_TAG=1.28.1-python
```

Do not set `SANDBOX_VOLUMES` in this mode. The patched OpenHands server rejects
global sandbox volumes when `OH_ENFORCE_WORKSPACE_MOUNTS_ONLY=true`. It also
rejects host networking and KVM passthrough in this mode.

Security model:

- the pipeline creates one staging directory per task
- that directory is passed to OpenHands as `workspace_mount_path`
- OpenHands verifies the path is under `OH_WORKSPACE_MOUNT_ROOT`
- OpenHands mounts that directory as `/workspace`
- the sandbox cannot see the source-data root unless sampled files were copied
  into that task workspace
- sandbox containers start with `no-new-privileges`, dropped raw-socket
  capability, and default PID/memory limits

## Run a Dry Run

Dry-run validates source data and prints planned tasks without starting vLLM or
OpenHands tasks:

```bash
cd /path/to/AgenticData
source .venv/bin/activate
python -m pipeline.cli --config-dir pipeline/configs_yaml --dry-run
```

Useful filters:

```bash
python -m pipeline.cli --config-dir pipeline/configs_yaml --dry-run \
  --model Qwen3.5-27B \
  --configs simple \
  --domains Law_md Medicine_md \
  --sample-sizes 5
```

## Run the Full Pipeline

Terminal 1: OpenHands server:

```bash
cd /path/to/AgenticData
source .venv/bin/activate
pipeline/scripts/start_openhands_sandbox.sh \
  --staging-dir /data/agentic/workspace_staging \
  --max-sandboxes 4 \
  -- bash -c 'cd OpenHands && exec python -m uvicorn openhands.app_server.app:app --host 0.0.0.0 --port 3000'
```

Terminal 2: pipeline:

```bash
cd /path/to/AgenticData
source .venv/bin/activate
export VLLM_EXECUTABLE=/path/to/AgenticData/.venv/bin/vllm
python -m pipeline.cli --config-dir pipeline/configs_yaml
```

The pipeline will:

1. validate source data
2. start vLLM for the first configured model on all configured GPUs
3. wait for each vLLM `/health`
4. create sampled task workspaces
5. start OpenHands conversations with per-task `llm_base_url`
6. wait for each conversation to finish
7. download trajectories
8. delete conversations and sandboxes
9. wait for the assigned vLLM instance to become idle
10. stop vLLM and continue to the next model

## Resume

If a run is interrupted:

```bash
python -m pipeline.cli --config-dir pipeline/configs_yaml --resume
```

Resume one model:

```bash
python -m pipeline.cli --config-dir pipeline/configs_yaml \
  --resume \
  --resume-model Qwen3.5-27B
```

Checkpoints are stored under `checkpoint_dir` and include sampled file lists so
resume uses the same sampled inputs.

## External vLLM Mode

Use this only when you manage vLLM processes yourself:

```bash
python -m pipeline.cli --config-dir pipeline/configs_yaml \
  --skip-vllm-start \
  --vllm-base-urls \
    http://localhost:8000/v1 \
    http://localhost:8001/v1 \
    http://localhost:8002/v1 \
    http://localhost:8003/v1
```

Manual vLLM example for one GPU:

```bash
CUDA_VISIBLE_DEVICES=0 vllm serve /data/models/Qwen3.5-27B \
  --host 0.0.0.0 \
  --port 8000 \
  --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.90 \
  --max-model-len 32768 \
  --served-model-name Qwen3.5-27B \
  --api-key pipeline
```

The pipeline converts `localhost` vLLM URLs to `host.docker.internal` before
sending them to OpenHands, because the LLM call is made from inside the Docker
sandbox.

## Health Checks

vLLM:

```bash
curl http://localhost:8000/health
curl http://localhost:8000/metrics | grep 'vllm:num_requests'
```

OpenAI-compatible vLLM API:

```bash
curl http://localhost:8000/v1/models \
  -H 'Authorization: Bearer pipeline'
```

OpenHands:

```bash
curl http://localhost:3000/api/v1/app-conversations
```

Docker sandboxes:

```bash
docker ps --filter 'name=oh-agent-server-'
docker inspect <container_name> --format '{{json .Mounts}}'
```

For a pipeline-created sandbox, the only task workspace mount should point under
`/data/agentic/workspace_staging/...` and bind to `/workspace`.

## Logs and Outputs

Important paths:

- vLLM logs: `<checkpoint_dir>/vllm_logs/vllm_gpu*.stdout.log`
- vLLM errors: `<checkpoint_dir>/vllm_logs/vllm_gpu*.stderr.log`
- checkpoints: `<checkpoint_dir>/`
- trajectories: `<trajectories_dir>/`
- temporary task workspaces: `<staging_dir>/<task_id>/`

Task workspaces are removed after task handling finishes. Failed task metadata
is saved under the trajectory output directory.

## Operational Rules

- Keep `RUNTIME=docker` for this pipeline.
- Do not run with process or remote sandbox if using `workspace_mount_path`; the
  patched server rejects it.
- Do not set `SANDBOX_VOLUMES` with secure mode enabled.
- Do not enable `AGENT_SERVER_USE_HOST_NETWORK` or `SANDBOX_KVM_ENABLED` with
  secure mode enabled.
- Keep `OH_WORKSPACE_MOUNT_ROOT` equal to `pipeline.output.staging_dir`.
- Put `pipeline.output.staging_dir` on a local POSIX filesystem. The pipeline
  makes each task workspace container-writable, but FUSE filesystems can still
  reject writes from Docker containers.
- Keep `OH_SANDBOX_SECURITY_OPT=no-new-privileges:true`,
  `OH_SANDBOX_CAP_DROP=NET_RAW`, and conservative `OH_SANDBOX_PIDS_LIMIT` /
  `OH_SANDBOX_MEM_LIMIT` values unless a failed run proves a larger limit is
  required.
- Keep `max_concurrent` no larger than the number of vLLM URLs unless you
  intentionally accept idle worker threads.
- Keep one vLLM URL lock per endpoint; the code already enforces one active
  OpenHands task per vLLM instance.
- Use `--resume` instead of deleting checkpoints after partial runs.

## Common Failures

### vLLM import or CUDA mismatch

Symptoms:

- `torch.cuda.is_available()` is `False`
- vLLM fails importing CUDA kernels
- vLLM exits immediately during startup
- pipeline raises `vLLM instance ... did not become healthy within ...`

Actions:

```bash
nvidia-smi
python - <<'PY'
import torch
print(torch.__version__, torch.version.cuda, torch.cuda.is_available())
PY
pip show vllm torch
tail -n 120 /data/agentic/checkpoints/vllm_logs/vllm_gpu0.stderr.log
```

Reinstall with the CUDA 12.9 wheel path:

```bash
pip uninstall -y vllm torch torchvision torchaudio
pip install vllm --extra-index-url https://download.pytorch.org/whl/cu129
```

If stderr shows the server is still loading or compiling, increase
`vllm_startup_timeout` in `pipeline/configs_yaml/models.yaml`. Large context
lengths such as `max_model_len: 65536` and simultaneous startup across many
GPUs can take longer than 300 seconds, especially when model weights are loaded
from a distributed filesystem.

If stderr reaches `Application startup complete` only at the end of the
startup timeout and then immediately logs `Shutting down`, the pipeline killed
vLLM just as it became ready. Increase `vllm_startup_timeout`, lower
`max_model_len`, or temporarily set `vllm_extra_args: ["--enforce-eager"]`.

### Docker cannot see GPUs

Symptoms:

- OpenHands sandbox or vLLM Docker tests cannot access GPUs
- `docker run --gpus all ... nvidia-smi` fails

Actions:

```bash
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
docker run --rm --gpus all nvidia/cuda:12.9.1-base-ubuntu24.04 nvidia-smi
```

### OpenHands rejects workspace mount

Symptoms:

- error mentions `workspace_mount_path`
- error mentions `OH_WORKSPACE_MOUNT_ROOT`
- error says path is outside allowed root
- error mentions `Permission denied: '/workspace/conversations'`

Actions:

```bash
echo "$OH_WORKSPACE_MOUNT_ROOT"
grep staging_dir pipeline/configs_yaml/pipeline.yaml
ls -ld "$OH_WORKSPACE_MOUNT_ROOT"
```

`OH_WORKSPACE_MOUNT_ROOT` must exist and must match the configured staging root.
If the path is on a FUSE or distributed filesystem, move both
`pipeline.output.staging_dir` and `--staging-dir` to a local path such as
`/tmp/workspace_staging` and restart OpenHands.

### OpenHands agent-server image crashes on LiteLLM import

Symptoms:

- sandbox container logs end with `litellm/proxy/proxy_cli.py`
- error includes `FileNotFoundError: [Errno 2] No such file or directory`
- error includes `[PYI-...:ERROR] Failed to execute script '__main__'`

Actions:

```bash
CID=$(docker ps -a --filter 'name=oh-agent-server-' -q | head -1)
docker inspect "$CID" --format '{{.Config.Image}}'
echo "$AGENT_SERVER_IMAGE_REPOSITORY:$AGENT_SERVER_IMAGE_TAG"
```

The image should be `ghcr.io/openhands/agent-server:1.28.1-python` or newer.
After changing the image variables, restart the OpenHands server; already
created containers keep their original image.

### vLLM never becomes idle

Symptoms:

- task finishes but pipeline marks vLLM idle wait as failed
- `/metrics` does not expose request counters

Actions:

```bash
curl http://localhost:8000/metrics | grep 'vllm:num_requests'
```

The pipeline requires `vllm:num_requests_running` and
`vllm:num_requests_waiting` to confirm the instance is idle. If those metrics
are absent, check the vLLM version and server logs.

### 27B does not fit on one GPU

Actions:

- lower `max_model_len`
- reduce `gpu_memory_utilization`
- use a larger-memory GPU
- only if the one-GPU requirement changes, set `tensor_parallel_size > 1` and
  adapt GPU allocation accordingly

## Final Preflight Checklist

Run these before the first real batch:

```bash
nvidia-smi
docker run --rm --gpus all nvidia/cuda:12.9.1-base-ubuntu24.04 nvidia-smi
python -m compileall -q pipeline
python -m pipeline.cli --config-dir pipeline/configs_yaml --dry-run
```

Then start OpenHands through `pipeline/scripts/start_openhands_sandbox.sh` and
run one small filtered task first:

```bash
python -m pipeline.cli --config-dir pipeline/configs_yaml \
  --model Qwen3.5-9B \
  --configs simple \
  --domains Law_md \
  --sample-sizes 5
```
