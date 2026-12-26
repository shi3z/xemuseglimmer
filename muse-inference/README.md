# muse-inference

Run Meta's Muse models, including [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-ExecuTorch), on your own machine. Local inference needs no API key.

You need macOS 26.2 or newer on Apple silicon, or Linux with an NVIDIA GPU or an AMD GPU supported by ROCm 10.0. Python 3.11+.

## Intel Arc Pro B60 (Xe2 / Battlemage) port: experimental branches

This repository also carries a port of the Muse Glimmer 1.5 30B (Q4_K) runtime to the Intel Arc Pro B60 (SYCL/XMX/ESIMD, one 24 GB card). It lives on **experimental branches** (current: `experimental-bline-port`); `main` is the stable build and is only changed with items that passed the regression checks. Full write-up, raw data and reproduction commands: [docs/xe2.md](docs/xe2.md), [docs/INVENTORY_round10.md](docs/INVENTORY_round10.md) (what is implemented / verified / missing), `docs/data/xe2_*`, figures in `docs/img/`.

Measured on one B60 with the official sampling settings (temperature 1.0, top-p 0.95, top-k 64):

| | result | where |
|---|---|---|
| Probabilistic DFlash (speculative sampling, 7 draft tokens) | 44-47 tok/s decode in agent loops vs 16-24 plain; same target distribution | `docs/xe2.md`, `xe2_closed_loop/` |
| Context | 128K fits at 22.9 GiB peak; 96K and 128K closed-loop agent episodes solved (small n); 1020-turn soak at 60K with 0 errors | `xe2_context/`, `xe2_soak1k/`, `xe2_closed_loop/` |
| Layer-aware KV (13 global + 39 sliding layers) | memory model, window table, rewind guard, 270,000-op randomized correctness test with 0 violations | `xe2_layer_kv/`, `xe2_kv_random/` |
| Multi-agent shared KV | 8K context, 90% shared: 26.5 aggregate tok/s at 8 agents vs 3.7 for independent sessions (one run per point) | `xe2_multi_agent/` |
| OOM recovery | K/V-growth refusals recovered by releasing compute buffers; 9/9 injected faults, byte-identical greedy output | `xe2_oom_ladder/` |

Negative or inconclusive results are kept in the same documents: draft latency is 14.5-15.2 ms per cycle (target 8 ms not reached), the cost-based copy selector is 9% slower, SYCL Graphs 20% slower, W4A8 gives no end-to-end gain (all off by default), and multi-agent orchestration showed no accuracy gain on the first (saturated) task set; the redesigned hard-task study is in `docs/data/xe2_multi_agent/`.

## Quickstart

**Set up an environment** with [uv](https://docs.astral.sh/uv/getting-started/installation/) (skip if yours is already active):

```sh
uv venv --python 3.12 .venv
source .venv/bin/activate
```

<details>
<summary>CUDA prerequisites</summary>

Use x86-64 Linux with glibc 2.34 or newer and an NVIDIA driver that supports CUDA 13.2.

</details>

<a id="amd-gpus-rocm"></a>

<details>
<summary>ROCm prerequisites</summary>

Use x86-64 Linux with glibc 2.34 or newer, an AMD GPU driver, and the ROCm 10.0 runtime. Download the **10.0.0** wheels for `rocm-sdk-core`, `rocm-sdk-libraries`, and `rocm-sdk-device-<arch>` from [AMD’s wheel index](https://stable.repo.amd.com/rocm/whl-next/).

```sh
uv pip install --no-index --no-deps ./rocm_sdk_core-*.whl ./rocm_sdk_libraries-*.whl ./rocm_sdk_device_*.whl
```

See the [ROCm guide](docs/rocm.md#prerequisites) to find the right device package for your GPU.

</details>

**Mac or NVIDIA CUDA:** Install from PyPI in the active environment:

```sh
uv pip install muse-inference
```

**ROCm or a specific release:** Download the wheel from [GitHub Releases](https://github.com/meta-models/muse-inference/releases) instead. From the download folder, run:

```sh
uv pip install ./muse_inference-*.whl
```

**Run the inference engine**

```sh
muse-inference pull glimmer_1_5
muse-inference serve
```

On Apple silicon and CUDA, the default checkpoint is text-only. To use images, replace the `pull` command above with **one** of the following, then run `muse-inference serve`:

```sh
# Apple silicon
muse-inference pull glimmer_1_5 --variant metal-int4-text-vision

# CUDA INT4 (SM80+)
muse-inference pull glimmer_1_5 --variant cuda-int4-text-vision

# CUDA NVFP4 (SM120 only)
muse-inference pull glimmer_1_5 --variant cuda-nvfp4-text-vision
```

## Other setup options

<details>
<summary>Remove a cached CUDA checkpoint</summary>

For Glimmer 1.5 on CUDA, `muse-inference pull glimmer --remove` removes the selected variant even if the visible GPU changes. Without a matching selection, it removes the only complete download. If both are cached, specify which one to remove, for example `muse-inference pull glimmer --variant cuda-int4-text --remove`.

</details>

<details>
<summary>Serve a local model</summary>

Set `MODEL_PATH` to your local `.pte` or `.ptn` file. Local paths use Glimmer 1.5 by default.

```sh
muse-inference serve --model "$MODEL_PATH"
```

For a local Glimmer 1.0 export, add `--tokenizer tokenizers/glimmer_1_0`.

For CUDA, export directly with ExecuTorch and keep `aoti_cuda_blob.ptd` beside the `.pte`. The worker uses the model’s Helion prefill kernels (attention and any int4 × int8 GEMMs) by default on a matching GPU. Otherwise it uses the standard kernels. Serving does not require the Helion Python package.

Set `helion_kernels = false` under `[backends.cuda]` or pass `serve --no-helion-kernels` to disable them. `--helion-kernels` overrides a disabled config. On Mac, `helion_attention` and `device_optimized_linears` remain independent.

</details>

<details>
<summary>Serve images with a .ptn model</summary>

On ROCm, `pull glimmer` downloads and selects the matching vision package automatically. For a local copy of the Glimmer 1.5 export, pass its vision file explicitly.

```sh
muse-inference serve --model native-int4/model.ptn \
  --native-vision-ptn native-int4/vision/vision.ptn --native-kv-storage q4_1
```

The launcher refuses a vision package whose recorded source differs from the model's. DFlash stays on with images when the installed launcher supports it. Otherwise `serve` turns it off and prints one line. A conversation holds one image. To ask about another, send it without the earlier `image_url` part.

</details>

<details>
<summary>Install from source</summary>

CUDA builds on Linux require Git, Make, the CUDA 13.2 toolkit, and a C++ toolchain with a GCC 12+ runtime. For a ROCm build, see [Building from source](docs/rocm.md#building-from-source).
On macOS, set up Xcode with the Metal toolchain:

```sh
sudo xcodebuild -license accept
xcodebuild -downloadComponent MetalToolchain
```

From the repository root, run:

```sh
git submodule sync -- third-party/executorch
git submodule update --init -- third-party/executorch
uv pip install -e .
```

</details>

## Use it

Pick one:

### 1. Coding agent

Install [Pi](https://github.com/earendil-works/pi),
[Oh My Pi](https://omp.sh), [Hermes Agent](https://hermes-agent.nousresearch.com/),
or [OpenCode](https://opencode.ai), then launch from your project directory:

```sh
muse-inference serve pi
```

Replace `pi` with `omp`, `hermes`, or `opencode` as needed.
Quitting the agent stops the server.

<img src="img/pi-offline-demo.webp" alt="With Wi-Fi off, Pi uses muse-inference to build an interactive neural network playground.">

[Link to the video](docs/pi-offline-demo.mp4?raw=1)

### 2. Chat in your browser

Install [Open WebUI](https://openwebui.com/) with [uv](https://docs.astral.sh/uv/getting-started/installation/), then launch it:

```sh
uv tool install --python 3.12 open-webui==0.13.3
muse-inference serve --launch open-webui
```

Opens `http://127.0.0.1:8080`. Chats stay on your machine.

<img src="img/open-webui-demo.png" alt="Chatting with Muse Glimmer in Open WebUI" width="600">

### 3. Python

```python
from muse_inference import Client

g = Client()
print(g.generate("Name a coffee shop on the moon."))
```

Chat:

```python
messages = [{"role": "user", "content": "Give a coffee shop on the moon a tagline."}]
print(g.chat(messages)["choices"][0]["message"]["content"])
```

With a vision-capable model such as the ROCm default:

```python
print(g.generate("What's in this photo?", image="photo.jpg"))
```

With a video-capable Glimmer 1.5 MLX artifact, save this as `describe.py`:

```python
import sys
from muse_inference import Client

print(Client().generate("What happens in this clip?", video=sys.argv[1]))
```

```sh
muse-inference serve --model /path/to/model.pte --no-dflash describe.py -- clip.mp4
```

### 4. HTTP API

Use the ID from `GET /v1/models`. Glimmer 1.5 uses `glimmer_1_5` and the Glimmer 1.0 download uses `muse-glimmer-30B`.

```sh
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "glimmer_1_5",
    "messages": [{"role": "user", "content": "Say hello."}],
    "max_tokens": 500,
    "reasoning_effort": "low"
  }'
```

## Help

```sh
muse-inference pull --help
muse-inference serve --help
```

[default_config.toml](default_config.toml) documents the configuration settings.
