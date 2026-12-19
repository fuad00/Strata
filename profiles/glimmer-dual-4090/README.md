# Muse Glimmer 1.5 30B on two RTX 4090s

One copy of the INT4 weights is split across two 24 GiB cards over PCIe. One runner serves four active conversations with separate KV state. The gateway alternates bounded prefill chunks and DFlash-2 decode rounds. Other requests wait for a free slot. This is time sharing with shared weights. Four slots do not imply four independent GPUs or a four-way batched CUDA kernel.

Based on [alesha-pro/Strata at 163bf75](https://github.com/alesha-pro/Strata/tree/163bf75776e12d299bf431912d9e7c6986203733). The measured build targets **sm_86** on Ada hardware, with no NVLink, no peer access and no optional cuBLASLt path. Observed memory use was ~15.9 GiB per GPU. Usage can vary with workload.

## LiteLLM results

One synchronized streaming run per concurrency level. Each prompt requested a Python log parser and tests. All six requests had 184 input tokens and stopped at the 384-token limit. These figures measure serving speed, not coding accuracy.

| Concurrent | Request | TTFT (s) | Decode (TPS) |
|---:|---:|---:|---:|
| 2 | 1 | ~0.452 | ~116.3 |
| 2 | 2 | ~0.472 | ~113.8 |
| 4 | 1 | ~0.705 | ~63.1 |
| 4 | 2 | ~0.738 | ~61.1 |
| 4 | 3 | ~0.721 | ~60.0 |
| 4 | 4 | ~0.756 | ~60.0 |

TTFT starts at the HTTP request and ends at the first nonempty content, reasoning or tool delta. It includes proxy and queue time. Decode TPS is (completion tokens − 1) / elapsed seconds between first and last nonempty deltas. SSE chunking can affect this estimate. Settings were greedy with low reasoning effort.

### Long prompts and tools

- **258,196 input tokens** of numbered records. TTFT ~188.523 s. The model returned the opening identifier `CITRUS-7284` correctly, with 51 completion tokens including reasoning.
- **261,838 input tokens** of repetitive padding. TTFT ~192.622 s. The model used all 256 completion tokens on reasoning and produced no visible answer. This run only demonstrated input capacity.
- Three short probes during the repetitive prefill returned their markers with TTFT ~1.081 / ~1.427 / ~1.098 s and decode ~23.9 / ~18.5 / ~22.1 TPS. Four simultaneous full 256K prompts remain untested.
- Streaming and non-streaming calls emitted `get_stock` with SKU `LAMP42` and integer quantity 7. A tool result linked by `tool_call_id` produced `ALPHA732`. A separate typed-argument check covered a string with leading zeroes, integer, boolean, list and nested object.

## Build

Use Linux, two visible RTX 4090s, a compatible driver, CUDA **13.x** toolkit, CMake 3.20+, a C++20 compiler, OpenMP, OpenSSL development headers and Python 3.11+. Check that nvcc points to CUDA 13 before configuring.

```bash
git clone --branch codex/glimmer-tp2-active-slots --single-branch https://github.com/fuad00/Strata.git
cd Strata
P=profiles/glimmer-dual-4090
python3 -m venv .venv
source .venv/bin/activate
pip install tokenizers==0.22.2 'jinja2>=3.1.6,<4' 'huggingface_hub>=1,<2'
nvcc --version
cmake -S engine/src/glimmer15 -B build-glimmer -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=86 -DNVCC="$(command -v nvcc)"
cmake --build build-glimmer --target runner test_requests -j4
./build-glimmer/test_requests
```

Download the [model pack](https://huggingface.co/alesha-pro/Muse-Glimmer-1.5-30B-Uncensored-Strata) outside the checkout. Check the 26 files against the tested snapshot. If hashes differ, inspect the upstream revision before continuing.

```bash
export GLIMMER_MODEL_DIR="$HOME/models/glimmer15"
hf download alesha-pro/Muse-Glimmer-1.5-30B-Uncensored-Strata --local-dir "$GLIMMER_MODEL_DIR"
manifest="$PWD/$P/SHA256SUMS"
(cd "$GLIMMER_MODEL_DIR" && sha256sum -c "$manifest")
python engine/src/glimmer15/tests/test_frontend.py "$GLIMMER_MODEL_DIR"
```

## Start the gateway

Use this profile's gateway for slot scheduling and tool calling. The supplied backend loads the pack's control vector at scale 1.0 on layers 1–51. This changes model behavior. Keep the endpoint private and validate tool arguments and permissions in the client before execution.

```bash
export CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=8
export STRATA_API_KEY="$(openssl rand -hex 32)"
python -u "$P/gateway.py"
```

Keep the generated key available to LiteLLM via a secret store. Default bind is 127.0.0.1:8000. Check readiness from a second terminal with `curl -fsS http://127.0.0.1:8000/health`. Use a protected network and restrict access to the proxy if setting GLIMMER_HOST to a private interface. Use TLS for remote traffic.

For persistent service, stop the foreground process first. Adapt [glimmer.service](glimmer.service) to the checkout path and a service account with GPU access and read access to the weights. Place STRATA_API_KEY and an absolute GLIMMER_MODEL_DIR in root-only /etc/glimmer.env as KEY=value lines. Install the unit under /etc/systemd/system, run `sudo systemctl daemon-reload` and `sudo systemctl enable --now glimmer`. Optional [nginx configuration](monitor.nginx.conf) serves a local dashboard at http://127.0.0.1:8081/ and forwards only the metrics route.

## Connect LiteLLM and replay

Merge the entry from [litellm.example.yaml](litellm.example.yaml) into the proxy's model list. Set GLIMMER_API_BASE to the gateway URL ending in /v1 and STRATA_API_KEY to the same backend key in the LiteLLM environment. Reload the proxy configuration. Clients use their own LiteLLM key.

- Chat Completions supports text, SSE, function calls and tool results. No image input, custom stop sequences, response_format or multiple choices. Generation is greedy.
- The window is 262,144 tokens per slot. The gateway reserves 16 tokens and clamps generation to the remaining budget, up to 16,384 tokens (default 4,096). Allow more than 200 s before the first token on cold long prompts in every proxy and client.

```bash
export OPENAI_BASE_URL=http://127.0.0.1:4000/v1  # replace with your LiteLLM URL
read -rsp 'LiteLLM key: ' OPENAI_API_KEY; echo
export OPENAI_API_KEY
P=profiles/glimmer-dual-4090
python "$P/verify.py" tools
python "$P/verify.py" load
# Optional, expensive. Run separately.
python "$P/verify.py" context
python "$P/verify.py" long
```

The replay script prints per-request results. The tools check supplies a synthetic warehouse response locally. The context and long modes reproduce the numbered and repetitive prompts respectively. Token counts can change with tokenizer or template revisions.
