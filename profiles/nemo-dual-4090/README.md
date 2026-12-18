# Nemo on two RTX 4090s

This deployment runs Mistral 5 Nano 95B-A7B on one engine process split across two 24 GiB GPUs. Four requests can make progress against the same weights. The LiteLLM model ID is `mistral-nano-95b-uncensored`.

| Setting | Tested value |
|---|---|
| GPU placement | Layer split over CUDA devices 0 and 1; PCIe Gen3 ×16 and Gen4 ×16 |
| Model | Native MXFP4 experts, Q6 dense path, CPU Q8 offload, 24 CPU threads |
| Context | 262,144 tokens per request, including completion budget |
| Active slots | 4 (2 also tested) |
| Prompt cache | Up to 8 host snapshots, 8 GiB total; active slot state uses additional RAM |
| Drafting | MTP depth 3 on the greedy path |
| Control vector | NCV1 at scale 0.7 |
| API | Strata listens on loopback port 18800. LiteLLM uses an OpenAI-compatible upstream |

The GPU worker rotates between requests at prefill and decode boundaries. It processes up to 1,024 prompt tokens per turn and saves active conversation state in host RAM when switching slots. Each slot has independent sampling and cancellation. Copying long states across PCIe costs time. Requests beyond the active slot count wait.

## Launch

Use Linux, an NVIDIA driver compatible with your CUDA toolkit, CMake, Ninja, Python and enough system RAM for the offloaded experts, prompt cache and active states. The measured server had 188 GiB of system RAM. Run these commands from the repository root.

```bash
git clone --branch codex/nemo-active-slots https://github.com/fuad00/Strata.git
cd Strata
cmake -S engine/src/nemochonk -B build-nemo -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build-nemo --target strata-nemochonk nc_unit_test
./build-nemo/nc_unit_test

python3 -m venv .venv
.venv/bin/pip install jinja2 regex psutil numpy pillow requests
export NEMO_WEIGHTS=/absolute/path/to/model
manifest="$PWD/profiles/nemo-dual-4090/weights.sha256"
(cd "$NEMO_WEIGHTS" && sha256sum -c "$manifest")
export STRATA_API_KEY="$(openssl rand -hex 32)"
export NEMO_ACTIVE_SLOTS=4
.venv/bin/python profiles/nemo-dual-4090/launch.py
```

Download the four safetensors shards, index, parameters, Tekken vocabulary and control vector from the [model pack](https://huggingface.co/alesha-pro/Mistral-5-Nano-95B-A7B-Uncensored-Strata). The manifest pins the files used for these measurements. The server-side tokenizer and chat template used for the run are in [tokenizer/](tokenizer/). The complete engine flags and expert placement profile are in [protocol](protocol) and [hot](hot).

For systemd, adjust the checkout and Python paths in [nemo-strata.service](nemo-strata.service). Set `NEMO_WEIGHTS` and a persistent `STRATA_API_KEY` in a mode-0600 `/etc/nemo-strata.env`. The launcher creates the private runtime config from [config.example.json](config.example.json).

For LiteLLM, merge [litellm.example.yaml](litellm.example.yaml) into the proxy config. Set `NEMO_API_BASE` to the upstream URL ending in `/v1` and supply the same Strata key to the proxy. A proxy on a different host or in a separate network namespace needs a reachable authenticated upstream address. Employee clients use their own LiteLLM keys. The input and completion together must fit the model context.

## Measured through LiteLLM

One synchronized streaming run per load level on the four-slot deployment. Each speed probe generated 128 tokens from a short prompt. TTFT includes the first non-empty reasoning or content delta. Decode TPS counts completion tokens over elapsed time from the first to the last delta, using (completion tokens − 1) / elapsed seconds.

| Concurrent requests | Per-request TTFT | Per-request decode |
|---|---|---|
| 2 | ~0.13 / ~0.08 s | ~83 / ~83 TPS |
| 4 | ~0.52 / ~0.21 / ~0.44 / ~0.37 s | ~44 / ~46 / ~45 / ~43 TPS |

Three of the four speed probes used their output budget on reasoning. A separate four-request check returned all four distinct visible identifiers correctly.

In the two-slot acceptance test, A was reading a 131,067-token prompt when short request B returned its marker with TTFT ~0.74 s. During a second B stream the client disconnected A. Engine logs confirmed A released its slot after 22,528 input tokens and zero output tokens. B completed normally with 210 output tokens. These timings cover short prompts and one mixed-length scenario; four simultaneous 256K prompts have yet to be measured.
