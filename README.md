# Comfy-WaveSpeed

[Blazing Fast FLUX-dev with LoRAs](https://wavespeed.ai/models/wavespeed-ai/flux-dev-lora)

[Blazing Fast Wan 2.1 T2V with LoRAs](https://wavespeed.ai/models/wavespeed-ai/wan-2.1/t2v-480p)

[Blazing Fast Wan 2.1 I2V with LoRAs](https://wavespeed.ai/models/wavespeed-ai/wan-2.1/i2v-480p)

[WIP] The all in one inference optimization solution for ComfyUI, universal, flexible, and fast.

- [x] [Dynamic Caching (First Block Cache)](https://github.com/chengzeyi/ParaAttention?tab=readme-ov-file#first-block-cache-our-dynamic-caching)
- [x] Enhanced `torch.compile`

More to come...

- [ ] Multi-GPU Inference (ComfyUI version of [ParaAttention's Context Parallelism](https://github.com/chengzeyi/ParaAttention?tab=readme-ov-file#context-parallelism))

| FLUX.1-dev Original | FLUX.1-dev with First Block Cache and Compilation |
| - | - |
| ![FLUX.1-dev Original](./assets/flux_original.png) | ![FLUX.1-dev with First Block Cache and Compilation](./assets/flux_optimized.png) |

This is just launched, and we are working on it. Please stay tuned.
For any request or question, please join the Discord server.

[Discord Server](https://discord.gg/xtk6jUtYtr)

[Comfy Registry](https://registry.comfy.org/nodes/wavespeed)

# Architecture support

`ApplyFBCacheOnModel` dispatches on the model's structure, via a single function
(`first_block_cache.detect_model_route`). There are two families of route. **unet** and **flux**
replace the model's forward with a rewrite that hardcodes that architecture's argument list;
they are exact for the architecture they were written for and break on anything else. **generic**
leaves the forward alone and swaps the block list for a caching wrapper, which fits any model
whose blocks take `(hidden, encoder_hidden, ...)`.

| Model | Route | Notes |
| - | - | - |
| SD1.5, SDXL and other UNets | `unet` | dedicated rewrite |
| FLUX.1 | `flux` | dedicated rewrite |
| FLUX.2 (global modulation) | `generic` | double blocks only; the model rebuilds `vec` between its two loops, so it keeps its own single-stream stack |
| HunyuanVideo, HunyuanVideo 1.5 | `generic` | |
| Chroma, Chroma Radiance, Hunyuan3D | `generic` | |
| LTX-Video 2.3 | `generic` | |
| LTX-2.5 (audio+video) | `generic` | hidden state is a `(video, audio)` tuple; the cache is applied to both parts |
| Wan 2.1 / 2.2 t2v, i2v | `generic` | |
| Z-Image, NextDiT, MMDiT | `generic` | |
| Wan VACE, Wan S2V | **not applied** | drives `vace_blocks` / `audio_injector` from the block-loop index |
| anything unrecognised | **not applied** | |

"Not applied" is a fallback, not an error: the graph runs at full speed without acceleration, and
the reason is printed. It is never silent — a cache that quietly does nothing is indistinguishable
from one that is switched off, and every run ends with a line reporting hits, misses, and which
criterion refused:

```
[WaveSpeed] FBCache: 14 hits, 6 misses -- 5 over tolerance, 1 by direction (worst cos 0.9253)
```

## Choosing `residual_diff_threshold`

The useful range depends on how many blocks one cache hit skips, so it does not carry between
architectures. A model with one deep uniform stack loses far more per hit than FLUX does at the
same setting. Measured here on HunyuanVideo 1.5 (54 blocks, 20 steps):

| threshold | speedup | hits | quality |
| - | - | - | - |
| 0.08 | 1.59x | 8/20 | surface detail and wood grain intact |
| 0.12 | 1.89x | 10/20 | texture starts flattening |
| 0.20 | 3.06x | 14/20 | visible loss of detail |

Always compare against a run at `0` before trusting a value. Note that even a conservative
setting changes the image rather than merely softening it — the trajectory differs, so results
are not reproducible against an uncached run at the same seed.

The threshold is not portable across architectures, and the gap is larger than it looks. Each
model has its own step-to-step residual distance, and a threshold below that model's floor never
fires at all. Measured, weights resident, synthetic conditioning:

| model | residual range | useful threshold | speedup |
| - | - | - | - |
| FLUX.1-dev | 0.04 – 0.37 | 0.12 / 0.20 | 1.61x / 2.10x |
| HunyuanVideo 1.5 | 0.02 – 0.39 | 0.08 / 0.20 | 1.59x / 3.06x |
| Wan 2.2 t2v 14B | 0.08 – 0.26 | 0.15 | 1.57x (0.08 gives 0 hits) |
| LTX 2.5 22B | 0.20 – 0.93 | 0.35 / 0.60 | 1.52x / 1.87x (0.15 gives 0 hits) |
| FLUX.2 Klein 4B | 0.16 – 0.70 | none | 1.07x even at 6/12 hits — not worth enabling |

The diagnostic line reports on **every** route, including the dedicated `flux` and `unet`
rewrites -- the counters live in the cache context, not in the block wrapper. A tool that wraps
`CachedTransformerBlocks` to count hits itself will see zero on those routes and report nothing;
that is the tool's blind spot, not the node's.

If you get zero hits, read the diagnostic line rather than assuming the node is broken: it prints
the model's own residual range, and `over tolerance` on every step means the threshold is simply
below the floor. Firing is also not the same as helping — FLUX.2 Klein caches happily and gains
nothing, because only its 5 double blocks are cacheable against 20 single blocks that still run.

**A timing on a model that does not fit in VRAM is not a timing.** Every speedup above was
measured with the weights pinned resident. Without that, ComfyUI streams the weights back per
step, so a higher threshold skips the blocks *and* skips reloading them — two effects that cannot
be separated afterwards. The same HunyuanVideo baseline timed 105s resident and 806s streaming,
and in the streaming run the two unpatched baselines disagreed with each other by 87%. Measuring
the baseline twice, first and last, is what catches this.

Every run prints the range it actually saw, so the setting can come from the model in front of
you rather than from a number that suited a different architecture.

`direction_threshold` is a second, independent condition: the cosine similarity between
consecutive first-block residuals must exceed it. It was previously hardcoded at 0.95 and
invisible, which meant a model whose residuals rotate faster than that could refuse every hit
while raising `residual_diff_threshold` did nothing. Set it to `-1` to decide on relative L1
alone, as upstream WaveSpeed does.

# Installation

```bash
cd custom_nodes
git clone https://github.com/chengzeyi/Comfy-WaveSpeed.git
```

# Usage

## Demo Workflows

You can find demo workflows in the `workflows` folder.

| Workflow | Path |
| - | - |
| FLUX.1-dev with First Block Cache and Compilation | [workflows/flux.json](./workflows/flux.json)
| FLUX.1-dev ControlNet with First Block Cache and Compilation | [workflows/flux_controlnet.json](./workflows/flux_controlnet.json)
| LTXV with First Block Cache and Compilation | [workflows/ltxv.json](./workflows/ltxv.json)
| HunyuanVideo with First Block Cache | [workflows/hunyuan_video.json](./workflows/hunyuan_video.json)
| SD3.5 with First Block Cache and Compilation | [workflows/sd3.5.json](./workflows/sd3.5.json)
| SDXL with First Block Cache | [workflows/sdxl.json](./workflows/sdxl.json)

**NOTE**: The `Compile Model+` node requires your computation to meet some software and hardware requirements, please refer to the [Enhanced `torch.compile`](#enhanced-torchcompile) section for more information.
If you have problems with the compilation node, you can remove it from the workflow and only use the `Apply First Block Cache` node.
The `Apply First Block Cache` node can still bring you a significant speedup.

## Dynamic Caching ([First Block Cache](https://github.com/chengzeyi/ParaAttention?tab=readme-ov-file#first-block-cache-our-dynamic-caching))

Inspired by TeaCache and other denoising caching algorithms, we introduce [First Block Cache (FBCache)](https://github.com/chengzeyi/ParaAttention?tab=readme-ov-file#first-block-cache-our-dynamic-caching) to use the residual output of the first transformer block as the cache indicator.
If the difference between the current and the previous residual output of the first transformer block is small enough, we can reuse the previous final residual output and skip the computation of all the following transformer blocks.
This can significantly reduce the computation cost of the model, achieving a speedup of up to 2x while maintaining high accuracy.

To use first block cache, simply add the `wavespeed->Apply First Block Cache` node to your workflow after your `Load Diffusion Model` node and adjust the `residual_diff_threashold` value to a suitable value for your model, for example: `0.12` for `flux-dev.safetensors` with `fp8_e4m3fn_fast` and 28 steps.
It is expected to see a speedup of 1.5x to 3.0x with acceptable accuracy loss.

It supports many models like `FLUX`, `LTXV (native and non-native)`, `HunyuanVideo (native)`, `SD3.5` and `SDXL`, feel free to try it out and let us know if you have any issues!

Some configurations for different models that you can try:

| Model | Steps | `residual_diff_threashold` |
| - | - | - |
| `flux-dev.safetensors` with `fp8_e4m3fn_fast` | 28 | 0.12 |
| `ltx-video-2b-v0.9.1.safetensors` | 30 | 0.1 |
| `hunyuan_video_720_cfgdistill_fp8_e4m3fn.safetensors` | 20 | 0.1 |
| `sd3.5_large_fp8_scaled.safetensors` | 30 | 0.12 |
| `sd_xl_base_1.0.safetensors` | 25 | 0.2 |

**NOTE**: SDXL First Block Cache is incompatible with the [FreeU Advanced](https://github.com/WASasquatch/FreeU_Advanced) node pack and will not function properly if it is installed and enabled.

See [Apply First Block Cache on FLUX.1-dev](https://github.com/chengzeyi/ParaAttention/blob/main/doc/fastest_flux.md#apply-first-block-cache-on-flux1-dev) for more information and detailed comparison on quality and speed.

![Usage of First Block Cache](./assets/usage_fbcache.png)

## Enhanced `torch.compile`

To use the Enhanced `torch.compile`, simply add the `wavespeed->Compile Model+` node to your workflow after your `Load Diffusion Model` node or `Apply First Block Cache` node.
The compilation process happens the first time you run the workflow, and it takes quite a long time, but it will be cached for future runs.
You can pass different `mode` values to make it runs faster, for example `max-autotune` or `max-autotune-no-cudagraphs`.
One of the advantages of this node over the original `TorchCompileModel` node is that it works with LoRA.

It is suggested to pass `--gpu-only` when launching your `ComfyUI` if you are using this node, for example, if you are using `comfy-cli`:

```bash
comfy launch -- --gpu-only
```

If you encounter any problems with frequent compilation after changing the resolution or text prompt, you could try enabling the `dynamic` option of the `Compile Model+` node.
Or you could launch your `ComfyUI` with environment variable `TORCH_LOGS=recompiles_verbose` to debug the reason for recompilation.

**NOTE**: `torch.compile` might not be able to work with model offloading well, you could try passing `--gpu-only` when launching your `ComfyUI` to disable model offloading.

**NOTE**: `torch.compile` does not work on Windows offcially, you should not use this node if you are facing this problem, or search on Google to find out how to make it work.

**NOTE**: Compiling a model with FP8 quantization does not work on pre-Ada GPUs like RTX 3090, you should try using FP16/BF16 models or removing the compilation node.

![Usage of Enhanced `torch.compile`](./assets/usage_compile.png)

# Others

## Use with `diffusers`

Please refer to [ParaAttention](https://github.com/chengzeyi/ParaAttention) for more information.
