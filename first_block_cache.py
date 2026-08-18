import contextlib
import dataclasses
import inspect
import unittest
import sys
import weakref
from collections import defaultdict
from typing import DefaultDict, Dict, Optional

import torch
import torch.nn.functional as F


# ==============================================================================
# CACHE CONTEXT - CORRECTED VERSION
# ==============================================================================

@dataclasses.dataclass
class CacheContext:
    buffers: Dict[str, torch.Tensor] = dataclasses.field(default_factory=dict)
    cache_hits: int = 0
    cache_misses: int = 0
    # Why the misses missed. Counted because a cache that never fires is indistinguishable from
    # one that is switched off, and the two have completely different fixes.
    blocked_by_magnitude: int = 0
    blocked_by_direction: int = 0
    blocked_by_shape: int = 0
    # Similarity said yes and the caller overruled it: outside the start/end window, or over
    # max_consecutive_cache_hits. Counted separately so the reasons add up to the misses --
    # a breakdown that does not balance is one nobody can act on.
    blocked_by_limit: int = 0
    blocked_by_cold_start: int = 0
    last_similarity: bool = False
    worst_direction: float = 1.0
    # The range of relative-L1 distances actually seen. Reported so a threshold can be chosen
    # from the model's own behaviour instead of from a number that happened to suit a different
    # architecture: how far the first-block residual moves between steps depends on how much of
    # the cached stack block 0 represents. Measured here, 54-block HunyuanVideo 1.5 stays in
    # 0.02-0.40 while 5-block FLUX.2 Klein runs 0.16-0.55, so one setting cannot serve both.
    min_magnitude: float = float("inf")
    max_magnitude: float = 0.0

    @torch.compiler.disable()
    def get_buffer(self, name: str) -> Optional[torch.Tensor]:
        return self.buffers.get(name)

    @torch.compiler.disable()
    def set_buffer(self, name: str, buffer):
        # Detached and contiguous, part by part: a hidden state is a single tensor for most
        # models and a tuple of modalities for LTX-2.5.
        if buffer is None:
            return
        if isinstance(buffer, (tuple, list)):
            stored = [b.detach().contiguous() for b in buffer]
            self.buffers[name] = tuple(stored) if isinstance(buffer, tuple) else stored
        else:
            self.buffers[name] = buffer.detach().contiguous()

    def clear_buffers(self):
        self.buffers.clear()
        self.cache_hits = 0
        self.cache_misses = 0
        self.blocked_by_magnitude = 0
        self.blocked_by_direction = 0
        self.blocked_by_shape = 0
        self.blocked_by_limit = 0
        self.blocked_by_cold_start = 0
        self.last_similarity = False
        self.worst_direction = 1.0
        self.min_magnitude = float("inf")
        self.max_magnitude = 0.0


# ==============================================================================
# GLOBAL CACHE FUNCTIONS
# ==============================================================================

_current_cache_context: Optional[CacheContext] = None

# Every context handed out, held weakly. There is more than one live at a time -- the caller keeps
# a separate cache per conditioning branch, because comfy/samplers.py runs the positive and
# negative passes as separate model calls whenever their shapes differ. Freeing only the context
# that happens to be current at the end of a run would leave the others holding device memory
# until the next generation replaced them.
# Weak references rather than a WeakSet: CacheContext is a dataclass with eq=True, so Python has
# set its __hash__ to None and it cannot go in a set at all.
_live_cache_contexts: "list[weakref.ref]" = []


def _prune_cache_contexts() -> None:
    _live_cache_contexts[:] = [ref for ref in _live_cache_contexts if ref() is not None]


def create_cache_context() -> CacheContext:
    context = CacheContext()
    if len(_live_cache_contexts) > 16:
        _prune_cache_contexts()
    _live_cache_contexts.append(weakref.ref(context))
    return context


def clear_all_cache_contexts(report: bool = True) -> None:
    """Drop the buffers of every live context and detach the current one.

    Reports the tally on the way out. FBCache is only observable as "the run felt faster", so a
    run where it never fired looks exactly like a run without the node -- which is how a cache
    that had been dead for every non-LTX model went unnoticed. One line at the end says whether
    it did anything and, if not, which criterion refused.
    """
    hits = misses = magnitude = direction = shape = limit = cold = 0
    worst = 1.0
    low, high = float("inf"), 0.0
    for ref in _live_cache_contexts:
        context = ref()
        if context is None:
            continue
        hits += context.cache_hits
        misses += context.cache_misses
        magnitude += context.blocked_by_magnitude
        direction += context.blocked_by_direction
        shape += context.blocked_by_shape
        limit += context.blocked_by_limit
        cold += context.blocked_by_cold_start
        worst = min(worst, context.worst_direction)
        low = min(low, context.min_magnitude)
        high = max(high, context.max_magnitude)
        context.clear_buffers()
    if report and (hits or misses):
        reasons = []
        if magnitude:
            reasons.append(f"{magnitude} over tolerance")
        if direction:
            reasons.append(f"{direction} by direction (worst cos {worst:.4f})")
        if shape:
            reasons.append(f"{shape} shape change")
        if limit:
            reasons.append(f"{limit} vetoed by window or consecutive-hit limit")
        if cold:
            reasons.append(f"{cold} with nothing cached yet")
        detail = f" -- {', '.join(reasons)}" if reasons else ""
        print(f"[WaveSpeed] FBCache: {hits} hits, {misses} misses{detail}")
        if high > 0.0:
            print(f"[WaveSpeed] This model's step-to-step residual distance ranged "
                  f"{low:.4f} to {high:.4f}. A residual_diff_threshold near the low end caches "
                  f"rarely; near the high end it caches almost always.")
        if hits == 0 and direction and not magnitude:
            print("[WaveSpeed] Every miss was refused by the direction gate, not by your "
                  "threshold. Raising residual_diff_threshold cannot help; lower "
                  "direction_threshold (or set it to -1 to disable it).")
    _prune_cache_contexts()
    set_current_cache_context(None)


def get_current_cache_context() -> Optional[CacheContext]:
    return _current_cache_context


def set_current_cache_context(cache_context: Optional[CacheContext] = None):
    global _current_cache_context
    _current_cache_context = cache_context


@contextlib.contextmanager
def cache_context(cache_context: CacheContext):
    global _current_cache_context
    old_cache_context = _current_cache_context
    _current_cache_context = cache_context
    try:
        yield cache_context
    finally:
        _current_cache_context = old_cache_context


@torch.compiler.disable()
def get_buffer(name: str) -> Optional[torch.Tensor]:
    ctx = get_current_cache_context()
    if ctx is None:
        return None
    return ctx.get_buffer(name)


@torch.compiler.disable()
def set_buffer(name: str, buffer: torch.Tensor):
    ctx = get_current_cache_context()
    if ctx is not None:
        ctx.set_buffer(name, buffer)


# ==============================================================================
# HIDDEN STATES THAT ARE NOT A SINGLE TENSOR
# ==============================================================================
#
# Most blocks take one tensor and give one back, so residual arithmetic is plain subtraction.
# LTX-2.5 does not: BasicAVTransformerBlock takes `x: Tuple[Tensor, Tensor]` -- video and audio
# travelling together -- and returns the pair. Everything below treats a hidden state as a
# *sequence of parts*, where the ordinary case is a sequence of one, so the cache logic is
# written once and works for both.

def parts_of(state):
    """View a hidden state as a list of tensors."""
    if isinstance(state, (tuple, list)):
        return list(state)
    return [state]


def rebuild_like(reference, parts):
    """Put parts back into the shape `reference` had."""
    if isinstance(reference, tuple):
        return tuple(parts)
    if isinstance(reference, list):
        return list(parts)
    return parts[0]


def subtract_states(after, before):
    """after - before, part by part."""
    result = [a - b for a, b in zip(parts_of(after), parts_of(before))]
    return rebuild_like(after, [r.contiguous() for r in result])


def add_scaled_state(state, residual, scale: float):
    """state + residual * scale, part by part."""
    result = [s + r * scale for s, r in zip(parts_of(state), parts_of(residual))]
    return rebuild_like(state, [r.contiguous() for r in result])


def clone_state(state):
    """A copy that later in-place block updates cannot reach."""
    return rebuild_like(state, [p.clone() for p in parts_of(state)])


def leading_part(state) -> torch.Tensor:
    """The part the cache decides on.

    With a tuple the decision is made on the first element. For LTX-2.5 that is video, which
    carries nearly all of the tokens and all of the visible result; the audio stream can even be
    empty, in which case its residual is a zero-sized tensor and says nothing at all.
    """
    return parts_of(state)[0]


# ==============================================================================
# EXECUTION PATCH - COMPATIBLE WITH 0.8.2
# ==============================================================================

def patch_get_output_data():
    execution = None
    
    # Tries to import from multiple locations
    for module_name in ['execution', 'comfy.execution', 'comfy.execution_manager']:
        try:
            if module_name in sys.modules:
                execution = sys.modules[module_name]
                break
            else:
                exec_module = __import__(module_name, fromlist=[''])
                execution = exec_module
                break
        except (ImportError, AttributeError):
            continue
    
    if execution is None:
        return
    
    get_output_data = getattr(execution, "get_output_data", None)
    if get_output_data is None or getattr(get_output_data, "_wavespeed_patched", False):
        return
    
    # Wrapper that works with 2 or 3 return values
    def new_get_output_data(*args, **kwargs):
        result = get_output_data(*args, **kwargs)
        clear_all_cache_contexts()
        return result
    
    new_get_output_data._wavespeed_patched = True
    execution.get_output_data = new_get_output_data


# ==============================================================================
# SIMILARITY AND CACHE FUNCTIONS - CORRECTED VERSION
# ==============================================================================

# The direction gate's original value. Upstream (chengzeyi) compared relative L1 alone; this
# second criterion arrived with the fork's FLUX work and has been invisible ever since -- a user
# raising `residual_diff_threshold` and seeing nothing happen had no way to learn that a
# hardcoded cosine bound was refusing every hit. Kept as the default so behaviour is unchanged,
# but it is now a parameter, and -1.0 turns it off for upstream's single-criterion behaviour.
DEFAULT_DIRECTION_THRESHOLD = 0.95


@torch.compiler.disable()
def compute_tensor_similarity(t1: torch.Tensor, t2: torch.Tensor, threshold: float,
                              direction_threshold: float = DEFAULT_DIRECTION_THRESHOLD) -> bool:
    """Decide whether two first-block residuals are close enough to reuse the cached result.

    Two independent criteria, both of which must pass:
      magnitude  relative L1 distance below `threshold` (the slider)
      direction  cosine similarity above `direction_threshold`

    They mostly agree -- relative L1 already grows when the direction turns -- and the cosine
    only adds information for a rotation that leaves magnitude untouched. It is also not scale
    free: how far consecutive residuals rotate depends on the sampler's step size, so a value
    tuned on one schedule can silently forbid every hit on another.
    """
    if t1.shape != t2.shape:
        _record_similarity(None, None, threshold, direction_threshold, False)
        return False

    t1_f = t1.float()
    t2_f = t2.float()

    diff_abs = (t1_f - t2_f).abs().mean()
    base_abs = t1_f.abs().mean().clamp(min=1e-8)
    mae_relative = (diff_abs / base_abs).item()

    cos_sim = F.cosine_similarity(t1_f.flatten().unsqueeze(0),
                                  t2_f.flatten().unsqueeze(0)).item()

    magnitude_ok = mae_relative < threshold
    # <= -1.0 disables: cosine cannot go below -1, so any bound at or under it is vacuous, and
    # -1.0 is the documented "off" value. A strict < would leave -1.0 rejecting exact opposites.
    direction_ok = direction_threshold <= -1.0 or cos_sim > direction_threshold
    is_similar = magnitude_ok and direction_ok
    _record_similarity(mae_relative, cos_sim, threshold, direction_threshold, is_similar)
    return is_similar


def _record_similarity(mae, cos, threshold, direction_threshold, verdict) -> None:
    """Tally *why* the similarity test went the way it did.

    Deliberately does not touch cache_hits/cache_misses. The similarity verdict is not the final
    decision -- `validate_can_use_cache_function` can still veto it for being outside the
    start/end window or for exceeding max_consecutive_cache_hits -- so counting hits here reports
    caching that never happened. `note_cache_decision` records the outcome that was acted on.
    """
    context = get_current_cache_context()
    if context is None:
        return
    if mae is not None:
        context.min_magnitude = min(context.min_magnitude, mae)
        context.max_magnitude = max(context.max_magnitude, mae)
    context.last_similarity = bool(verdict)
    if verdict:
        return
    if mae is None:
        context.blocked_by_shape += 1
    elif mae >= threshold:
        context.blocked_by_magnitude += 1
    else:
        # Magnitude passed and it still missed, so the direction gate is the one refusing.
        context.blocked_by_direction += 1
        context.worst_direction = min(context.worst_direction, cos)


@torch.compiler.disable()
def note_cache_decision(used: bool) -> None:
    """Record the decision the caller actually acted on, after any validation veto."""
    context = get_current_cache_context()
    if context is None:
        return
    if used:
        context.cache_hits += 1
        return
    context.cache_misses += 1
    if context.last_similarity:
        # The residuals matched; the window or the consecutive-hit limit refused.
        context.blocked_by_limit += 1


@torch.compiler.disable()
def get_can_use_cache(current_first_residual: torch.Tensor, threshold: float,
                      direction_threshold: float = DEFAULT_DIRECTION_THRESHOLD) -> bool:
    """
    Determines whether to use cache based on first residual similarity.
    """
    prev_residual = get_buffer("first_hidden_states_residual")

    if prev_residual is None:
        # Nothing to compare against yet: the first decision of every sampling run, and of every
        # conditioning branch. Recorded so the reasons add up to the misses instead of leaving an
        # unexplained remainder that looks like a defect.
        context = get_current_cache_context()
        if context is not None:
            context.blocked_by_cold_start += 1
            context.last_similarity = False
        return False

    # Compared on the leading part so a tuple hidden state decides on one modality rather than
    # on an average across two that move at different rates.
    return compute_tensor_similarity(leading_part(prev_residual),
                                     leading_part(current_first_residual), threshold,
                                     direction_threshold)


@torch.compiler.disable()
def apply_cached_residual(
    hidden_states,
    current_first_residual,
    encoder_hidden_states=None
):
    """
    Applies cached residual with adaptive scale correction.
    """
    cached_residual = get_buffer("hidden_states_residual")
    prev_first_residual = get_buffer("first_hidden_states_residual")

    if cached_residual is None:
        if encoder_hidden_states is None:
            return hidden_states
        return hidden_states, encoder_hidden_states

    # Computes scale factor based on first residual change. Measured on the leading part, which
    # is the same part the hit/miss decision was made on -- a tuple hidden state must not have
    # its correction driven by a modality the decision ignored, and for LTX-2.5 the audio part
    # can be empty, which would make its RMS meaningless.
    scale_factor = 1.0
    if prev_first_residual is not None:
        previous = leading_part(prev_first_residual)
        current = leading_part(current_first_residual)
        prev_norm = previous.square().mean().sqrt().clamp(min=1e-8)
        curr_norm = current.square().mean().sqrt().clamp(min=1e-8)

        # Computes ratio, but limits to avoid explosion/collapse
        scale_factor = (curr_norm / prev_norm).item()
        scale_factor = max(0.85, min(1.15, scale_factor))

    hidden_states = add_scaled_state(hidden_states, cached_residual, scale_factor)

    if encoder_hidden_states is None:
        return hidden_states

    # Processes encoder_hidden_states if it exists
    cached_encoder_residual = get_buffer("encoder_hidden_states_residual")
    if cached_encoder_residual is not None:
        encoder_hidden_states = add_scaled_state(encoder_hidden_states,
                                                 cached_encoder_residual, scale_factor)

    return hidden_states, encoder_hidden_states


# ==============================================================================
# MODEL ARCHITECTURE DETECTION
# ==============================================================================

@dataclasses.dataclass
class ModelRoute:
    """How ApplyFBCacheOnModel will drive one model. See detect_model_route."""

    kind: str                             # "unet" | "flux" | "generic"
    description: str                      # what to print, and why this route was chosen
    target: Optional[torch.nn.Module] = None   # module the blocks live on, if not the model itself
    patch_function: Optional[object] = None    # for "unet" and "flux"
    double_blocks_name: Optional[str] = None   # for "generic"
    single_blocks_name: Optional[str] = None
    return_hidden_states_only: bool = False
    cat_hidden_states_first: bool = False
    is_non_native_ltxv: bool = False


def _accepts_single_argument(module) -> bool:
    """True if `module(x)` is a legal call: forward demands no more than one positional argument.

    Phrased as a rejection rather than a match on purpose. comfy.ops picks a Linear per weight
    format and they do not agree on a signature -- `disable_weight_init.Linear.forward` is
    `(self, *args, **kwargs)` (zero named arguments), while the class an fp8 checkpoint gets is
    `(input, *args, **kwargs)` (one). Requiring exactly one would reject the first; requiring
    isinstance(nn.Linear) would reject the second, whose MRO is Linear -> Module ->
    CastWeightBiasOp with no torch.nn.Linear in it. What must be excluded is the multi-argument
    case, HunyuanVideo's TokenRefiner(x, c, mask), and that is what this tests.
    """
    if module is None:
        return False
    forward = getattr(module, "forward", None)
    if forward is None:
        return False
    try:
        parameters = list(inspect.signature(forward).parameters.values())
    except (TypeError, ValueError):
        # C-implemented forwards have no introspectable signature; assume the simple shape.
        return True
    required = [p for p in parameters
                if p.default is inspect.Parameter.empty
                and p.kind in (inspect.Parameter.POSITIONAL_ONLY,
                               inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    return len(required) <= 1


def detect_model_route(diffusion_model) -> ModelRoute:
    """Single source of truth for how a model is dispatched. Raises ValueError if unsupported.

    Two families of route exist, and they are not interchangeable:

    "unet" and "flux" *replace* the model's forward with a rewrite that hardcodes that
    architecture's argument list. They are fast and exact for the architecture they were written
    for, and they break outright on anything else -- so the test for them has to be the arguments
    the rewrite dereferences, not the shape of the block lists. Several ComfyUI models carry
    `double_blocks` + `single_blocks` without FLUX's signature:

        HunyuanVideo, HunyuanVideo 1.5   vector_in is None, txt_in is a TokenRefiner
        Chroma, Chroma Radiance          no vector_in at all
        Hunyuan3D                        no txt_in at all (it is cond_in)

    "generic" leaves the model's own forward alone and swaps its block list for a
    CachedTransformerBlocks wrapper, so it works for anything whose blocks take
    (hidden, encoder_hidden, ...). Every model above belongs here, and did before detection
    became structural.
    """
    if diffusion_model is None:
        raise ValueError("[WaveSpeed] No diffusion model to patch")

    class_name = type(diffusion_model).__name__

    # Classic UNet: SD1.5, SDXL and descendants.
    if all(hasattr(diffusion_model, name)
           for name in ("input_blocks", "middle_block", "output_blocks")):
        return ModelRoute(kind="unet",
                          description=f"UNet architecture: {class_name}",
                          patch_function=create_patch_unet_model__forward)

    # FLUX proper: dual-stream blocks *and* embedding layers shaped the way the rewrite calls
    # them. Note the test on txt_in is its arity, not its type: comfy.ops picks a Linear
    # implementation per weight format, and the ones used for fp8 and quantized checkpoints do
    # not inherit from torch.nn.Linear at all (their MRO is Linear -> Module -> CastWeightBiasOp),
    # so an isinstance check silently sends real FLUX checkpoints down the generic path.
    # What the rewrite actually needs is `self.txt_in(txt)` with a single argument, which is what
    # separates FLUX's projection from HunyuanVideo's TokenRefiner(x, c, mask).
    if (hasattr(diffusion_model, "double_blocks") and hasattr(diffusion_model, "single_blocks")
            and hasattr(diffusion_model, "vector_in")
            and _accepts_single_argument(getattr(diffusion_model, "txt_in", None))):
        params = getattr(diffusion_model, "params", None)
        # FLUX.2 carries the same block layout but modulates globally, so the rewrite -- which
        # builds `vec` as a single tensor and unshuffles the latent by 2 -- cannot drive it; on
        # flux-2-klein it fails with "mat1 and mat2 shapes cannot be multiplied
        # (1024x512 and 128x3072)". It still fits the generic path, with one restriction.
        if getattr(params, "global_modulation", False):
            return _generic_route(diffusion_model, class_name,
                                  # FLUX.2 recomputes `vec` between the two block loops
                                  # (comfy/ldm/flux/model.py:264 calls single_stream_modulation),
                                  # so the wrapper cannot own the single blocks: it would replay
                                  # the double-stream modulation tuple against a SingleStreamBlock
                                  # that wants `mod.scale`. Cache the double stack only and let
                                  # the model run its own single blocks with its own `vec`.
                                  take_single_blocks=False)
        return ModelRoute(kind="flux",
                          description=f"FLUX architecture: {class_name}",
                          patch_function=create_patch_flux_forward)

    return _generic_route(diffusion_model, class_name)


# Sub-modules a model drives from the index of its own block loop. Swapping the block list for a
# single wrapper makes that loop run exactly once, so anything keyed on `i` fires once instead of
# at every mapped layer -- silently, and faster, which reads as a working cache:
#
#   vace_blocks     VaceWanModel injects `x += c_skip * vace_strength` at the indices in
#                   vace_layers_mapping, and the VACE blocks also chain their own state `c`
#                   across iterations. Measured on wan2.1_vace_1.3B: 1.42x with *zero* cache
#                   hits and relL2 0.59 against the unpatched model.
#   audio_injector  WanModel_S2V calls `self.audio_injector(x, i, ...)` after every block.
#
# Supporting either means rewriting that model's forward the way create_patch_flux_forward
# rewrites FLUX's -- placing the cache decision inside the real loop rather than around it. That
# is a copy of upstream code that drifts, which is exactly how the FLUX rewrite here came to be
# broken for four architectures, so these are refused rather than approximated.
INDEX_INTERLEAVED_ATTRIBUTES = ("vace_blocks", "audio_injector")


def _generic_route(diffusion_model, class_name: str, take_single_blocks: bool = True) -> ModelRoute:
    """Wrap the model's block list with CachedTransformerBlocks, leaving its forward alone.

    `take_single_blocks=False` caches only the first list and lets the model run its own
    single-stream stack. That is required whenever the model rebuilds state between the two loops,
    because CachedTransformerBlocks replays one kwargs dict across both and cannot reproduce work
    the model does in between.
    """
    # LTXVTransformer3D is a wrapper, so descend into the transformer it holds.
    target = diffusion_model
    is_non_native_ltxv = class_name == "LTXVTransformer3D"
    if is_non_native_ltxv:
        target = diffusion_model.transformer

    # The generic path replaces the block list with a single wrapper, so the model's own loop
    # runs exactly once. That is invisible as long as the loop only calls blocks -- but a loop
    # that also does index-dependent work outside the call silently loses it. VaceWanModel is the
    # clear case: comfy/ldm/wan/model.py looks up `self.vace_layers_mapping.get(i)` per iteration
    # and injects a VACE block at the mapped indices, so wrapping leaves exactly one injection
    # instead of all of them. Measured on wan2.1_vace_1.3B: 1.42x faster with *zero* cache hits
    # and relL2 0.59 against the unpatched model -- work quietly skipped, not cached.
    interleaved = next((name for name in INDEX_INTERLEAVED_ATTRIBUTES if hasattr(target, name)),
                       None)
    if interleaved:
        raise ValueError(
            f"[WaveSpeed] {class_name} drives `self.{interleaved}` from the index of its main "
            f"block loop, and this path collapses that loop to a single iteration, so those "
            f"injections would run once instead of at every mapped layer. Not supported."
        )

    # "blocks" is last so a model carrying both a specific name and a generic one keeps the
    # specific one. Wan (WanModel, CameraWanModel) keeps its stack there, and its absence from
    # this list was the only reason plain Wan was rejected outright.
    for attribute in ("layers", "transformer_blocks", "double_blocks", "joint_blocks", "blocks"):
        if hasattr(target, attribute):
            double_blocks_name = attribute
            break
    else:
        attrs = [a for a in dir(target) if not a.startswith("_")
                 and any(k in a.lower() for k in ("block", "layer", "stem", "embed", "in", "out"))]
        raise ValueError(
            f"[WaveSpeed] No supported block structure found for {class_name}\n"
            f"Detected attributes: {attrs[:15]}\n"
            f"Supported structures:\n"
            f"  - UNet: input_blocks + middle_block + output_blocks\n"
            f"  - FLUX: double_blocks + single_blocks + vector_in + Linear txt_in\n"
            f"  - generic: layers, transformer_blocks, double_blocks, joint_blocks or blocks"
        )


    single_blocks_name = ("single_blocks"
                          if take_single_blocks and hasattr(target, "single_blocks") else None)
    # Single-stream stacks hand back only the hidden states; there is no encoder stream to unpack.
    # Wan's WanAttentionBlock returns just `x`, and so do LTXV and NextDiT.
    #
    # Matched against the whole MRO, not the leaf name. `== "LTXVModel"` misses LTXAVModel, which
    # subclasses it -- that string comparison is why LTX-2.5 got neither this setting nor the
    # pre-block copy, while LTX-2.3 got both.
    ancestry = {cls.__name__ for cls in type(target).__mro__}
    hidden_only = (bool(ancestry & {"LTXVModel", "NextDiT"}) or is_non_native_ltxv
                   or double_blocks_name == "blocks")
    return ModelRoute(
        kind="generic",
        description=(f"CachedTransformerBlocks for {class_name} on '{double_blocks_name}'"
                     + (f" + '{single_blocks_name}'" if single_blocks_name else "")
                     + f", return_only={hidden_only}"),
        target=target,
        double_blocks_name=double_blocks_name,
        single_blocks_name=single_blocks_name,
        return_hidden_states_only=hidden_only,
        # Left False for every ComfyUI model, HunyuanVideo included. This flag used to be set for
        # HunyuanVideo, but comfy/ldm/hunyuan_video/model.py:416 does `torch.cat((txt, img), 1)`
        # -- text first -- exactly like flux, and the positional encoding is built from
        # `cat((txt_ids, img_ids))` to match. Concatenating image-first hands the single-stream
        # blocks a sequence whose positions no longer line up with `pe`; measured on a synthetic
        # dual-stream model that costs relL2 0.147 against the unpatched forward. HunyuanVideo 1.5
        # never showed it because that checkpoint has 54 double blocks and no single blocks, which
        # makes the cat/split a no-op round trip.
        cat_hidden_states_first=False,
        is_non_native_ltxv=is_non_native_ltxv,
    )


# ==============================================================================
# FLUX PATCH - COMPLETELY REWRITTEN VERSION
# ==============================================================================

def create_patch_flux_forward(
    model,
    *,
    residual_diff_threshold: float,
    validate_can_use_cache_function=None,
    direction_threshold: float = DEFAULT_DIRECTION_THRESHOLD,
):
    """
    Creates patch for FLUX model with corrected cache logic.
    """
    from torch import Tensor
    
    # Imports timestep_embedding from correct location
    try:
        from comfy.ldm.flux.model import timestep_embedding
    except ImportError:
        try:
            from comfy.ldm.flux.layers import timestep_embedding
        except ImportError:
            # Fallback: uses own implementation
            def timestep_embedding(timesteps, dim, max_period=10000):
                half = dim // 2
                freqs = torch.exp(
                    -torch.log(torch.tensor(max_period)) * 
                    torch.arange(start=0, end=half, dtype=torch.float32) / half
                ).to(device=timesteps.device)
                args = timesteps[:, None].float() * freqs[None]
                embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
                if dim % 2:
                    embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
                return embedding
    
    def call_remaining_blocks(
        self, blocks_replace, control, img, txt, vec, pe,
        attn_mask, ca_idx, timesteps, transformer_options
    ):
        """
        Executes blocks 1-N and returns total residual.
        """
        # Saves initial state to compute total residual
        img_initial = img.clone()
        
        extra_kwargs = {}
        if attn_mask is not None:
            extra_kwargs["attn_mask"] = attn_mask
        
        # Double blocks (starting from index 1)
        for i, block in enumerate(self.double_blocks):
            if i < 1:
                continue
            
            if ("double_block", i) in blocks_replace:
                def block_wrap(args):
                    out = {}
                    out["img"], out["txt"] = block(
                        img=args["img"], txt=args["txt"], 
                        vec=args["vec"], pe=args["pe"], 
                        **extra_kwargs
                    )
                    return out
                
                out = blocks_replace[("double_block", i)](
                    {"img": img, "txt": txt, "vec": vec, "pe": pe, **extra_kwargs},
                    {"original_block": block_wrap, "transformer_options": transformer_options}
                )
                txt = out["txt"]
                img = out["img"]
            else:
                img, txt = block(img=img, txt=txt, vec=vec, pe=pe, **extra_kwargs)
            
            # Controlnet
            if control is not None:
                control_i = control.get("input")
                if i < len(control_i):
                    add = control_i[i]
                    if add is not None:
                        img = img + add
            
            # PuLID
            if getattr(self, "pulid_data", {}):
                if i % self.pulid_double_interval == 0:
                    for _, node_data in self.pulid_data.items():
                        if torch.any((node_data['sigma_start'] >= timesteps) & 
                                   (timesteps >= node_data['sigma_end'])):
                            img = img + node_data['weight'] * self.pulid_ca[ca_idx](
                                node_data['embedding'], img
                            )
                    ca_idx += 1
        
        # Concatenates for single blocks
        img = torch.cat((txt, img), 1)
        
        # Single blocks
        for i, block in enumerate(self.single_blocks):
            if ("single_block", i) in blocks_replace:
                def block_wrap(args):
                    out = {}
                    out["img"] = block(args["img"], vec=args["vec"], pe=args["pe"], **extra_kwargs)
                    return out
                
                out = blocks_replace[("single_block", i)](
                    {"img": img, "vec": vec, "pe": pe, **extra_kwargs},
                    {"original_block": block_wrap, "transformer_options": transformer_options}
                )
                img = out["img"]
            else:
                img = block(img, vec=vec, pe=pe, **extra_kwargs)
            
            # Controlnet
            if control is not None:
                control_o = control.get("output")
                if i < len(control_o):
                    add = control_o[i]
                    if add is not None:
                        img[:, txt.shape[1]:, ...] = img[:, txt.shape[1]:, ...] + add
            
            # PuLID
            if getattr(self, "pulid_data", {}):
                real_img, txt_part = img[:, txt.shape[1]:, ...], img[:, :txt.shape[1], ...]
                if i % self.pulid_single_interval == 0:
                    for _, node_data in self.pulid_data.items():
                        if torch.any((node_data['sigma_start'] >= timesteps) & 
                                   (timesteps >= node_data['sigma_end'])):
                            real_img = real_img + node_data['weight'] * self.pulid_ca[ca_idx](
                                node_data['embedding'], real_img
                            )
                    ca_idx += 1
                img = torch.cat((txt_part, real_img), 1)
        
        # Extracts only image part
        img = img[:, txt.shape[1]:, ...]
        img = img.contiguous()
        
        # Computes total residual: (final output) - (input after block 0)
        residual = img - img_initial
        residual = residual.contiguous()
        
        return img, residual
    
    def forward(
        self,
        img: Tensor,
        timesteps: Tensor,
        **kwargs
    ) -> Tensor:
        """
        Modified forward with intelligent caching.
        """
        # Extracts arguments
        txt = kwargs.get("txt") or kwargs.get("context")
        y = kwargs.get("y")
        guidance = kwargs.get("guidance")
        control = kwargs.get("control")
        transformer_options = kwargs.get("transformer_options", {})
        attn_mask = kwargs.get("attn_mask")
        img_ids = kwargs.get("img_ids")
        txt_ids = kwargs.get("txt_ids")
        
        # `y` is only required when the model actually has a vector_in to feed it to. FLUX
        # variants built with vec_in_dim=None set self.vector_in to None and skip it, exactly as
        # comfy/ldm/flux/model.py does, so demanding `y` here would reject a valid FLUX.
        if txt is None:
            raise ValueError("[WaveSpeed] Missing required argument: txt")
        if y is None and getattr(self, "vector_in", None) is not None:
            raise ValueError("[WaveSpeed] Missing required argument: y")
        
        patches_replace = transformer_options.get("patches_replace", {})
        
        # Packing logic for 4D tensors
        is_packed = False
        unpack_params = None
        
        if img.ndim == 4 and img_ids is None:
            is_packed = True
            b, c, h, w = img.shape
            
            # Adds padding if dimensions are odd (not divisible by 2)
            pad_h = h % 2
            pad_w = w % 2
            
            if pad_h != 0 or pad_w != 0:
                img = F.pad(img, (0, pad_w, 0, pad_h), mode='reflect')
            
            img = F.pixel_unshuffle(img, 2)
            b, c_packed, h_packed, w_packed = img.shape
            
            # Always includes pad_h and pad_w in tuple (even if they are 0)
            unpack_params = (b, c, h, w, c_packed, h_packed, w_packed, pad_h, pad_w)
            
            # Creates IDs
            img_ids = torch.zeros(h_packed, w_packed, 3, device=img.device, dtype=img.dtype)
            img_ids[..., 1] = img_ids[..., 1] + torch.arange(h_packed, device=img.device, dtype=img.dtype)[:, None]
            img_ids[..., 2] = img_ids[..., 2] + torch.arange(w_packed, device=img.device, dtype=img.dtype)[None, :]
            img_ids = img_ids.reshape(1, h_packed * w_packed, 3).repeat(b, 1, 1)
            
            if txt_ids is None:
                b_txt, l, c_txt = txt.shape
                txt_ids = torch.zeros(b_txt, l, 3, device=txt.device, dtype=txt.dtype)
            
            img = img.permute(0, 2, 3, 1).reshape(b, h_packed * w_packed, c_packed)
        
        # Embeddings
        img = self.img_in(img)
        vec = self.time_in(timestep_embedding(timesteps, 256).to(img.dtype))
        
        if self.params.guidance_embed:
            if guidance is None:
                raise ValueError("[WaveSpeed] Guidance required for guidance_embed model")
            vec = vec + self.guidance_in(timestep_embedding(guidance, 256).to(img.dtype))
        
        if getattr(self, "vector_in", None) is not None:
            vec = vec + self.vector_in(y[:, :self.params.vec_in_dim])
        txt = self.txt_in(txt)
        
        ids = torch.cat((txt_ids, img_ids), dim=1)
        pe = self.pe_embedder(ids)
        
        ca_idx = 0
        extra_kwargs = {}
        if attn_mask is not None:
            extra_kwargs["attn_mask"] = attn_mask
        
        blocks_replace = patches_replace.get("dit", {})
        
        # EXECUTES ONLY BLOCK 0
        img_before_block0 = img.clone()
        
        for i, block in enumerate(self.double_blocks):
            if i >= 1:
                break
            
            if ("double_block", i) in blocks_replace:
                def block_wrap(args):
                    out = {}
                    out["img"], out["txt"] = block(
                        img=args["img"], txt=args["txt"],
                        vec=args["vec"], pe=args["pe"],
                        **extra_kwargs
                    )
                    return out
                
                out = blocks_replace[("double_block", i)](
                    {"img": img, "txt": txt, "vec": vec, "pe": pe, **extra_kwargs},
                    {"original_block": block_wrap, "transformer_options": transformer_options}
                )
                txt = out["txt"]
                img = out["img"]
            else:
                img, txt = block(img=img, txt=txt, vec=vec, pe=pe, **extra_kwargs)
            
            # Controlnet in block 0
            if control is not None:
                control_i = control.get("input")
                if i < len(control_i):
                    add = control_i[i]
                    if add is not None:
                        img = img + add
            
            # PuLID in block 0
            if getattr(self, "pulid_data", {}):
                if i % self.pulid_double_interval == 0:
                    for _, node_data in self.pulid_data.items():
                        if torch.any((node_data['sigma_start'] >= timesteps) & 
                                   (timesteps >= node_data['sigma_end'])):
                            img = img + node_data['weight'] * self.pulid_ca[ca_idx](
                                node_data['embedding'], img
                            )
                    ca_idx += 1
        
        # Computes block 0 residual
        first_residual = img - img_before_block0
        first_residual = first_residual.contiguous()
        
        # Decides whether to use cache
        can_use_cache = get_can_use_cache(first_residual, residual_diff_threshold, direction_threshold)
        
        if validate_can_use_cache_function:
            can_use_cache = validate_can_use_cache_function(can_use_cache)
        note_cache_decision(can_use_cache)
        
        # Graph break for PyTorch
        torch._dynamo.graph_break()
        
        if can_use_cache:
            # CACHE HIT: Applies cached residual with scale correction
            img = apply_cached_residual(img, first_residual)
            
            ctx = get_current_cache_context()
            if ctx:
                ctx.cache_hits += 1
        else:
            # CACHE MISS: Executes remaining blocks and saves to cache
            img, total_residual = call_remaining_blocks(
                self, blocks_replace, control, img, txt, vec, pe,
                attn_mask, ca_idx, timesteps, transformer_options
            )
            
            set_buffer("first_hidden_states_residual", first_residual)
            set_buffer("hidden_states_residual", total_residual)
            
            ctx = get_current_cache_context()
            if ctx:
                ctx.cache_misses += 1
        
        torch._dynamo.graph_break()
        
        # Final layer
        img = self.final_layer(img, vec)
        
        # Unpacking if necessary
        if is_packed and unpack_params:
            b, c, h, w, c_packed, h_packed, w_packed, pad_h, pad_w = unpack_params
            img = img.reshape(b, h_packed, w_packed, c_packed)
            img = img.permute(0, 3, 1, 2)
            img = F.pixel_shuffle(img, 2)
            
            # Removes padding if it was added
            if pad_h != 0 or pad_w != 0:
                img = img[:, :, :h, :w]
        
        return img
    
    new_forward = forward.__get__(model)
    
    @contextlib.contextmanager
    def patch_forward_context():
        with unittest.mock.patch.object(model, "forward", new_forward):
            yield
    
    return patch_forward_context


# ==============================================================================
# UNET PATCH (For SD1.5/SDXL)
# ==============================================================================

def create_patch_unet_model__forward(
    model,
    *,
    residual_diff_threshold: float,
    validate_can_use_cache_function=None,
    direction_threshold: float = DEFAULT_DIRECTION_THRESHOLD,
):
    """
    Patch for UNet models (SD 1.5, SDXL, etc).
    """
    from comfy.ldm.modules.diffusionmodules.openaimodel import (
        timestep_embedding, forward_timestep_embed, apply_control
    )
    
    def call_remaining_blocks(
        self, transformer_options, control, transformer_patches,
        hs, h, *args, **kwargs
    ):
        h_initial = h.clone()
        
        for id, module in enumerate(self.input_blocks):
            if id < 2:
                continue
            
            transformer_options["block"] = ("input", id)
            h = forward_timestep_embed(module, h, *args, **kwargs)
            h = apply_control(h, control, 'input')
            
            if "input_block_patch" in transformer_patches:
                patch = transformer_patches["input_block_patch"]
                for p in patch:
                    h = p(h, transformer_options)
            
            hs.append(h)
            
            if "input_block_patch_after_skip" in transformer_patches:
                patch = transformer_patches["input_block_patch_after_skip"]
                for p in patch:
                    h = p(h, transformer_options)
        
        transformer_options["block"] = ("middle", 0)
        if self.middle_block is not None:
            h = forward_timestep_embed(self.middle_block, h, *args, **kwargs)
        h = apply_control(h, control, 'middle')
        
        for id, module in enumerate(self.output_blocks):
            transformer_options["block"] = ("output", id)
            hsp = hs.pop()
            hsp = apply_control(hsp, control, 'output')
            
            if "output_block_patch" in transformer_patches:
                patch = transformer_patches["output_block_patch"]
                for p in patch:
                    h, hsp = p(h, hsp, transformer_options)
            
            h = torch.cat([h, hsp], dim=1)
            del hsp
            
            output_shape = hs[-1].shape if len(hs) > 0 else None
            h = forward_timestep_embed(module, h, *args, output_shape, **kwargs)
        
        residual = h - h_initial
        return h, residual.contiguous()
    
    def unet_model__forward(
        self, x, timesteps=None, context=None, y=None,
        control=None, transformer_options={}, **kwargs
    ):
        transformer_options["original_shape"] = list(x.shape)
        transformer_options["transformer_index"] = 0
        transformer_patches = transformer_options.get("patches", {})
        
        num_video_frames = kwargs.get("num_video_frames", self.default_num_video_frames)
        image_only_indicator = kwargs.get("image_only_indicator", None)
        time_context = kwargs.get("time_context", None)
        
        assert (y is not None) == (self.num_classes is not None), \
            "must specify y if and only if the model is class-conditional"
        
        hs = []
        t_emb = timestep_embedding(timesteps, self.model_channels, repeat_only=False).to(x.dtype)
        emb = self.time_embed(t_emb)
        
        if "emb_patch" in transformer_patches:
            patch = transformer_patches["emb_patch"]
            for p in patch:
                emb = p(emb, self.model_channels, transformer_options)
        
        if self.num_classes is not None:
            assert y.shape[0] == x.shape[0]
            emb = emb + self.label_emb(y)
        
        can_use_cache = False
        h = x
        
        for id, module in enumerate(self.input_blocks):
            if id >= 2:
                break
            
            transformer_options["block"] = ("input", id)
            
            if id == 1:
                h_before = h.clone()
            
            h = forward_timestep_embed(
                module, h, emb, context, transformer_options,
                time_context=time_context, num_video_frames=num_video_frames,
                image_only_indicator=image_only_indicator
            )
            h = apply_control(h, control, 'input')
            
            if "input_block_patch" in transformer_patches:
                patch = transformer_patches["input_block_patch"]
                for p in patch:
                    h = p(h, transformer_options)
            
            hs.append(h)
            
            if "input_block_patch_after_skip" in transformer_patches:
                patch = transformer_patches["input_block_patch_after_skip"]
                for p in patch:
                    h = p(h, transformer_options)
            
            if id == 1:
                first_residual = (h - h_before).contiguous()
                can_use_cache = get_can_use_cache(first_residual, residual_diff_threshold, direction_threshold)
                
                if validate_can_use_cache_function:
                    can_use_cache = validate_can_use_cache_function(can_use_cache)
                note_cache_decision(can_use_cache)
                
                if not can_use_cache:
                    set_buffer("first_hidden_states_residual", first_residual)
                
                del first_residual, h_before
        
        torch._dynamo.graph_break()
        
        if can_use_cache:
            # Note: UNet does not use encoder_hidden_states in cache
            h = apply_cached_residual(h, get_buffer("first_hidden_states_residual"))
        else:
            h, residual = call_remaining_blocks(
                self, transformer_options, control, transformer_patches,
                hs, h, emb, context, transformer_options,
                time_context=time_context, num_video_frames=num_video_frames,
                image_only_indicator=image_only_indicator
            )
            set_buffer("hidden_states_residual", residual)
        
        torch._dynamo.graph_break()
        
        h = h.type(x.dtype)
        
        if self.predict_codebook_ids:
            return self.id_predictor(h)
        else:
            return self.out(h)
    
    new__forward = unet_model__forward.__get__(model)
    
    @contextlib.contextmanager
    def patch__forward():
        with unittest.mock.patch.object(model, "_forward", new__forward):
            yield
    
    return patch__forward


# ==============================================================================
# Z-IMAGE TURBO PATCH (S3-DiT Single-Stream Architecture)
# ==============================================================================

def create_patch_zimage_forward(
    model,
    *,
    residual_diff_threshold: float,
    validate_can_use_cache_function=None,
    direction_threshold: float = DEFAULT_DIRECTION_THRESHOLD,
):
    """
    Creates patch for Z-Image Turbo model (S3-DiT architecture) with cache logic.
    Unlike FLUX's dual-stream, Z-Image uses unified single-stream processing.
    """
    from torch import Tensor
    
    # Import timestep_embedding
    try:
        from comfy.ldm.flux.model import timestep_embedding
    except ImportError:
        try:
            from comfy.ldm.flux.layers import timestep_embedding
        except ImportError:
            def timestep_embedding(timesteps, dim, max_period=10000):
                half = dim // 2
                freqs = torch.exp(
                    -torch.log(torch.tensor(max_period)) * 
                    torch.arange(start=0, end=half, dtype=torch.float32) / half
                ).to(device=timesteps.device)
                args = timesteps[:, None].float() * freqs[None]
                embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
                if dim % 2:
                    embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
                return embedding
    
    def call_remaining_blocks(
        self, tokens, vec, pe, timesteps, 
        transformer_options, blocks_replace
    ):
        """
        Executes transformer blocks 1-N for S3-DiT and returns total residual.
        All modalities (text, image, semantic) are already concatenated in tokens.
        """
        # Saves initial state to compute total residual
        tokens_initial = tokens.clone()
        
        # S3-DiT processes all tokens in a unified stream through 30 blocks
        for i in range(1, len(self.transformer_blocks)):
            block = self.transformer_blocks[i]
            
            # Check if there's a custom block replacement
            if ("transformer_block", i) in blocks_replace:
                def block_wrap(args):
                    out = {}
                    out["tokens"] = block(
                        args["tokens"], 
                        vec=args["vec"], 
                        pe=args["pe"]
                    )
                    return out
                
                out = blocks_replace[("transformer_block", i)](
                    {"tokens": tokens, "vec": vec, "pe": pe},
                    {"original_block": block_wrap, "transformer_options": transformer_options}
                )
                tokens = out["tokens"]
            else:
                # Standard forward through transformer block
                # Z-Image blocks use: tokens, vec (timestep conditioning), pe (3D RoPE)
                tokens = block(tokens, vec=vec, pe=pe)
        
        tokens = tokens.contiguous()
        
        # Computes total residual: (final output) - (input after block 0)
        residual = tokens - tokens_initial
        residual = residual.contiguous()
        
        return tokens, residual
    
    def forward(
        self,
        x: Tensor,
        timesteps: Tensor,
        **kwargs
    ) -> Tensor:
        """
        Modified forward for Z-Image S3-DiT with intelligent caching.
        """
        # Extract arguments
        context = kwargs.get("context")  # Text embeddings
        y = kwargs.get("y")  # Additional conditioning (if any)
        transformer_options = kwargs.get("transformer_options", {})
        
        if context is None:
            raise ValueError("[WaveSpeed] Missing required argument: context (text embeddings)")
        
        patches_replace = transformer_options.get("patches_replace", {})
        blocks_replace = patches_replace.get("dit", {})
        
        # Z-Image doesn't use pixel_unshuffle like FLUX
        # Input x is already in latent space from VAE encoder
        # Shape: (batch, channels, height, width) -> needs to be flattened to tokens
        
        batch_size, channels, height, width = x.shape
        
        # Process modality-specific stems (text and image)
        # In Z-Image: lightweight 2-block transformers per modality for initial alignment
        if hasattr(self, 'img_stem'):
            img_tokens = self.img_stem(x)  # Image modality stem
        else:
            # Fallback: flatten and project
            img_tokens = x.flatten(2).transpose(1, 2)  # (B, H*W, C)
            img_tokens = self.img_in(img_tokens) if hasattr(self, 'img_in') else img_tokens
        
        if hasattr(self, 'text_stem'):
            text_tokens = self.text_stem(context)  # Text modality stem
        else:
            text_tokens = self.txt_in(context) if hasattr(self, 'txt_in') else context
        
        # Concatenate all modalities into single token sequence (S3-DiT key feature)
        # Order: [text_tokens, img_tokens] or [text_tokens, semantic_tokens, img_tokens]
        tokens = torch.cat([text_tokens, img_tokens], dim=1)
        
        # Timestep conditioning (vec)
        # Z-Image uses similar timestep embedding to FLUX
        if hasattr(self, 'time_in'):
            vec = self.time_in(timestep_embedding(timesteps, 256).to(tokens.dtype))
        else:
            vec = timesteps  # Fallback
        
        # Add y conditioning if present (class labels, guidance scale, etc)
        if y is not None and hasattr(self, 'vector_in'):
            vec = vec + self.vector_in(y)
        
        # 3D RoPE position encoding (unique to Z-Image)
        # Encodes: modality type, spatial position (x/y for image), temporal (for text)
        if hasattr(self, 'pe_embedder'):
            # Create position IDs for concatenated sequence
            text_len = text_tokens.shape[1]
            img_len = img_tokens.shape[1]
            
            # Position IDs: [modality_id, spatial_x, spatial_y]
            pos_ids = torch.zeros(batch_size, text_len + img_len, 3, 
                                 device=tokens.device, dtype=tokens.dtype)
            
            # Text positions: modality=0, spatial positions based on sequence
            pos_ids[:, :text_len, 0] = 0  # Text modality
            pos_ids[:, :text_len, 1] = torch.arange(text_len, device=tokens.device).float()
            
            # Image positions: modality=1, spatial x/y from grid
            pos_ids[:, text_len:, 0] = 1  # Image modality
            img_h, img_w = height, width
            y_pos = torch.arange(img_h, device=tokens.device).repeat_interleave(img_w)
            x_pos = torch.arange(img_w, device=tokens.device).repeat(img_h)
            pos_ids[:, text_len:, 1] = y_pos.float()
            pos_ids[:, text_len:, 2] = x_pos.float()
            
            pe = self.pe_embedder(pos_ids)
        else:
            pe = None
        
        # EXECUTE ONLY BLOCK 0
        tokens_before_block0 = tokens.clone()
        
        block0 = self.transformer_blocks[0]
        
        if ("transformer_block", 0) in blocks_replace:
            def block_wrap(args):
                out = {}
                out["tokens"] = block0(args["tokens"], vec=args["vec"], pe=args["pe"])
                return out
            
            out = blocks_replace[("transformer_block", 0)](
                {"tokens": tokens, "vec": vec, "pe": pe},
                {"original_block": block_wrap, "transformer_options": transformer_options}
            )
            tokens = out["tokens"]
        else:
            tokens = block0(tokens, vec=vec, pe=pe)
        
        # Compute block 0 residual
        first_residual = tokens - tokens_before_block0
        first_residual = first_residual.contiguous()
        
        # Decide whether to use cache
        can_use_cache = get_can_use_cache(first_residual, residual_diff_threshold, direction_threshold)
        
        if validate_can_use_cache_function:
            can_use_cache = validate_can_use_cache_function(can_use_cache)
        note_cache_decision(can_use_cache)
        
        # Graph break for PyTorch
        torch._dynamo.graph_break()
        
        if can_use_cache:
            # CACHE HIT: Apply cached residual with scale correction
            tokens = apply_cached_residual(tokens, first_residual)
            
            ctx = get_current_cache_context()
            if ctx:
                ctx.cache_hits += 1
        else:
            # CACHE MISS: Execute remaining blocks and save to cache
            tokens, total_residual = call_remaining_blocks(
                self, tokens, vec, pe, timesteps, 
                transformer_options, blocks_replace
            )
            
            set_buffer("first_hidden_states_residual", first_residual)
            set_buffer("hidden_states_residual", total_residual)
            
            ctx = get_current_cache_context()
            if ctx:
                ctx.cache_misses += 1
        
        torch._dynamo.graph_break()
        
        # Final layer - projects tokens back to image space
        if hasattr(self, 'final_layer'):
            tokens = self.final_layer(tokens, vec)
        
        # Extract only image tokens (remove text/semantic tokens)
        img_tokens_only = tokens[:, text_tokens.shape[1]:, :]
        
        # Reshape back to spatial dimensions
        output = img_tokens_only.transpose(1, 2).reshape(batch_size, -1, height, width)
        
        return output
    
    new_forward = forward.__get__(model)
    
    @contextlib.contextmanager
    def patch_forward_context():
        with unittest.mock.patch.object(model, "forward", new_forward):
            yield
    
    return patch_forward_context


# ==============================================================================
# CACHEDTRANSFORMERBLOCKS CLASS (For backward compatibility with old code)
# ==============================================================================

# Kwargs accepted by a double-stream block and rejected by the single-stream blocks that follow
# it. CachedTransformerBlocks receives one kwargs dict -- whatever the model passed to its double
# blocks -- and forwards it unchanged to both loops, so anything double-only has to be dropped in
# between. HunyuanVideo splits its modulation dims per stream (`modulation_dims_img` /
# `modulation_dims_txt`) and its SingleStreamBlock takes a single `modulation_dims`, which is
# exactly the TypeError fixed upstream in #120 and lost in a later rewrite.
DOUBLE_BLOCK_ONLY_KWARGS = ("modulation_dims_img", "modulation_dims_txt")


def strip_double_block_only_kwargs(kwargs: dict) -> dict:
    """Return kwargs without the double-stream-only entries, leaving the caller's dict intact."""
    if not any(name in kwargs for name in DOUBLE_BLOCK_ONLY_KWARGS):
        return kwargs
    return {k: v for k, v in kwargs.items() if k not in DOUBLE_BLOCK_ONLY_KWARGS}


class CachedTransformerBlocks(torch.nn.Module):
    """
    Legacy class for backward compatibility with old wavespeed code.
    Use create_patch_flux_forward or create_patch_unet_model__forward for new projects.
    """
    def __init__(
        self,
        transformer_blocks,
        single_transformer_blocks=None,
        *,
        residual_diff_threshold,
        validate_can_use_cache_function=None,
        return_hidden_states_first=True,
        accept_hidden_states_first=True,
        cat_hidden_states_first=False,
        return_hidden_states_only=False,
        direction_threshold=DEFAULT_DIRECTION_THRESHOLD,
        clone_original_hidden_states=None,
    ):
        # `clone_original_hidden_states` is accepted so existing callers keep working, and
        # ignored. Copying the pre-block state is what makes the first residual meaningful at
        # all, so it is now unconditional; leaving it off silently produced a zero residual and
        # a cache that never fired. See the comment in forward().
        super().__init__()
        self.transformer_blocks = transformer_blocks
        self.single_transformer_blocks = single_transformer_blocks
        self.residual_diff_threshold = residual_diff_threshold
        self.validate_can_use_cache_function = validate_can_use_cache_function
        self.return_hidden_states_first = return_hidden_states_first
        self.accept_hidden_states_first = accept_hidden_states_first
        self.cat_hidden_states_first = cat_hidden_states_first
        self.return_hidden_states_only = return_hidden_states_only
        self.direction_threshold = direction_threshold

    def forward(self, *args, **kwargs):
        # Simplified implementation - use patch functions above for production
        img_arg_name = None
        if "img" in kwargs: img_arg_name = "img"
        elif "hidden_states" in kwargs: img_arg_name = "hidden_states"
        
        txt_arg_name = None
        if "txt" in kwargs: txt_arg_name = "txt"
        elif "context" in kwargs: txt_arg_name = "context"
        elif "encoder_hidden_states" in kwargs: txt_arg_name = "encoder_hidden_states"

        # Record *how* each stream arrived, not just its value. Rebuilding the call positionally
        # is only safe when the block's second parameter really is the text stream, and that is
        # not general: Wan's WanAttentionBlock is forward(x, e, freqs, context, ...) and the model
        # calls it as block(x, e=..., context=...), so handing the context back in second place
        # would silently deliver it as the modulation `e`. Passing each stream back under the name
        # it came in with -- or positionally if that is how it came -- works for every convention
        # in the tree: img/txt (FLUX, HunyuanVideo), hidden_states/encoder_hidden_states
        # (diffusers), and x + context= (Wan).
        # Some blocks have no second stream to take. LTX-2.5's takes one `x` -- itself a
        # (video, audio) tuple -- and reaches its text through v_context/a_context keywords that
        # never move, so there is nothing for the wrapper to thread. Popping kwargs[None] there
        # was a TypeError; carrying `has_encoder` instead lets the same code drive both.
        img_positional = txt_positional = False
        has_encoder = True
        if self.accept_hidden_states_first:
            if args: img = args[0]; args = args[1:]; img_positional = True
            else: img = kwargs.pop(img_arg_name)
            if args: txt = args[0]; args = args[1:]; txt_positional = True
            elif txt_arg_name is not None: txt = kwargs.pop(txt_arg_name)
            else: txt = None; has_encoder = False
        else:
            if args: txt = args[0]; args = args[1:]; txt_positional = True
            elif txt_arg_name is not None: txt = kwargs.pop(txt_arg_name)
            else: txt = None; has_encoder = False
            if args: img = args[0]; args = args[1:]; img_positional = True
            else: img = kwargs.pop(img_arg_name)

        hidden_states = img
        encoder_hidden_states = txt

        # Spatiotemporal Guidance perturbs specific block indices (LTX passes
        # `stg_self_attn_blocks` through transformer_options and rewrites the options for those
        # blocks only). This wrapper stands in for the whole list at once and has no way to
        # reproduce a per-index change, so when STG is on it runs every block plainly and skips
        # caching altogether. Losing the speedup is the correct trade against losing the effect.
        options = kwargs.get("transformer_options") or {}
        stg_active = bool(options.get("stg_self_attn_blocks"))

        def call_block(block, hidden, encoder):
            """Invoke one block the same shape the model invoked it."""
            streams = [(hidden, img_arg_name, img_positional)]
            if has_encoder:
                streams.append((encoder, txt_arg_name, txt_positional))
                if not self.accept_hidden_states_first:
                    streams.reverse()
            leading, call_kwargs = [], dict(kwargs)
            for value, name, positional in streams:
                if positional or name is None:
                    leading.append(value)
                else:
                    call_kwargs[name] = value
            return block(*leading, *args, **call_kwargs)

        self._call_block = call_block

        # Execution without cache if threshold <= 0, or if STG needs per-index behaviour we
        # cannot reproduce from inside a wrapper that stands in for the whole list.
        if self.residual_diff_threshold <= 0.0 or stg_active:
            for block in self.transformer_blocks:
                hidden_states = call_block(block, hidden_states, encoder_hidden_states)

                if not self.return_hidden_states_only:
                    hidden_states, encoder_hidden_states = hidden_states
                    if not self.return_hidden_states_first: 
                        hidden_states, encoder_hidden_states = encoder_hidden_states, hidden_states
            
            if self.single_transformer_blocks is not None:
                hidden_states = torch.cat(
                    [hidden_states, encoder_hidden_states] if self.cat_hidden_states_first 
                    else [encoder_hidden_states, hidden_states], 
                    dim=1
                )
                kwargs = strip_double_block_only_kwargs(kwargs)
                for block in self.single_transformer_blocks:
                    hidden_states = block(hidden_states, *args, **kwargs)
                # Undo the concatenation the same way round it was made. This used to slice off a
                # leading `encoder_hidden_states` unconditionally, which is only correct when the
                # encoder stream went first -- with cat_hidden_states_first the image stream is at
                # the front and the slice returned the tail of the image plus the whole encoder.
                if self.cat_hidden_states_first:
                    hidden_states = hidden_states[:, :hidden_states.shape[1]
                                                  - encoder_hidden_states.shape[1]]
                else:
                    hidden_states = hidden_states[:, encoder_hidden_states.shape[1]:]

            if self.return_hidden_states_only: 
                return hidden_states
            return (
                (hidden_states, encoder_hidden_states) if self.return_hidden_states_first 
                else (encoder_hidden_states, hidden_states)
            )

        # Execution with cache
        #
        # The clone is not optional. FBCache's entire decision rests on
        #     first_residual = (output of block 0) - (input to block 0)
        # and ComfyUI's DoubleStreamBlock updates its input in place -- `img += ...` at
        # comfy/ldm/flux/layers.py:246 -- returning the very object it was handed. Aliasing the
        # "original" to that object therefore makes the subtraction x - x, so first_residual is
        # exactly zero on every step.
        #
        # Zero is the worst possible value here, because it fails *quietly*: relative MAE becomes
        # 0 / clamp(0) = 0, which passes any threshold, while cosine_similarity of a null vector
        # is 0, which fails the hardcoded 0.95 gate. The cache reports a miss forever, the output
        # stays bit-identical to the unpatched model, and nothing raises. `clone_original_hidden_states`
        # was gated on model_class_name == "LTXVModel", so every other in-place model -- HunyuanVideo,
        # HunyuanVideo 1.5, and anything else built on flux's blocks -- silently did nothing.
        #
        # The copy is one hidden-states tensor per sampler step, which is noise next to a
        # transformer block, and the flag has no correct "off" setting, so it no longer selects.
        original_hidden_states = clone_state(hidden_states)

        first_block = self.transformer_blocks[0]
        hidden_states = call_block(first_block, hidden_states, encoder_hidden_states)

        if not self.return_hidden_states_only:
            hidden_states, encoder_hidden_states = hidden_states
            if not self.return_hidden_states_first: 
                hidden_states, encoder_hidden_states = encoder_hidden_states, hidden_states
        
        first_residual = subtract_states(hidden_states, original_hidden_states)
        
        can_use = get_can_use_cache(first_residual, self.residual_diff_threshold,
                                self.direction_threshold)
        if self.validate_can_use_cache_function:
            can_use = self.validate_can_use_cache_function(can_use)
        note_cache_decision(can_use)
        
        torch._dynamo.graph_break()
        
        if can_use:
            result = apply_cached_residual(hidden_states, first_residual, encoder_hidden_states)
            # Decided by whether an encoder stream was passed, not by whether the result happens
            # to be a tuple: with a tuple hidden state (LTX-2.5's video+audio pair) an isinstance
            # check unpacks the two modalities into (hidden, encoder) and throws the audio away.
            if encoder_hidden_states is None:
                hidden_states = result
            else:
                hidden_states, encoder_hidden_states = result
        else:
            set_buffer("first_hidden_states_residual", first_residual)
            hidden_states, encoder_hidden_states, hr, er = self.call_remaining_transformer_blocks(
                hidden_states, encoder_hidden_states, *args, txt_arg_name=txt_arg_name, **kwargs
            )
            set_buffer("hidden_states_residual", hr)
            if er is not None: 
                set_buffer("encoder_hidden_states_residual", er)
        
        torch._dynamo.graph_break()
        
        if self.return_hidden_states_only: 
            return hidden_states
        return (
            (hidden_states, encoder_hidden_states) if self.return_hidden_states_first 
            else (encoder_hidden_states, hidden_states)
        )

    def call_remaining_transformer_blocks(self, hidden_states, encoder_hidden_states, *args, txt_arg_name=None, **kwargs):
        # Same aliasing hazard as in forward(): these two are the reference points for the
        # residuals that get cached, and blocks that update in place would zero them out.
        original_hidden_states = clone_state(hidden_states)
        original_encoder_hidden_states = (
            clone_state(encoder_hidden_states) if encoder_hidden_states is not None
            else None
        )

        for block in self.transformer_blocks[1:]:
            hidden_states = self._call_block(block, hidden_states, encoder_hidden_states)

            if not self.return_hidden_states_only:
                hidden_states, encoder_hidden_states = hidden_states
                if not self.return_hidden_states_first: 
                    hidden_states, encoder_hidden_states = encoder_hidden_states, hidden_states
        
        if self.single_transformer_blocks is not None:
            hidden_states = torch.cat(
                [hidden_states, encoder_hidden_states] if self.cat_hidden_states_first 
                else [encoder_hidden_states, hidden_states], 
                dim=1
            )
            kwargs = strip_double_block_only_kwargs(kwargs)
            for block in self.single_transformer_blocks:
                hidden_states = block(hidden_states, *args, **kwargs)

            if self.cat_hidden_states_first:
                hidden_states, encoder_hidden_states = hidden_states.split(
                    [hidden_states.shape[1] - encoder_hidden_states.shape[1], encoder_hidden_states.shape[1]], 
                    dim=1
                )
            else:
                encoder_hidden_states, hidden_states = hidden_states.split(
                    [encoder_hidden_states.shape[1], hidden_states.shape[1] - encoder_hidden_states.shape[1]], 
                    dim=1
                )

        res_h = subtract_states(hidden_states, original_hidden_states)
        res_e = (subtract_states(encoder_hidden_states, original_encoder_hidden_states)
                 if encoder_hidden_states is not None else None)
        
        return hidden_states, encoder_hidden_states, res_h, res_e


# Exports main functions
__all__ = [
    'CacheContext',
    'create_cache_context',
    'clear_all_cache_contexts',
    'get_current_cache_context',
    'set_current_cache_context',
    'cache_context',
    'patch_get_output_data',
    'ModelRoute',
    'detect_model_route',
    'create_patch_flux_forward',
    'create_patch_unet_model__forward',
    'create_patch_zimage_forward',
    'CachedTransformerBlocks',
]
