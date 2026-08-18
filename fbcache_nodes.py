import contextlib
import unittest
import torch


from comfy import model_management


# Certifique-se de que este arquivo esteja no mesmo diretório que o Arquivo 1
from . import first_block_cache



class ApplyFBCacheOnModel:


    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": ("MODEL", ),
                "object_to_patch": (
                    "STRING",
                    {
                        "default": "diffusion_model",
                    },
                ),
                "residual_diff_threshold": (
                    "FLOAT",
                    {
                        "default":
                        0.0,
                        "min":
                        0.0,
                        "max":
                        1.0,
                        "step":
                        0.001,
                        "tooltip":
                        "Controls the tolerance for caching with lower values being more strict. "
                        "Setting this to 0 disables the FBCache effect.\n\n"
                        "The useful range depends on how many blocks one cache hit skips, so it "
                        "is not portable between models. Measured on HunyuanVideo 1.5 (54 double "
                        "blocks, 20 steps, weights resident): 0.08 gives 1.59x with detail "
                        "largely intact, 0.12 gives 1.89x and starts flattening texture, 0.2 "
                        "gives 3.06x and visibly loses surface detail and wood grain. Deep "
                        "single-list models lose more per hit than FLUX does at the same "
                        "setting. Compare against a run at 0 before trusting a value -- and note "
                        "that even a conservative setting changes the image rather than merely "
                        "softening it, since the sampling trajectory differs.",
                    },
                ),
                "start": (
                    "FLOAT",
                    {
                        "default":
                        0.0,
                        "step":
                        0.01,
                        "max":
                        1.0,
                        "min":
                        0.0,
                        "tooltip":
                        "Start time as a percentage of sampling where the FBCache effect can apply. Example: 0.0 would signify 0% (the beginning of sampling), 0.5 would signify 50%.",
                    },
                ),
                "end": ("FLOAT", {
                    "default":
                    1.0,
                    "step":
                    0.01,
                    "max":
                    1.0,
                    "min":
                    0.0,
                    "tooltip":
                    "End time as a percentage of sampling where the FBCache effect can apply. Example: 1.0 would signify 100% (the end of sampling), 0.5 would signify 50%.",
                }),
                "max_consecutive_cache_hits": (
                    "INT",
                    {
                        "default":
                        -1,
                        "min":
                        -1,
                        "tooltip":
                        "Allows limiting how many cached results can be used in a row. For example, setting this to 1 will mean there will be at least one full model call after each cached result. Set to 0 to disable FBCache effect, or -1 to allow unlimited consecutive cache hits.",
                    },
                ),
            },
            # Optional so workflows saved before this existed still load.
            "optional": {
                "direction_threshold": (
                    "FLOAT",
                    {
                        "default": first_block_cache.DEFAULT_DIRECTION_THRESHOLD,
                        "min": -1.0,
                        "max": 1.0,
                        "step": 0.005,
                        "tooltip":
                        "Second, independent condition for a cache hit: the cosine similarity "
                        "between this step's first-block residual and the cached one must exceed "
                        "this. It used to be hardcoded at 0.95 with no way to see it, so a model "
                        "whose residuals rotate faster than that -- few steps, aggressive "
                        "schedule -- could refuse every hit while raising "
                        "residual_diff_threshold did nothing at all.\n\n"
                        "Leave at 0.95 for the previous behaviour. Set to -1 to disable it and "
                        "decide on relative L1 alone, which is what upstream WaveSpeed does. The "
                        "log line at the end of each run reports which condition refused.",
                    },
                ),
            },
        }


    RETURN_TYPES = ("MODEL", )
    FUNCTION = "patch"


    CATEGORY = "wavespeed"


    def patch(
        self,
        model,
        object_to_patch,
        residual_diff_threshold,
        max_consecutive_cache_hits=-1,
        start=0.0,
        end=1.0,
        direction_threshold=first_block_cache.DEFAULT_DIRECTION_THRESHOLD,
    ):
        if residual_diff_threshold <= 0.0 or max_consecutive_cache_hits == 0:
            return (model, )


        # Patch get_output_data
        first_block_cache.patch_get_output_data()


        using_validation = max_consecutive_cache_hits >= 0 or start > 0 or end < 1
        if using_validation:
            model_sampling = model.get_model_object("model_sampling")
            start_sigma, end_sigma = (float(
                model_sampling.percent_to_sigma(pct)) for pct in (start, end))
            del model_sampling


            @torch.compiler.disable()
            def validate_use_cache(use_cached):
                # Counted per conditioning branch: with cond and uncond called separately, a
                # shared counter would let one branch spend the other's allowance and
                # max_consecutive_cache_hits would bound the pair rather than each pass.
                state = branches.get(current_branch)
                hits = state.consecutive_cache_hits if state is not None else 0
                use_cached = use_cached and end_sigma <= current_timestep <= start_sigma
                use_cached = use_cached and (max_consecutive_cache_hits < 0
                                             or hits < max_consecutive_cache_hits)
                if state is not None:
                    state.consecutive_cache_hits = hits + 1 if use_cached else 0
                return use_cached
        else:
            validate_use_cache = None


        # One cache per conditioning branch, not one per sampler.
        #
        # comfy/samplers.py batches the positive and negative passes into a single model call only
        # when their shapes agree. They often do not: the text streams have whatever length the
        # encoder produced, and an empty negative prompt is shorter than a real positive one. When
        # they disagree, ComfyUI calls the model twice at the same timestep with the same latent
        # shape -- so a single cache keyed on (latent shape, timestep) cannot tell the two apart.
        # The second call then reads back the first call's residual. With HunyuanVideo 1.5 and a
        # 25-token prompt against a 6-token negative that raises
        #     RuntimeError: The size of tensor a (25) must match the size of tensor b (6)
        # and where the encoder pads to a fixed width, as T5 does for FLUX, the shapes match and
        # the negative pass silently continues from the positive pass's cache instead.
        #
        # `cond_or_uncond` is supplied by comfy/samplers.py:333 alongside the input, and it
        # identifies exactly which branches are in this call, so it is the key.
        branches = {}
        current_timestep = None
        current_branch = ()

        class BranchState:
            __slots__ = ("context", "prev_timestep", "prev_input_state",
                         "consecutive_cache_hits")

            def __init__(self):
                self.context = first_block_cache.create_cache_context()
                self.prev_timestep = None
                self.prev_input_state = None
                self.consecutive_cache_hits = 0


        def branch_key(kwargs):
            value = kwargs.get("cond_or_uncond")
            if isinstance(value, (list, tuple)):
                return tuple(value)
            return (value,)


        def reset_cache_state():
            # Drops every branch's cache. Used on error, where which branch failed is not known.
            branches.clear()
            first_block_cache.set_current_cache_context(None)


        def ensure_cache_state(branch, model_input: torch.Tensor, timestep: float):
            # Selects this branch's cache, starting a fresh one when the sampler has restarted
            # (timestep no longer descending) or the latent changed shape underneath it.
            nonlocal current_timestep, current_branch
            input_state = (model_input.shape, model_input.dtype, model_input.device)
            state = branches.get(branch)
            if (state is None or state.prev_timestep is None
                    or state.prev_input_state != input_state
                    or timestep >= state.prev_timestep):
                state = BranchState()
                branches[branch] = state
            first_block_cache.set_current_cache_context(state.context)
            current_timestep = timestep
            current_branch = branch


        def update_cache_state(branch, model_input: torch.Tensor, timestep: float):
            state = branches.get(branch)
            if state is not None:
                state.prev_timestep = timestep
                state.prev_input_state = (model_input.shape, model_input.dtype,
                                          model_input.device)


        model = model.clone()
        diffusion_model = model.get_model_object(object_to_patch)


        # Routing lives in first_block_cache.detect_model_route, so there is one description of
        # how a model is dispatched instead of a copy here and a copy there that drift apart.
        #
        # An architecture nobody has mapped is not a reason to kill the graph. FBCache is an
        # optional accelerator, so an unknown model falls back to running normally -- but loudly.
        # A silent no-op would be the worst outcome available: the user would believe the cache
        # was applied and see neither speedup nor error, which is precisely the failure this node
        # already had when its first residual came out zero.
        model_class_name = diffusion_model.__class__.__name__
        try:
            route = first_block_cache.detect_model_route(diffusion_model)
        except ValueError as error:
            reason = str(error).replace("[WaveSpeed] ", "").strip()
            print(f"[WaveSpeed] NOT APPLIED to {model_class_name}: {reason}")
            print("[WaveSpeed] The model runs unchanged at full speed. This is a fallback, not a "
                  "silent skip -- there is no acceleration on this graph.")
            return (model, )
        print(f"[WaveSpeed] Detected {route.description}")

        if route.kind in ("unet", "flux"):
            patch_forward = route.patch_function(
                diffusion_model,
                residual_diff_threshold=residual_diff_threshold,
                validate_can_use_cache_function=validate_use_cache,
                direction_threshold=direction_threshold,
            )


            def model_unet_function_wrapper(model_function, kwargs):
                try:
                    input = kwargs["input"]
                    timestep = kwargs["timestep"]
                    c = kwargs["c"]
                    t = timestep[0].item()


                    branch = branch_key(kwargs)
                    ensure_cache_state(branch, input, t)


                    with patch_forward():
                        result = model_function(input, timestep, **c)
                        update_cache_state(branch, input, t)
                        return result
                except Exception as exc:
                    reset_cache_state()
                    raise exc from None
        else:
            # Generic path: leave the model's forward alone and swap its block list for the
            # cached wrapper. Serves NextDiT/Z-Image, HunyuanVideo, LTXV and anything else whose
            # blocks take (hidden, encoder_hidden, ...).
            diffusion_model = route.target
            double_blocks_name = route.double_blocks_name
            single_blocks_name = route.single_blocks_name
            is_non_native_ltxv = route.is_non_native_ltxv

            if is_non_native_ltxv:
                original_create_skip_layer_mask = getattr(
                    diffusion_model, "create_skip_layer_mask", None)
                if original_create_skip_layer_mask is not None:
                    def new_create_skip_layer_mask(self, *args, **kwargs):
                        raise RuntimeError(
                            "STG is not supported with FBCache yet")

                    diffusion_model.create_skip_layer_mask = new_create_skip_layer_mask.__get__(
                        diffusion_model)


            return_hidden_states_only = route.return_hidden_states_only
            cached_transformer_blocks = torch.nn.ModuleList([
                first_block_cache.CachedTransformerBlocks(
                    None if double_blocks_name is None else getattr(
                        diffusion_model, double_blocks_name),
                    None if single_blocks_name is None else getattr(
                        diffusion_model, single_blocks_name),
                    residual_diff_threshold=residual_diff_threshold,
                    validate_can_use_cache_function=validate_use_cache,
                    cat_hidden_states_first=route.cat_hidden_states_first,
                    return_hidden_states_only=return_hidden_states_only,
                    direction_threshold=direction_threshold,
                    return_hidden_states_first=model_class_name != "OpenAISignatureMMDITWrapper",
                    accept_hidden_states_first=model_class_name != "OpenAISignatureMMDITWrapper",
                )
            ])
            dummy_single_transformer_blocks = torch.nn.ModuleList()


            def model_unet_function_wrapper(model_function, kwargs):
                try:
                    input = kwargs["input"]
                    timestep = kwargs["timestep"]
                    c = kwargs["c"]
                    t = timestep[0].item()


                    branch = branch_key(kwargs)
                    ensure_cache_state(branch, input, t)


                    with unittest.mock.patch.object(
                            diffusion_model,
                            double_blocks_name,
                            cached_transformer_blocks,
                    ), unittest.mock.patch.object(
                            diffusion_model,
                            single_blocks_name,
                            dummy_single_transformer_blocks,
                    ) if single_blocks_name is not None else contextlib.nullcontext(
                    ):
                        result = model_function(input, timestep, **c)
                        update_cache_state(branch, input, t)
                        return result
                except Exception as exc:
                    reset_cache_state()
                    raise exc from None


        model.set_model_unet_function_wrapper(model_unet_function_wrapper)
        return (model, )

