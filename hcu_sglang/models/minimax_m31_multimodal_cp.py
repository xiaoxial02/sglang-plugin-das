import os
from types import MethodType


_POLICY_ENV = "HCU_PLUGIN_MINIMAX_M31_MULTIMODAL_CP"
_TARGET = "sglang.srt.models.minimax_m3_vl.MiniMaxM3SparseForConditionalGeneration.__init__"


def _enabled():
    setting = os.getenv(_POLICY_ENV, "auto")
    if setting not in ("auto", "0", "1"):
        raise ValueError(f"{_POLICY_ENV} must be auto, 0 or 1, got {setting!r}")
    return os.getenv("HCU_PREFILL_CP", "0") == "1" if setting == "auto" else setting == "1"


def _prepare_cp_inputs(model, forward_batch, **kwargs):
    from sglang.srt.managers.mm_utils import prepare_mm_inputs

    model_kwargs = dict(kwargs)
    input_embeds = model_kwargs.pop("input_embeds", None)
    positions = forward_batch.mrope_positions if model.is_mrope_enabled else forward_batch.positions
    if input_embeds is None or forward_batch.contains_mm_inputs():
        input_embeds = prepare_mm_inputs(
            forward_batch.input_ids, forward_batch, model.model, model_kwargs,
            multimodal_model=model,
        )
    return input_embeds, positions, model_kwargs


def _attach_prepare_cp_inputs(result, model, *args, **kwargs):
    if _enabled() and not hasattr(model, "prepare_cp_inputs"):
        model.prepare_cp_inputs = MethodType(_prepare_cp_inputs, model)
    return result


def register_hooks():
    if not _enabled():
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(_TARGET, _attach_prepare_cp_inputs, HookType.AFTER)
