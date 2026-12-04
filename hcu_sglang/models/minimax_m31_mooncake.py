import logging
import os
import re


_POLICY_ENV = "HCU_PLUGIN_MINIMAX_M31_MOONCAKE_REGISTRATION"
_TARGET = "sglang.srt.disaggregation.mooncake.conn.MooncakeKVManager.register_buffer_to_engine"
logger = logging.getLogger(__name__)


def _setting():
    value = os.getenv(_POLICY_ENV, "auto")
    if value not in ("auto", "0", "1"):
        raise ValueError(f"{_POLICY_ENV} must be auto, 0 or 1, got {value!r}")
    return value


def _enabled(manager):
    setting = _setting()
    if setting != "auto":
        return setting == "1"
    path = str(getattr(getattr(manager, "server_args", None), "model_path", ""))
    name = os.path.basename(os.path.normpath(path)).lower()
    return re.fullmatch(r"minimax[-_]m3[._-]1[-_]flash(?:[-_].*)?", name) is not None


class _CheckedRegistrationEngine:
    def __init__(self, engine):
        self._engine = engine

    def __getattr__(self, name):
        return getattr(self._engine, name)

    def batch_register(self, ptrs, lengths):
        result = self._engine.batch_register(ptrs, lengths)
        if type(result) is not int or result != 0:
            raise RuntimeError(f"MiniMax Mooncake batch registration failed: ret={result!r}, "
                               f"regions={len(ptrs)}; initialization must not continue with partial MR state")
        logger.info("MiniMax Mooncake registration guard verified: regions=%d, ret=0", len(ptrs))
        return result


def _register_buffer(original, manager, *args, **kwargs):
    if not _enabled(manager):
        return original(manager, *args, **kwargs)
    engine = manager.engine
    checked = _CheckedRegistrationEngine(engine)
    manager.engine = checked
    try:
        return original(manager, *args, **kwargs)
    finally:
        if manager.engine is checked:
            manager.engine = engine


def register_hooks():
    if _setting() == "0":
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(_TARGET, _register_buffer, HookType.AROUND)
