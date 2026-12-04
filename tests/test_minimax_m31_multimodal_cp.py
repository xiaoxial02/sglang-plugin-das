import os
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from hcu_sglang.models import minimax_m31_multimodal_cp as policy


class MultimodalCPTests(unittest.TestCase):
    def setUp(self):
        environment = patch.dict(os.environ, {policy._POLICY_ENV: "auto", "HCU_PREFILL_CP": "1"})
        environment.start()
        self.addCleanup(environment.stop)
        self.prepare = Mock(return_value="visual embeddings")
        module = ModuleType("sglang.srt.managers.mm_utils")
        module.prepare_mm_inputs = self.prepare
        modules = patch.dict(sys.modules, {module.__name__: module})
        modules.start()
        self.addCleanup(modules.stop)
        self.model = SimpleNamespace(model=object(), is_mrope_enabled=False)
        self.batch = SimpleNamespace(input_ids=object(), positions=object(), mrope_positions=object(),
                                     contains_mm_inputs=Mock(return_value=True))

    def test_multimodal_preparation_uses_original_full_sequence(self):
        result = policy._prepare_cp_inputs(self.model, self.batch, pp_proxy_tensors="proxy")
        self.assertEqual(result, ("visual embeddings", self.batch.positions, {"pp_proxy_tensors": "proxy"}))
        call = self.prepare.call_args
        self.assertIs(call.args[0], self.batch.input_ids)
        self.assertIs(call.args[1], self.batch)
        self.assertIs(call.args[2], self.model.model)
        self.assertIs(call.kwargs["multimodal_model"], self.model)

    def test_mrope_positions_are_preserved(self):
        self.model.is_mrope_enabled = True
        self.assertIs(policy._prepare_cp_inputs(self.model, self.batch)[1], self.batch.mrope_positions)

    def test_existing_text_embedding_override_is_preserved(self):
        self.batch.contains_mm_inputs.return_value = False
        embedding = object()
        result = policy._prepare_cp_inputs(self.model, self.batch, input_embeds=embedding)
        self.assertIs(result[0], embedding)
        self.assertNotIn("input_embeds", result[2])
        self.prepare.assert_not_called()

    def test_multimodal_content_cannot_be_bypassed_by_text_override(self):
        self.assertEqual(policy._prepare_cp_inputs(self.model, self.batch, input_embeds="text")[0],
                         "visual embeddings")
        self.prepare.assert_called_once()

    def test_text_without_override_keeps_upstream_preparation(self):
        self.batch.contains_mm_inputs.return_value = False
        policy._prepare_cp_inputs(self.model, self.batch)
        self.prepare.assert_called_once()

    def test_upstream_bookkeeping_and_kwargs_are_retained(self):
        def prepare(input_ids, batch, language_model, kwargs, multimodal_model):
            batch.mm_inputs = None
            kwargs["prepared_extra"] = "kept"
            return "prepared"
        self.prepare.side_effect = prepare
        self.batch.mm_inputs = "original"
        result = policy._prepare_cp_inputs(self.model, self.batch, pp_proxy_tensors="proxy")
        self.assertIsNone(self.batch.mm_inputs)
        self.assertEqual(result[2], {"pp_proxy_tensors": "proxy", "prepared_extra": "kept"})

    def test_prepare_exception_is_not_hidden(self):
        self.prepare.side_effect = RuntimeError("vision failed")
        with self.assertRaisesRegex(RuntimeError, "vision failed"):
            policy._prepare_cp_inputs(self.model, self.batch)

    def test_attach_preserves_constructor_result(self):
        sentinel = object()
        self.assertIs(policy._attach_prepare_cp_inputs(sentinel, self.model), sentinel)
        self.assertIs(self.model.prepare_cp_inputs.__self__, self.model)

    def test_existing_upstream_entry_is_not_overwritten(self):
        original = self.model.prepare_cp_inputs = object()
        policy._attach_prepare_cp_inputs(None, self.model)
        self.assertIs(self.model.prepare_cp_inputs, original)

    def test_disabled_and_non_cp_auto_leave_model_unchanged(self):
        for variables in ({policy._POLICY_ENV: "0"}, {"HCU_PREFILL_CP": "0"}):
            with self.subTest(variables=variables), patch.dict(os.environ, variables):
                model = SimpleNamespace()
                policy._attach_prepare_cp_inputs(None, model)
                self.assertFalse(hasattr(model, "prepare_cp_inputs"))

    def test_force_enables_without_recipe_switch(self):
        with patch.dict(os.environ, {policy._POLICY_ENV: "1", "HCU_PREFILL_CP": "0"}):
            self.assertTrue(policy._enabled())

    def test_invalid_setting_is_rejected(self):
        with patch.dict(os.environ, {policy._POLICY_ENV: "yes"}):
            with self.assertRaises(ValueError):
                policy.register_hooks()

    def test_registers_only_model_constructor_after_hook(self):
        registry = ModuleType("sglang.srt.plugins.hook_registry")
        registry.HookRegistry = SimpleNamespace(register=Mock())
        registry.HookType = SimpleNamespace(AFTER=object())
        with patch.dict(sys.modules, {registry.__name__: registry}):
            policy.register_hooks()
        registry.HookRegistry.register.assert_called_once_with(
            policy._TARGET, policy._attach_prepare_cp_inputs, registry.HookType.AFTER)


if __name__ == "__main__":
    unittest.main()
