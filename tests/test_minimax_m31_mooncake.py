import os
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from hcu_sglang.models import minimax_m31_mooncake as policy


def manager(result=0, path="/models/MiniMax-M3.1-Flash-Channel-W4A8-INT4-W8A8-INT8"):
    return SimpleNamespace(server_args=SimpleNamespace(model_path=path),
                           engine=SimpleNamespace(batch_register=Mock(return_value=result)))


class MooncakeRegistrationTests(unittest.TestCase):
    def setUp(self):
        environment = patch.dict(os.environ, {policy._POLICY_ENV: "auto"})
        environment.start()
        self.addCleanup(environment.stop)

    def test_success_preserves_arguments_result_and_engine(self):
        owner = manager()
        engine = owner.engine
        ptrs, lengths = [100, 200], [20, 40]
        def original(current, marker=None):
            self.assertEqual(marker, "kept")
            current.engine.batch_register(ptrs, lengths)
            return "original result"
        self.assertEqual(policy._register_buffer(original, owner, marker="kept"), "original result")
        self.assertIs(owner.engine, engine)
        self.assertIs(engine.batch_register.call_args.args[0], ptrs)
        self.assertIs(engine.batch_register.call_args.args[1], lengths)

    def test_nonzero_return_prevents_partial_initialization(self):
        for result in (-1, 1, None, False):
            with self.subTest(result=result):
                owner = manager(result)
                engine = owner.engine
                with self.assertRaisesRegex(RuntimeError, "partial MR state"):
                    policy._register_buffer(lambda current: current.engine.batch_register([100], [20]), owner)
                self.assertIs(owner.engine, engine)
                self.assertEqual(engine.batch_register.call_count, 1)

    def test_actual_success_emits_execution_evidence(self):
        owner = manager()
        with self.assertLogs(policy.logger, level="INFO") as logs:
            policy._register_buffer(lambda current: current.engine.batch_register([100], [20]), owner)
        self.assertTrue(any("registration guard verified: regions=1, ret=0" in line for line in logs.output))

    def test_failed_registration_does_not_emit_verified(self):
        owner = manager(-1)
        with patch.object(policy.logger, "info") as info, self.assertRaises(RuntimeError):
            policy._register_buffer(lambda current: current.engine.batch_register([100], [20]), owner)
        info.assert_not_called()

    def test_original_registration_exception_is_not_hidden(self):
        owner = manager()
        engine = owner.engine
        failure = ValueError("native failure")
        engine.batch_register.side_effect = failure
        with self.assertRaises(ValueError) as caught:
            policy._register_buffer(lambda current: current.engine.batch_register([100], [20]), owner)
        self.assertIs(caught.exception, failure)
        self.assertIs(owner.engine, engine)

    def test_empty_original_registration_keeps_noop(self):
        owner = manager()
        original = Mock(return_value=None)
        self.assertIsNone(policy._register_buffer(original, owner))
        owner.engine.batch_register.assert_not_called()

    def test_disabled_does_not_read_engine(self):
        owner = object()
        original = Mock(return_value=19)
        with patch.dict(os.environ, {policy._POLICY_ENV: "0"}):
            self.assertEqual(policy._register_buffer(original, owner), 19)
        original.assert_called_once_with(owner)

    def test_other_model_uses_effective_original(self):
        owner = manager(-1, path="/models/Qwen3")
        self.assertEqual(policy._register_buffer(lambda current: current.engine.batch_register([100], [20]), owner), -1)

    def test_force_for_renamed_checkpoint(self):
        owner = manager(-1, path="/models/renamed")
        with patch.dict(os.environ, {policy._POLICY_ENV: "1"}):
            with self.assertRaises(RuntimeError):
                policy._register_buffer(lambda current: current.engine.batch_register([100], [20]), owner)

    def test_missing_model_does_not_enable_auto(self):
        self.assertFalse(policy._enabled(SimpleNamespace()))

    def test_invalid_setting_rejected(self):
        with patch.dict(os.environ, {policy._POLICY_ENV: "yes"}):
            with self.assertRaises(ValueError):
                policy._enabled(manager())

    def test_proxy_forwards_nonregistration_attributes(self):
        native = SimpleNamespace(session_id="retained", batch_deregister=Mock(return_value=0))
        checked = policy._CheckedRegistrationEngine(native)
        self.assertEqual(checked.session_id, "retained")
        self.assertEqual(checked.batch_deregister([100]), 0)

    def test_wrapper_restores_on_original_error_after_registration(self):
        owner = manager()
        engine = owner.engine
        def original(current):
            current.engine.batch_register([100], [20])
            raise LookupError("after registration")
        with self.assertRaises(LookupError):
            policy._register_buffer(original, owner)
        self.assertIs(owner.engine, engine)

    def test_registers_one_narrow_around_target(self):
        registry = Mock()
        kinds = SimpleNamespace(AROUND=object())
        module = SimpleNamespace(HookRegistry=registry, HookType=kinds)
        with patch.dict(sys.modules, {"sglang.srt.plugins.hook_registry": module}):
            policy.register_hooks()
        registry.register.assert_called_once_with(policy._TARGET, policy._register_buffer, kinds.AROUND)


if __name__ == "__main__":
    unittest.main()
