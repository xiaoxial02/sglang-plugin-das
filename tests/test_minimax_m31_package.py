import ast
import importlib
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from hcu_sglang.models import minimax_m31


ROOT = Path(__file__).resolve().parents[1]
MODULES = ('decode_diagnostics', 'dspark', 'hisparse', 'media_limits', 'mooncake',
    'multimodal_cp', 'profile', 'reasoning_budget', 'request_policy', 'router',
    'seq_lens', 'validation_errors')
COMMON = ('request_policy', 'media_limits', 'reasoning_budget', 'mooncake', 'multimodal_cp')


class MiniMaxPackageTests(unittest.TestCase):
    def test_entry_point_and_package_inventory(self):
        self.assertIn('hcu_minimax_m31 = "hcu_sglang.models.minimax_m31:register"',
                      (ROOT / 'pyproject.toml').read_text())
        self.assertTrue(callable(minimax_m31.register))
        self.assertEqual(Path(minimax_m31.__file__).name, '__init__.py')
        directory = ROOT / 'hcu_sglang/models/minimax_m31'
        self.assertEqual({path.stem for path in directory.glob('*.py')}, set(MODULES) | {'__init__'})
        self.assertEqual(list(directory.parent.glob('minimax_m31*.py')), [])

    def test_policy_imports_are_lazy_without_runtime_dependencies(self):
        code = """import importlib,sys
sys.path.insert(0,sys.argv[1])
entry=importlib.import_module('hcu_sglang.models.minimax_m31')
for name in ('request_policy','validation_errors','media_limits','reasoning_budget','mooncake','multimodal_cp'):
    importlib.import_module('hcu_sglang.models.minimax_m31.'+name)
assert callable(entry.register)
assert 'torch' not in sys.modules
assert not any(name=='sglang' or name.startswith('sglang.') for name in sys.modules)
"""
        result = subprocess.run([sys.executable, '-S', '-c', code, str(ROOT)],
            env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'),
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr.decode())

    def test_entry_selection_still_avoids_duplicate_registration(self):
        for selection in ('', 'other', 'hcu,hcu_minimax_m31', 'hcu_minimax_m31,hcu'):
            with self.subTest(selection=selection):
                with patch.dict(os.environ, SGLANG_PLUGINS=selection):
                    with patch.object(minimax_m31, 'register_hooks') as quantization:
                        minimax_m31.register()
                    quantization.assert_not_called()

    def test_selected_entry_preserves_common_registration_order(self):
        calls = []
        children = {name: SimpleNamespace(register_hooks=Mock(side_effect=lambda current=name: calls.append(current)))
                    for name in COMMON + ('dspark', 'seq_lens')}
        eplb = ModuleType('hcu_sglang.eplb')
        eplb.minimax_m31 = SimpleNamespace(register_hooks=lambda: calls.append('eplb'))
        modules = {'hcu_sglang.models.minimax_m31.' + name: module for name, module in children.items()}
        modules['hcu_sglang.eplb'] = eplb
        environment = dict(SGLANG_PLUGINS='hcu_minimax_m31', HCU_PLUGIN_MINIMAX_M31_QUANT='0',
            HCU_PLUGIN_MINIMAX_M31_FLASHMLA='0', HCU_PLUGIN_MINIMAX_M31_HISPARSE='0',
            HCU_PREFILL_CP='0', HCU_PLUGIN_MINIMAX_M31_DEEPEP='0', M31_DIAG_DECODE='0',
            M31_PROFILE_STAGE='', SGLANG_OPT_USE_MINIMAX_ROUTER_GEMV='0')
        with patch.dict(os.environ, environment), patch.dict(sys.modules, modules):
            with patch.multiple(minimax_m31, create=True, **children):
                minimax_m31.register()
        self.assertEqual(calls, list(COMMON) + ['dspark', 'seq_lens', 'eplb'])

    def test_general_entry_imports_canonical_policy_modules(self):
        tree = ast.parse((ROOT / 'hcu_sglang/__init__.py').read_text())
        imported = {alias.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
                    and node.module == 'hcu_sglang.models.minimax_m31' for alias in node.names}
        self.assertTrue(set(COMMON).issubset(imported))

    def test_runtime_and_tests_have_no_flat_module_imports(self):
        for folder in ('hcu_sglang', 'tests'):
            for path in (ROOT / folder).rglob('*.py'):
                tree = ast.parse(path.read_text())
                for node in ast.walk(tree):
                    if isinstance(node, ast.ImportFrom):
                        self.assertFalse((node.module or '').startswith('hcu_sglang.models.minimax_m31_'), str(path))
                        if node.module == 'hcu_sglang.models':
                            self.assertFalse(any(alias.name.startswith('minimax_m31_') for alias in node.names), str(path))
                    elif isinstance(node, ast.Import):
                        self.assertFalse(any(alias.name.startswith('hcu_sglang.models.minimax_m31_') for alias in node.names), str(path))

    def test_internal_policy_dependency_uses_same_module_instance(self):
        request = importlib.import_module('hcu_sglang.models.minimax_m31.request_policy')
        errors = importlib.import_module('hcu_sglang.models.minimax_m31.validation_errors')
        self.assertIs(errors._enabled, request._enabled)
        self.assertIs(errors._policy_setting, request._policy_setting)


if __name__ == '__main__':
    unittest.main()
