"""test_import_order.py - R1 (PERF_PLAN): turn the DLL import-order discipline into an enforced test.

Two native rules exist and are honoured today only by discipline (lazy function-level imports):

  1. DLL order (Windows): `onnxruntime` MUST be imported BEFORE `hailo_platform`, otherwise a
     native 0xC0000005 at import time. Any MODULE-LEVEL onnxruntime import in a module that also
     imports hailo_platform at module level is uncontrolable — forbidden. (Function-level lazy
     imports at the right place are the sanctioned pattern; this test cannot see them, by design.)
  2. Rule 12: `ctranslate2` (and `faster_whisper`, which loads it) in a process that opened the
     VDevice kills the process NATIVELY, no traceback. A module-level ctranslate2/faster_whisper
     import in any ugen300 module that imports hailo_platform at module level risks exactly that
     coexistence — forbidden.

A synthetic module exercising both violations is checked first, so the checker itself is proven.
"""
from __future__ import annotations

import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "ugen300"

ORDER_SENSITIVE = {"onnxruntime"}          # must precede hailo_platform
RULE12 = {"ctranslate2", "faster_whisper"}  # never coexist with hailo_platform module-level


def _module_level_imports(tree: ast.Module) -> list[tuple[int, str, str]]:
    """(lineno, top_module, full_module) for imports at module level, incl. try/except blocks."""
    out: list[tuple[int, str, str]] = []

    def walk_body(body) -> None:
        for node in body:
            if isinstance(node, ast.Import):
                for a in node.names:
                    out.append((node.lineno, a.name.split(".")[0], a.name))
            elif isinstance(node, ast.ImportFrom):
                if node.level:  # relative import (from .device import ...): never the native libs
                    continue
                out.append((node.lineno, (node.module or "").split(".")[0], node.module or ""))
            elif isinstance(node, (ast.If, ast.Try)):
                # try/except and `if TYPE_CHECKING:` blocks at module level still execute imports
                # at import time for the taken branch; count both branches conservatively
                walk_body(getattr(node, "body", []))
                for h in getattr(node, "handlers", []) or []:
                    walk_body(h.body)
                walk_body(getattr(node, "orelse", []))
                walk_body(getattr(node, "finalbody", []))

    walk_body(tree.body)
    return out


def _violations(path: Path) -> list[str]:
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    imps = _module_level_imports(tree)
    has_hailo = any(m == "hailo_platform" for _, m, _ in imps)
    v: list[str] = []
    hailo_line = max((ln for ln, m, _ in imps if m == "hailo_platform"), default=None)
    for ln, mod, full in imps:
        if mod in RULE12 and has_hailo:
            v.append(f"{path.name}:{ln}: rule 12 — module-level `{full}` alongside module-level "
                     f"hailo_platform (VDevice coexistence kills the process natively); "
                     f"move the import inside the function that needs it")
        elif mod in ORDER_SENSITIVE and has_hailo and hailo_line is not None and ln > hailo_line:
            v.append(f"{path.name}:{ln}: DLL order — module-level `{full}` AFTER module-level "
                     f"hailo_platform (line {hailo_line}); onnxruntime must precede it on Windows")
    return v


class TestImportOrder(unittest.TestCase):
    def test_checker_catches_synthetic_violations(self):
        clean = ast.parse(
            "import os\n"
            "from .device import get_device\n"
            "def f():\n"
            "    import onnxruntime\n"
            "    import hailo_platform\n"
        )
        # `os` is a normal module-level import; `.device` is relative; the function-level
        # pair (onnxruntime, hailo_platform) is the SANCTIONED lazy pattern — none are listed
        self.assertEqual(_module_level_imports(clean), [(1, "os", "os")])
        bad_order = ast.parse(
            "import hailo_platform\n"
            "import onnxruntime\n"
        )
        self.assertEqual(len(_module_level_imports(bad_order)), 2)
        # emulate the checker logic on synthetic text through a temp file
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bad_mod.py"
            p.write_text("import hailo_platform\nimport onnxruntime\nimport ctranslate2\n", encoding="utf-8")
            v = _violations(p)
            self.assertEqual(len(v), 2, v)  # DLL order + rule 12 (ctranslate2)
            q = Path(td) / "ok_mod.py"
            q.write_text("import os\nimport hailo_platform\n", encoding="utf-8")
            self.assertEqual(_violations(q), [])

    def test_ugen300_package_import_discipline(self):
        """Every real module in ugen300/ keeps the lazy-import discipline."""
        problems: list[str] = []
        for path in sorted(PKG.glob("*.py")):
            problems.extend(_violations(path))
        self.assertEqual(problems, [], "\n".join(problems))

    def test_known_lazy_patterns_stay_lazy(self):
        """The three documented lazy sites must NOT drift to module level."""
        expected_lazy = {
            "server.py": "onnxruntime",
            "transcribe.py": "onnxruntime",
            "stt.py": "ctranslate2",
            "rerank.py": "torch",
        }
        for name, mod in expected_lazy.items():
            src = (PKG / name).read_text(encoding="utf-8")
            tree = ast.parse(src)
            lvl = [m for _, m, _ in _module_level_imports(tree)]
            self.assertNotIn(mod, lvl,
                             f"{name}: `{mod}` drifted to module level — this breaks the "
                             f"DLL/rule-12 discipline")


if __name__ == "__main__":
    unittest.main()
