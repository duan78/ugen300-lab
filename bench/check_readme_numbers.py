#!/usr/bin/env python3
"""Source de vérité unique pour les chiffres du README (et docs/STATUS.md).

Recalcule les valeurs clés depuis ``bench/results/*.json``, ``models/*/*.hef``,
la découverte ``unittest`` (``MOCKUGEN=1``) et le binaire ``_pyhailort*.pyd``
installé (si présent), puis vérifie la cohérence de ``README.md``.

Usage : .venv/Scripts/python.exe bench/check_readme_numbers.py
Exit code 1 si un chiffre, une sous-chaîne interdite, le compte de tests ou le sha256 diverge.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import sys
import unittest
from pathlib import Path
from typing import Any

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "bench", "results")

FORBIDDEN_SUBSTRINGS: tuple[str, ...] = (
    "503_JSON_results",
    "503 on-device",
    "11/11**",
    "validator 11/11",
    "24e2a4a6",
    "212/212",
    "zlib disk",
    "deskew",
    "videos_b64",
)


def _configure_utf8_stdio() -> None:
    """Avoid cp1252 UnicodeEncodeError in Windows consoles/pipes."""
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except Exception:  # noqa: BLE001
                pass


_configure_utf8_stdio()


def load(name: str) -> Any:
    with open(os.path.join(RES, name), encoding="utf-8") as fh:
        return json.load(fh)


def canon() -> dict[str, Any]:
    """Valeurs canoniques, calculées depuis les JSON et le catalogue local (jamais à la main)."""
    y8 = load("vision_yolov8s.json")[0]
    sq = load("async_pipeline.json")["squeezenet_v1.1"]
    llama = load("llm_Llama3.2-1B-Instruct.json")[0]
    short = next(c for c in llama["cases"] if c["case"] == "short")
    decode = short["output_tokens"] / max(short["total_s"] - short["ttft_s"], 1e-9)
    return {
        "nb_json_results": len(glob.glob(os.path.join(RES, "*.json"))),
        "nb_hef_zoo_bench": len(glob.glob(os.path.join(ROOT, "models", "zoo_bench", "*.hef"))),
        "nb_hef_vision": len(glob.glob(os.path.join(ROOT, "models", "vision", "*.hef"))),
        "nb_hef_genai": len(glob.glob(os.path.join(ROOT, "models", "genai", "*.hef"))),
        "nb_hef_community": len(glob.glob(os.path.join(ROOT, "models", "community", "*.hef"))),
        "yolov8s_ms": round(y8["latency_ms"]["mean"]),
        "yolov8s_fps_sync": round(y8["fps_sync"]),
        "yolov8s_fps_batch8": round(y8["fps_batch8"]),
        "squeezenet_fps_sync": round(sq["sync"]["fps"]),
        "squeezenet_fps_batch8": round(sq["batch8"]["fps"]),
        "squeezenet_fps_batch16": round(sq["batch16"]["fps"]),
        "llama32_1b_ttft_s": round(short["ttft_s"], 2),
        "llama32_1b_decode_tok_s": round(decode, 1),
    }


def fr(n: int) -> str:
    """Séparateur de milliers français (espace), comme dans le README."""
    return f"{n:,}".replace(",", " ")


def expected_fragments(c: dict[str, Any]) -> dict[str, str]:
    return {
        f"{c['nb_json_results']} JSON": "compteur de résultats",
        f"{c['yolov8s_ms']} ms": "latence YOLOv8s",
        f"{c['yolov8s_fps_sync']} img/s": "fps sync YOLOv8s",
        f"{c['yolov8s_fps_batch8']} in batches of 8": "batch8 YOLOv8s",
        f"{c['squeezenet_fps_sync']}→": "squeezenet sync",
        fr(c["squeezenet_fps_batch8"]): "squeezenet batch8",
        fr(c["squeezenet_fps_batch16"]): "squeezenet batch16",
        f"{c['nb_hef_zoo_bench']} zoo": "zoo_bench",
        f"{c['nb_hef_vision']} vision": "vision",
        f"{c['nb_hef_genai']} GenAI": "genai",
        f"{c['nb_hef_community']} community": "community",
    }


def _walk_suite(suite: unittest.TestSuite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from _walk_suite(item)
        else:
            yield item


def discover_test_count(tests_dir: str | Path | None = None) -> tuple[int, list[str]]:
    """Count discovered tests in-process via ``unittest.TestLoader().discover`` under ``MOCKUGEN=1``."""
    tdir = str(tests_dir if tests_dir is not None else os.path.join(ROOT, "tests"))
    old_mock = os.environ.get("MOCKUGEN")
    os.environ["MOCKUGEN"] = "1"
    added_root = False
    try:
        if ROOT not in sys.path:
            sys.path.insert(0, ROOT)
            added_root = True
        loader = unittest.TestLoader()
        suite = loader.discover(start_dir=tdir, top_level_dir=tdir)
        leaves = list(_walk_suite(suite))
        errors: list[str] = []
        for t in leaves:
            if type(t).__name__ == "_FailedTest":
                exc = getattr(t, "_exception", None)
                errors.append(f"{t}: {exc}")
        return len(leaves), errors
    finally:
        if old_mock is None:
            os.environ.pop("MOCKUGEN", None)
        else:
            os.environ["MOCKUGEN"] = old_mock
        if added_root and ROOT in sys.path:
            sys.path.remove(ROOT)


def find_installed_pyd() -> Path | None:
    """Locate the installed ``_pyhailort*.pyd`` / ``.so`` binary if available."""
    try:
        import hailo_platform.pyhailort._pyhailort as _pyr  # type: ignore[import-not-found]

        p = Path(_pyr.__file__)
        if p.is_file():
            return p
    except Exception:  # noqa: BLE001
        pass
    prefix = Path(sys.prefix)
    patterns = (
        "Lib/site-packages/hailo_platform/pyhailort/_pyhailort*.pyd",
        "lib/python*/site-packages/hailo_platform/pyhailort/_pyhailort*.so",
    )
    for pat in patterns:
        matches = sorted(prefix.glob(pat))
        if matches:
            return matches[0]
    return None


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_readme_test_count(readme: str, expected_count: int) -> tuple[bool, list[str]]:
    """Verify every unit-test count cited in README.md matches *expected_count*."""
    found: list[tuple[str, int]] = []
    for m in re.finditer(r"tests-(\d+)_passing", readme):
        found.append((m.group(0), int(m.group(1))))
    for m in re.finditer(r'alt="(\d+)\s+tests"', readme):
        found.append((m.group(0), int(m.group(1))))
    for m in re.finditer(r"\b(\d+)/(\d+)\s+unit tests", readme):
        a, b = int(m.group(1)), int(m.group(2))
        if a != b:
            return False, [f"FAIL inconsistent ratio {m.group(0)!r} vs discovered {expected_count}"]
        found.append((m.group(0), a))
    for m in re.finditer(r"\*\*(\d+)\s+unit tests\*\*", readme):
        found.append((m.group(0), int(m.group(1))))
    for m in re.finditer(r"#\s*(\d+)\s+unit tests", readme):
        found.append((m.group(0), int(m.group(1))))

    if not found:
        return False, [f"FAIL aucun compteur de tests trouvé dans README.md (attendu {expected_count})"]

    mismatches = [
        f"FAIL {snippet!r} != discovered {expected_count}"
        for snippet, val in found
        if val != expected_count
    ]
    if mismatches:
        return False, mismatches
    return True, [f"OK  unit tests: {expected_count} ({len(found)} occurrences README)"]


def check_pyd_sha256(text: str, actual_sha: str | None, label: str = "README.md") -> tuple[bool, bool, str]:
    """Verify ``pyd_sha256`` references in *text* match *actual_sha* (skipped if binary absent)."""
    if actual_sha is None:
        return False, True, f"SKIP pyd_sha256 ({label}: _pyhailort non installé)"
    actual = actual_sha.lower()
    matches = re.findall(r"pyd_sha256\s*[=:]\s*`?([0-9a-fA-F]{8,64})(?:`|…|\.\.\.|\b)", text)
    if not matches:
        return True, False, f"FAIL {label}: aucune référence pyd_sha256 trouvée (attendu {actual[:8]}…)"
    bad = [h for h in matches if not actual.startswith(h.lower())]
    if bad:
        return True, False, f"FAIL {label}: pyd_sha256 {bad} != installé {actual[:12]}…"
    return True, True, f"OK  {label} pyd_sha256: {actual[:8]}… ({len(matches)} ref(s))"


def verify_readme(
    readme: str,
    c: dict[str, Any],
    test_count: int,
    test_import_errors: list[str],
    actual_pyd_sha: str | None,
) -> tuple[bool, list[str]]:
    """Run all README coherence checks and return ``(ok, log_lines)``."""
    lines: list[str] = []
    ok = True

    for frag, label in expected_fragments(c).items():
        present = frag in readme
        ok &= present
        lines.append(f"  {'OK ' if present else 'FAIL'} {label}: {frag!r}")

    for bad in FORBIDDEN_SUBSTRINGS:
        if bad in readme:
            ok = False
            lines.append(f"  FAIL stale occurrence: {bad!r}")

    if test_import_errors:
        ok = False
        for err in test_import_errors:
            lines.append(f"  FAIL unittest discovery import error: {err}")
    else:
        tc_ok, tc_lines = check_readme_test_count(readme, test_count)
        ok &= tc_ok
        for line in tc_lines:
            lines.append(f"  {line}")

    checked, sha_ok, sha_line = check_pyd_sha256(readme, actual_pyd_sha, label="README.md")
    if checked:
        ok &= sha_ok
    lines.append(f"  {sha_line}")

    return ok, lines


def main() -> int:
    _configure_utf8_stdio()
    c = canon()
    test_count, test_errors = discover_test_count()
    c["nb_unit_tests"] = test_count
    pyd_path = find_installed_pyd()
    actual_pyd_sha = sha256_file(pyd_path) if pyd_path is not None else None
    c["pyd_sha256"] = actual_pyd_sha[:8] + "…" if actual_pyd_sha else "not-installed"

    print("Valeurs canoniques (bench/results/ + tests/ + binding) :")
    for k, v in c.items():
        print(f"  {k}: {v}")

    readme = Path(ROOT, "README.md").read_text(encoding="utf-8")
    print("\nCohérence README :")
    ok, lines = verify_readme(readme, c, test_count, test_errors, actual_pyd_sha)
    for line in lines:
        print(line)

    status_md = Path(ROOT, "docs", "STATUS.md")
    if status_md.is_file():
        print("\nCohérence docs/STATUS.md :")
        status_txt = status_md.read_text(encoding="utf-8")
        if actual_pyd_sha is not None:
            s_checked, s_ok, s_line = check_pyd_sha256(status_txt, actual_pyd_sha, label="docs/STATUS.md")
            if s_checked:
                ok &= s_ok
            print(f"  {s_line}")
        if f"{c['nb_json_results']} JSON" not in status_txt:
            ok = False
            print(f"  FAIL docs/STATUS.md manque {c['nb_json_results']!r} JSON")
        if f"{test_count}" not in status_txt:
            ok = False
            print(f"  FAIL docs/STATUS.md manque le compte de tests {test_count}")
        for bad in FORBIDDEN_SUBSTRINGS:
            if bad in status_txt:
                ok = False
                print(f"  FAIL docs/STATUS.md stale occurrence: {bad!r}")

    print("\n✅ README synchronisé" if ok else "\n❌ DÉRIVE : mettre à jour le README / STATUS")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
