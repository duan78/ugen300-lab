#!/usr/bin/env python3
"""Tests Ubuntu/Linux pour ugen300-lab — stdlib uniquement (unittest).

Lancer :  python3 -m unittest discover -s tests -v

Couvre :
  - la présence et la validité des scripts Linux (shebang, exécutable, syntaxe bash -n)
  - la validité de la règle udev (VID:PID du dongle)
  - la présence du dongle en USB (test ignoré s'il est absent)
  - la cohérence docs/UBUNTU.md <-> scripts référencés
"""
import os
import re
import stat
import subprocess
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LINUX = os.path.join(ROOT, "scripts", "linux")


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


class TestLinuxScripts(unittest.TestCase):
    SCRIPTS = ["preflight.sh", "watchdog.sh", "usb_autosuspend_off.sh", "recover_ugen300.sh"]

    def test_scripts_exist_and_executable(self):
        for name in self.SCRIPTS:
            p = os.path.join(LINUX, name)
            self.assertTrue(os.path.isfile(p), f"{name} absent")
            if os.name == "posix":
                self.assertTrue(os.stat(p).st_mode & stat.S_IXUSR, f"{name} non exécutable")

    def test_scripts_have_shebang(self):
        for name in self.SCRIPTS:
            self.assertTrue(read(os.path.join(LINUX, name)).startswith("#!/usr/bin/env bash"),
                            f"{name} sans shebang")

    def test_bash_syntax(self):
        if os.name != "posix":
            self.skipTest("bash -n test seulement sous Linux")
        for name in self.SCRIPTS:
            r = subprocess.run(["bash", "-n", os.path.join(LINUX, name)],
                               capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, f"{name}: {r.stderr}")

    def test_scripts_have_lf_line_endings(self):
        for name in self.SCRIPTS + ["50-ugen300.rules", "99-hailo-ugen300.rules", "ugen300-server.service"]:
            p = os.path.join(LINUX, name)
            if os.path.isfile(p):
                with open(p, "rb") as fh:
                    raw = fh.read()
                self.assertNotIn(b"\r\n", raw, f"{name} contains CRLF line endings")

    def test_preflight_checks_hailortcli(self):
        self.assertIn("hailortcli", read(os.path.join(LINUX, "preflight.sh")))

    def test_recover_uses_usbreset(self):
        content = read(os.path.join(LINUX, "recover_ugen300.sh"))
        self.assertIn("usbreset", content)
        self.assertIn("0b05", content)

    def test_watchdog_rebinds_0b05(self):
        content = read(os.path.join(LINUX, "watchdog.sh"))
        self.assertIn("0b05", content)
        self.assertIn("unbind", content)
        self.assertIn("bind", content)


class TestUdevRules(unittest.TestCase):
    RULE = os.path.join(LINUX, "99-hailo-ugen300.rules")

    def test_rule_file(self):
        content = read(self.RULE)
        self.assertIn('ATTR{idVendor}=="0b05"', content)
        # loader 1d6f et runtime 17ab couverts
        self.assertRegex(content, r'idProduct\}=="1d6f"')
        self.assertRegex(content, r'idProduct\}=="17ab"')
        self.assertIn('MODE="0666"', content)


class TestUbuntuDoc(unittest.TestCase):
    DOC = os.path.join(ROOT, "docs", "UBUNTU.md")

    def test_doc_exists(self):
        self.assertTrue(os.path.isfile(self.DOC))

    def test_doc_references_existing_files(self):
        content = read(self.DOC)
        for m in re.findall(r"scripts/linux/[\w.-]+", content):
            self.assertTrue(os.path.isfile(os.path.join(ROOT, m)), f"doc référence {m} absent")
        self.assertIn("tests", content)


class TestDevicePresence(unittest.TestCase):
    """Ignoré si le dongle n'est pas branché sur la machine de test."""

    def test_dongle_visible_in_sysfs(self):
        found = False
        base = "/sys/bus/usb/devices"
        if os.path.isdir(base):
            for dev in os.listdir(base):
                try:
                    v = open(os.path.join(base, dev, "idVendor")).read().strip()
                    p = open(os.path.join(base, dev, "idProduct")).read().strip()
                except OSError:
                    continue
                if v == "0b05" and p in ("1d6f", "17ab"):
                    found = True
                    break
        if not found and os.path.exists("/dev/hailo0"):
            found = True
        if not found:
            self.skipTest("UGen300 non branché (0b05:1d6f/17ab introuvable)")
        self.assertTrue(found)


if __name__ == "__main__":
    unittest.main()
