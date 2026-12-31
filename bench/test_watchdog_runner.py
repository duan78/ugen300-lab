#!/usr/bin/env python3
"""Tests hors-ligne de bench/watchdog.py (faux targets, aucune carte).

Usage : ../.venv/bin/python bench/test_watchdog_runner.py
"""
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from watchdog import IsolatedJobError, run_isolated  # noqa: E402


# --- Faux targets (top-level : fork-safe) ----------------------------------

def _ok(x):
    return {"value": x * 2}


def _fail_retryable():
    raise RuntimeError("HAILO_COMMUNICATION_CLOSED(62) simulated")


def _fail_non_retryable():
    raise FileNotFoundError("/nope/model.hef")


def _hang():
    time.sleep(30)
    return "never"


def _die():
    os._exit(137)  # mort brutale, comme un drop USB


def _flaky(counter_path):
    # Compteur fichier : partagé entre processus (fork ne remonte pas les
    # mutations de mémoire au parent).
    n = 0
    try:
        n = int(open(counter_path).read().strip())
    except (OSError, ValueError):
        pass
    n += 1
    open(counter_path, "w").write(str(n))
    if n < 3:
        raise RuntimeError("HAILO_TIMEOUT(2) simulated")
    return "recovered"


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    assert cond, name


def main():
    # 1) Succès simple
    assert run_isolated(_ok, (21,), timeout_s=5) == {"value": 42}
    check("succès : résultat retourné", True)

    # 2) Erreur retryable : retenté jusqu'à max_retries, puis IsolatedJobError
    try:
        run_isolated(_fail_retryable, timeout_s=5, max_retries=2)
        check("retryable : lève après retries", False)
    except IsolatedJobError as e:
        check("retryable : lève après retries", "HAILO_COMMUNICATION_CLOSED" in str(e))

    # 3) Erreur non retryable : lève immédiatement (1 seule tentative)
    t0 = time.monotonic()
    try:
        run_isolated(_fail_non_retryable, timeout_s=5, max_retries=5)
        check("non retryable : lève sans retry", False)
    except IsolatedJobError as e:
        check("non retryable : lève sans retry", "model.hef" in str(e))
    check(f"non retryable : rapide ({time.monotonic() - t0:.2f}s < 3s)",
          time.monotonic() - t0 < 3.0)

    # 4) Hang : timeout -> kill, retry, puis IsolatedJobError
    t0 = time.monotonic()
    try:
        run_isolated(_hang, timeout_s=1.0, max_retries=1, retry_delay_s=0.1)
        check("timeout : lève", False)
    except IsolatedJobError as e:
        check("timeout : lève", "timeout" in str(e).lower())
    check(f"timeout : ~2s (mesuré {time.monotonic() - t0:.1f}s)",
          1.5 < time.monotonic() - t0 < 5.0)

    # 5) Mort brutale de l'enfant : retry, puis lève
    try:
        run_isolated(_die, timeout_s=5, max_retries=1, retry_delay_s=0.1)
        check("mort enfant : lève", False)
    except IsolatedJobError:
        check("mort enfant : lève", True)

    # 6) Flaky : échoue 2 fois puis réussit (compteur fichier partagé)
    import tempfile
    counter = os.path.join(tempfile.mkdtemp(), "flaky_counter.txt")
    assert run_isolated(_flaky, (counter,), timeout_s=5, max_retries=3,
                        retry_delay_s=0.1) == "recovered"
    check("flaky : récupère après retries", True)

    print("\n✅ Tous les tests bench/watchdog passent")


if __name__ == "__main__":
    main()
