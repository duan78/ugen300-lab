"""bench/watchdog.py — isolation child-process pour les scripts de bench.

Pattern `a96020183/ugen300-watchdog`, adapté aux scripts de bench : le
code qui touche à la puce tourne dans un **sous-processus isolé** ; le
parent attend un budget, et sur timeout ou mort de l'enfant, il le tue
et réessaie (jusqu'à `max_retries`). Le verrou `bench/.LOCK` (flock) est
libéré automatiquement à la mort de l'enfant — pas de nettoyage manuel.

Contrairement au watchdog de nest-detection (fallback CPU par appel),
ici il n'y a pas de fallback : un bench HEF n'a pas d'équivalent CPU.
Le but est de **ne pas perdre la session** quand la carte décroche :
l'appelant récupère une erreur propre (ou un résultat après retry) au
lieu d'un crash du processus principal.

Usage :
    from watchdog import run_isolated, IsolatedJobError
    row = run_isolated(bench_vision_run, (hef, frames, warmup),
                       timeout_s=120, max_retries=2, label="vision")

Le `target` doit être une fonction **top-level** (fork-safe) retournant
un objet sérialisable (dict / list). Il ne doit **pas** appeler
`bc.exit_now()` ni `bc.save()` : le parent s'en charge.
"""
from __future__ import annotations

import multiprocessing as mp
import queue
import time
import traceback
from typing import Any, Callable, Tuple

# Messages qui justifient un retry (drops USB / carte non prête).
# Tout autre échec (mauvais chemin, HEF invalide…) est relancé immédiatement.
_RETRYABLE = ("HAILO_", "COMMUNICATION", "TIMEOUT", "TIMED OUT", "NOT READY",
              "LIBUSB", "DEVICE DISAPPEARED", "WEDGED", "OUT_OF_PHYSICAL_DEVICES")


class IsolatedJobError(RuntimeError):
    """Le job isolé a échoué après tous les retries (ou n'est pas retryable)."""


def _child_main(res_q, target: Callable, args: Tuple[Any, ...]) -> None:
    """Enfant : exécute target(*args) et renvoie le résultat par la queue."""
    try:
        res_q.put(("ok", target(*args)))
    except BaseException:  # noqa: BLE001 — l'enfant doit toujours répondre
        res_q.put(("error", traceback.format_exc()))


def _kill(child: mp.Process) -> None:
    if child.is_alive():
        child.terminate()
        child.join(timeout=5.0)
        if child.is_alive():
            child.kill()
            child.join(timeout=2.0)
    child.join(timeout=1.0)


def run_isolated(target: Callable, args: Tuple[Any, ...] = (),
                 timeout_s: float = 120.0, max_retries: int = 2,
                 label: str = "job", retry_delay_s: float = 2.0) -> Any:
    """Exécute target(*args) dans un sous-processus isolé, avec retries.

    Retourne le résultat du target. Lève IsolatedJobError après
    `max_retries` échecs retryables (timeout / mort de l'enfant / erreur
    HAILO_*), ou immédiatement pour les erreurs non retryables.
    """
    ctx = mp.get_context("fork")
    last_error = None
    for attempt in range(max_retries + 1):
        res_q: mp.Queue = ctx.Queue()
        child = ctx.Process(target=_child_main, args=(res_q, target, args),
                            daemon=True, name=f"watchdog-{label}")
        child.start()
        # Polling : détecter la mort de l'enfant sans attendre le timeout
        # (un enfant mort ne met rien dans la queue).
        deadline = time.monotonic() + timeout_s
        timed_out = False
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                timed_out = True
                break
            try:
                status, payload = res_q.get(timeout=min(0.5, remaining))
                break
            except queue.Empty:
                if not child.is_alive():
                    status, payload = None, None
                    break
        if timed_out:
            last_error = f"timeout {timeout_s}s (tentative {attempt + 1}/{max_retries + 1})"
            print(f"[watchdog:{label}] {last_error} — kill de l'enfant", flush=True)
            _kill(child)
            if attempt < max_retries:
                time.sleep(retry_delay_s)
                continue
            raise IsolatedJobError(f"{label}: {last_error}") from None
        _kill(child)  # l'enfant a répondu (ou est déjà mort) : on le range
        if status == "ok":
            if attempt:
                print(f"[watchdog:{label}] succès après {attempt} retry(s)", flush=True)
            return payload
        if status is None:  # mort brutale, rien dans la queue
            last_error = f"enfant mort sans réponse (tentative {attempt + 1}/{max_retries + 1})"
            print(f"[watchdog:{label}] {last_error} — retry", flush=True)
            if attempt < max_retries:
                time.sleep(retry_delay_s)
                continue
            raise IsolatedJobError(f"{label}: {last_error}") from None
        last_error = payload
        retryable = any(tok in payload.upper() for tok in _RETRYABLE)
        print(f"[watchdog:{label}] échec tentative {attempt + 1}/{max_retries + 1} "
              f"({'retryable' if retryable else 'non retryable'})", flush=True)
        if not retryable or attempt >= max_retries:
            raise IsolatedJobError(f"{label} a échoué:\n{payload}") from None
        time.sleep(retry_delay_s)
    raise IsolatedJobError(f"{label}: {last_error}")  # pragma: no cover
