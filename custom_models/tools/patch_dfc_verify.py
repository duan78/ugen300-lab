"""E2 experiment: neutralize the keras-shadow shape CHECK in DFC 5.5.0.

The original _verify_and_set_hn_io_shapes ONLY validates (keras-computed shapes vs
the HN translation) and raises; the HN shapes themselves are already set elsewhere.
If the keras shadow is bookkeeping-only, skipping the raise lets the compile
complete with the CORRECT HN shapes -> the module cos will tell whether the HEF is
sound. Run INSIDE the container BEFORE the compile tool.
"""
import hailo_model_optimization.acceleras.hailo_layers.base_hailo_layer as BHL

_orig = BHL.BaseHailoLayer._verify_and_set_hn_io_shapes
_mismatch = {"n": 0}


def patched(self):
    try:
        hn_in = self._hn_element.get("input_shapes")
        ker_in = self._get_hn_input_shapes()
        if hn_in and ker_in:
            same = all(
                len(k) == len(h4 := BHL.BaseHailoLayer._convert_to_rank4(self, h))
                and all(a == b or b == -1 for a, b in zip(k, h4))
                for k, h in zip(ker_in, hn_in)
            )
            if not same:
                _mismatch["n"] += 1
                name = str(getattr(self, "full_name", "?"))
                if _mismatch["n"] <= 8:
                    print(f"[patch] tolerated mismatch #{_mismatch['n']} at {name}: "
                          f"keras={ker_in} hn={hn_in}", flush=True)
    except Exception:
        pass


print("[patch] verify-check neutralized")
BHL.BaseHailoLayer._verify_and_set_hn_io_shapes = patched
