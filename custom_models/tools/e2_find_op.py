"""E2 probe 3: catch the FIRST atomic op whose computed output shape contains
[1,128,128,768] or [1,128,128,1536] — print class, name, and input shapes."""
import hailo_model_optimization.acceleras.atomic_ops.base_atomic_op as BAO

_orig = BAO.BaseAtomicOp._compute_output_shape
_found = {"n": 0}


def patched(self, input_shape):
    out = _orig(self, input_shape)
    try:
        blob = str(out)
        if ("128, 128, 768" in blob or "128, 128, 1536" in blob) and _found["n"] < 6:
            _found["n"] += 1
            print(f"[CULPRIT #{_found['n']}] {type(self).__name__} name={self.full_name} "
                  f"in={input_shape} out={out}", flush=True)
    except Exception:
        pass
    return out


BAO.BaseAtomicOp._compute_output_shape = patched
print("[probe3] op-level shape watch active")
