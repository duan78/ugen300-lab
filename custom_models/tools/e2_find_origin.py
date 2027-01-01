"""E2 probe 2: log the FIRST layer whose rebuilt keras shapes contain [1,128,128,*] —
the origin of the wrong-shape chain. Combined with the verify neutralization."""
import hailo_model_optimization.acceleras.hailo_layers.base_hailo_layer as BHL

_orig_verify = BHL.BaseHailoLayer._verify_and_set_hn_io_shapes


def patched_verify(self):
    pass  # neutralized


BHL.BaseHailoLayer._verify_and_set_hn_io_shapes = patched_verify

_orig_build = BHL.BaseHailoLayer.build
_found = {"logged": False}


def patched_build(self, input_shape):
    name = str(getattr(self, "full_name", "?"))
    short = name.split("/")[-1]
    if not _found["logged"]:
        try:
            shapes = getattr(self, "input_shapes", None)
            out = getattr(self, "output_shapes", None)
            blob = str(shapes) + str(out) + str(input_shape)
            if ("128, 128, 768" in blob or "128, 128, 1536" in blob)                     and "input_layer" not in short:
                # first wrong-shape sighting in the rebuild
                _found["logged"] = True
                print(f"[ORIGIN?] {short} ({type(self).__name__}) in={input_shape} "
                      f"in_shapes={shapes} out={out}", flush=True)
        except Exception:
            pass
    return _orig_build(self, input_shape)


BHL.BaseHailoLayer.build = patched_build
print("[probe2] origin hunt active")
