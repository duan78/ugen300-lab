"""E2 probe: log keras input/output shapes of the attention chain layers at EVERY
build during the quantized rebuild, to locate the reshape that produces
[1,128,128,1536] where the HN says [1,1,128,1536].

Combines the verify neutralization (to let the rebuild proceed) with build logging.
Run INSIDE the container, cwd=/tmp, BEFORE the optimize call.
"""
import hailo_model_optimization.acceleras.hailo_layers.base_hailo_layer as BHL

# 1. neutralize the verify raise
_orig_verify = BHL.BaseHailoLayer._verify_and_set_hn_io_shapes


def patched_verify(self):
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
                name = str(getattr(self, "full_name", "?"))
                print(f"[verify-tolerated] {name}: keras={ker_in} hn={hn_in}", flush=True)
    except Exception:
        pass


BHL.BaseHailoLayer._verify_and_set_hn_io_shapes = patched_verify

# 2. log shapes at build time for the attention-chain layers
_orig_build = BHL.BaseHailoLayer.build
_targets = ("softmax1", "matmul2", "conv4", "conv5", "matmul1", "mul_and_add")
_build_counts = {}


def patched_build(self, input_shape):
    name = str(getattr(self, "full_name", ""))
    short = name.split("/")[-1]
    if any(short.startswith(t) or short == t for t in _targets):
        _build_counts[name] = _build_counts.get(name, 0) + 1
        n = _build_counts[name]
        try:
            ops = []
            fl = self._init_flow()
            for node in getattr(fl, "nodes", []) or []:
                ops.append(f"{type(node).__name__}:{getattr(node, 'output_shapes', None)}")
        except Exception as e:
            ops = [f"flow err {type(e).__name__}"]
        print(f"[build#{n}] {short} ({type(self).__name__}) in={input_shape} "
              f"self.input_shapes={getattr(self, 'input_shapes', None)} "
              f"self.output_shapes={getattr(self, 'output_shapes', None)}", flush=True)
        for o in ops[:4]:
            print(f"    op {o}", flush=True)
    return _orig_build(self, input_shape)


BHL.BaseHailoLayer.build = patched_build
print("[probe] logging active for:", _targets)
