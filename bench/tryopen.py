"""tryopen.py - opens the device, loads a model, runs N inferences; prints one line. For polling."""
import sys, time
sys.path.insert(0, r"C:\Users\Arnaud\Desktop\ugen300\bench")
import numpy as np
import bench_common as bc
from hailo_platform import FormatType
n = int(sys.argv[1]) if len(sys.argv) > 1 else 2
ok = 0
try:
    v = bc.get_vdevice(retries=1)
    m = v.create_infer_model(str(bc.MODELS / "vision" / "arcface_mobilefacenet.hef"))
    m.input().set_format_type(FormatType.UINT8); m.output().set_format_type(FormatType.FLOAT32)
    cfg = m.configure()
    b = cfg.create_bindings()
    b.input().set_buffer(np.zeros((112, 112, 3), dtype=np.uint8)); b.output().set_buffer(np.zeros((512,), dtype=np.float32))
    for i in range(n):
        cfg.run([b], 10000); ok += 1
    print(f"OK {ok} inferences")
except Exception as e:
    print(f"FAILED after {ok}: {type(e).__name__}: {str(e)[:80]}")
bc.exit_now(0)
