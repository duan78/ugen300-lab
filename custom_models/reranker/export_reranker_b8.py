"""export_reranker_b8.py - batch-8 variant of the ms-marco reranker ONNX (perf 2027-01-02).

Same CrossEncoderRerankerBody as export_reranker.py but traced with a BATCH of 8 pairs so one
NPU inference scores 8 query-document pairs (the /v1/rerank throughput lever; run_async is
forbidden on this HEF - native abort, see NpuReranker.rank_async). Calibration is the original
10-pair set tiled to 16 samples (2 full batches of 8).

Usage: .venv/Scripts/python custom_models/reranker/export_reranker_b8.py
Output: custom_models/_downloads/ms_marco_reranker/ms_marco_reranker_b8.onnx (+ calib_reranker_b8.npz)
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "custom_models" / "reranker"))
sys.path.insert(0, str(ROOT / "custom_models" / "multilingual_e5"))
from export_e5_small import OldBertLayer  # noqa: E402

SEQ = 128
H = 12
BATCH = 8


class CrossEncoderRerankerBody(torch.nn.Module):
    def __init__(self, hf_seq_cls, seq_len=SEQ):
        super().__init__()
        bert = hf_seq_cls.bert
        self.h = bert.config.num_attention_heads
        self.layers = torch.nn.ModuleList([OldBertLayer(l, seq_len=seq_len) for l in bert.encoder.layer])
        self.pooler_dense = bert.pooler.dense
        self.classifier = hf_seq_cls.classifier

    def forward(self, hidden, mask_flat):
        b, t, _ = hidden.shape
        mask_4d = mask_flat.reshape(b, t, self.h, t).permute(0, 2, 1, 3)
        x = hidden
        for lyr in self.layers:
            x = lyr(x, mask_4d)
        pooled = torch.tanh(self.pooler_dense(x))
        logits = self.classifier(pooled)
        return logits


def build_pairs(tok, hf, body):
    """The original 10 calibration pairs (copied verbatim from export_reranker.py), verified vs HF."""
    pairs = [
        ("What is the latency of Whisper large-v3-turbo on ASUS UGen300?",
         "The 32-layer Whisper large-v3-turbo encoder runs in 505.2 ms per 10s window on the ASUS UGen300."),
        ("What is the latency of Whisper large-v3-turbo on ASUS UGen300?",
         "YOLO26s runs at 35.9 FPS for 640x640 object detection on Hailo-10H."),
        ("How many concurrent models fit on Hailo-10H?",
         "Up to 17 heterogeneous vision and NLP models coexist on one VDevice before HAILO_RESOURCE_EXHAUSTED."),
        ("How many concurrent models fit on Hailo-10H?",
         "The recipe for chocolate cake requires flour, sugar, eggs, and melted butter."),
        ("What is the usable DRAM capacity of ASUS UGen300?",
         "The ASUS UGen300 has 8 GB LPDDR4X DRAM with ~6.5 GB usable for Qwen3-VL-4B."),
        ("What is the usable DRAM capacity of ASUS UGen300?",
         "In 1804 the first steam locomotive pulled a load of iron along a railway track."),
        ("How does qwen2_1.5b_instruct_compilation.alls compile 28 layers?",
         "It solves block0 and clones it across block1..block27 using the mirror() directive."),
        ("How does qwen2_1.5b_instruct_compilation.alls compile 28 layers?",
         "Rain falls gently on the quiet village while the quick brown fox jumps."),
    ]
    cal_h, cal_m, ref_scores = [], [], []
    with torch.no_grad():
        for q, p in pairs:
            enc = tok(q, p, padding="max_length", truncation=True, max_length=SEQ, return_tensors="pt")
            e = hf.bert.embeddings(input_ids=enc["input_ids"], token_type_ids=enc["token_type_ids"])
            m1 = enc["attention_mask"][0].float()
            m2 = torch.where(m1[None, :] > 0.5, torch.tensor(0.0), torch.tensor(-30.0))
            m_flat = m2.unsqueeze(0).unsqueeze(2).repeat(1, SEQ, H, 1).reshape(1, SEQ, H * SEQ)
            got = body(e, m_flat)[0, 0, 0].item()
            ref = hf(**enc).logits[0, 0].item()
            if abs(got - ref) > 1e-4:
                raise AssertionError(f"Mismatch: got={got} ref={ref}")
            cal_h.append(e.numpy().reshape(1, SEQ, 384))
            cal_m.append(m_flat.numpy().reshape(1, SEQ, H * SEQ))
            ref_scores.append(ref)
    print(f"[reranker-b8] float verification OK ({ref_scores[0]:.2f} vs {ref_scores[1]:.2f})", flush=True)
    return cal_h, cal_m


def main() -> None:
    t0 = time.time()
    out_dir = ROOT / "custom_models" / "_downloads" / "ms_marco_reranker"
    out_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    model_id = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    tok = AutoTokenizer.from_pretrained(model_id)
    hf = AutoModelForSequenceClassification.from_pretrained(model_id).float().eval()
    body = CrossEncoderRerankerBody(hf, seq_len=SEQ).float().eval()

    cal_h, cal_m = build_pairs(tok, hf, body)

    # tile 10 -> 16 samples = exactly 2 full batches of 8 (squeeze the per-sample batch dim 1)
    reps = (BATCH * 2 + len(cal_h) - 1) // len(cal_h)
    h16 = np.stack([(h[0]) for h in (cal_h * reps)[: BATCH * 2]], axis=0).astype(np.float32)  # [16,128,384]
    m16 = np.stack([(m[0]) for m in (cal_m * reps)[: BATCH * 2]], axis=0).astype(np.float32)  # [16,128,1536]

    with torch.no_grad():
        torch.onnx.export(
            body,
            (torch.from_numpy(h16[:BATCH]), torch.from_numpy(m16[:BATCH])),
            str(out_dir / "ms_marco_reranker_b8.onnx"),
            opset_version=9,
            input_names=["hidden", "mask"],
            output_names=["logits"],
            do_constant_folding=True,
            dynamo=False,
        )
    np.savez(out_dir / "calib_reranker_b8.npz", hidden=h16, mask=m16)
    onnx = out_dir / "ms_marco_reranker_b8.onnx"
    print(f"[reranker-b8] wrote {onnx} ({onnx.stat().st_size/1e6:.2f} MB) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
