"""
export_reranker.py - Export cross-encoder/ms-marco-MiniLM-L-6-v2 (6-layer BERT reranker,
absent from Hailo Model Zoo) to DFC-friendly ONNX opset 9 + real FR/EN query-passage calibration.
"""
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "multilingual_e5"))
from export_e5_small import OldBertLayer


class CrossEncoderRerankerBody(nn.Module):
    def __init__(self, hf_seq_cls, seq_len=128):
        super().__init__()
        bert = hf_seq_cls.bert
        self.h = bert.config.num_attention_heads
        self.layers = nn.ModuleList([OldBertLayer(l, seq_len=seq_len) for l in bert.encoder.layer])
        self.pooler_dense = bert.pooler.dense
        self.classifier = hf_seq_cls.classifier

    def forward(self, hidden, mask_flat):
        b, t, _ = hidden.shape
        mask_4d = mask_flat.reshape(b, t, self.h, t).permute(0, 2, 1, 3)
        x = hidden
        for lyr in self.layers:
            x = lyr(x, mask_4d)
        # Keep [B, 128, 384] or project all tokens with pooler+cls and take [:, 0, :] on host
        # Wait: linear on [1, 128, 384] -> Conv2d(384 -> 1) in DFC; tanh(pooler(cls)) runs identically!
        pooled = torch.tanh(self.pooler_dense(x))   # [1, 128, 384] -> host picks index 0 ([CLS])
        logits = self.classifier(pooled)            # [1, 128, 1] -> host picks index 0,0!
        return logits


def main():
    t0 = time.time()
    out_dir = Path("custom_models/_downloads/ms_marco_reranker")
    out_dir.mkdir(parents=True, exist_ok=True)
    model_id = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    tok = AutoTokenizer.from_pretrained(model_id)
    hf = AutoModelForSequenceClassification.from_pretrained(model_id).float().eval()
    body = CrossEncoderRerankerBody(hf, seq_len=128).float().eval()
    n_heads = hf.bert.config.num_attention_heads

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
            enc = tok(q, p, padding="max_length", truncation=True, max_length=128, return_tensors="pt")
            e = hf.bert.embeddings(input_ids=enc["input_ids"], token_type_ids=enc["token_type_ids"])
            m1 = enc["attention_mask"][0].float()
            m2 = torch.where(m1[None, :] > 0.5, torch.tensor(0.0), torch.tensor(-30.0))
            m_flat = m2.unsqueeze(0).unsqueeze(2).repeat(1, 128, n_heads, 1).reshape(1, 128, n_heads * 128)
            got = body(e, m_flat)[0, 0, 0].item()
            ref = hf(**enc).logits[0, 0].item()
            if abs(got - ref) > 1e-4:
                raise AssertionError(f"Mismatch: got={got} ref={ref}")
            cal_h.append(e.numpy().reshape(1, 128, 384))
            cal_m.append(m_flat.numpy().reshape(1, 128, n_heads * 128))
            ref_scores.append(ref)
        print(f"[reranker] PyTorch verification OK! Sample scores (rel vs irrel): {ref_scores[0]:.2f} vs {ref_scores[1]:.2f}")

    onnx_path = out_dir / "ms_marco_reranker.onnx"
    with torch.no_grad():
        torch.onnx.export(
            body,
            (torch.from_numpy(cal_h[0]), torch.from_numpy(cal_m[0])),
            str(onnx_path),
            opset_version=9,
            input_names=["hidden", "mask"],
            output_names=["logits"],
            do_constant_folding=True,
            dynamo=False,
        )
    np.savez(
        out_dir / "calib_reranker.npz",
        hidden=np.stack(cal_h, axis=0).astype(np.float32),
        mask=np.stack(cal_m, axis=0).astype(np.float32),
        ref_scores=np.array(ref_scores, dtype=np.float32),
    )
    print(f"[reranker] wrote {onnx_path} ({onnx_path.stat().st_size/1e6:.2f} MB) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
