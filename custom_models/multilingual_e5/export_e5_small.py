"""
export_e5_small.py - Export intfloat/multilingual-e5-small 12-layer Transformer body
(French + English + 100 languages) to DFC-friendly ONNX opset 9 + real NHWC calibration set.

Input:
  - hidden: [1, 128, 384] (token + pos + type embeddings computed on host in <0.1 ms)
  - mask  : [1, 128, 128] (additive 0.0 / -30.0 attention mask; -30.0 avoids INT8 range crush!)
Output:
  - hidden_out: [1, 128, 384] (mean-pooled + L2-normalized on host)
"""
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


class OldBertSelfAttn(nn.Module):
    def __init__(self, sa, seq_len=128):
        super().__init__()
        self.h = sa.num_attention_heads
        self.dk = sa.attention_head_size
        self.scale = self.dk ** -0.5
        self.wqkv = nn.Parameter(
            torch.cat([sa.query.weight, sa.key.weight, sa.value.weight], dim=0).t().contiguous()
        )
        self.bqkv = nn.Parameter(
            torch.cat([sa.query.bias, sa.key.bias, sa.value.bias], dim=0).contiguous()
        )

    def forward(self, x, mask_4d):
        b, t, c = x.shape
        qkv = torch.matmul(x, self.wqkv) + self.bqkv
        qkv = qkv.reshape(b, t, 3, self.h, self.dk).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        att = torch.matmul(q, k.transpose(-1, -2)) * self.scale + mask_4d
        att = torch.softmax(att, dim=-1)
        return torch.matmul(att, v).transpose(1, 2).reshape(b, t, c)


class OldBertLayer(nn.Module):
    def __init__(self, layer, seq_len=128):
        super().__init__()
        self.self_attn = OldBertSelfAttn(layer.attention.self, seq_len=seq_len)
        self.wo = layer.attention.output.dense
        self.ln1 = layer.attention.output.LayerNorm
        self.fc1 = layer.intermediate.dense
        self.fc2 = layer.output.dense
        self.ln2 = layer.output.LayerNorm

    def forward(self, x, mask_4d):
        y = self.self_attn(x, mask_4d)
        x = self.ln1(x + self.wo(y))
        h = F.gelu(self.fc1(x))
        return self.ln2(x + self.fc2(h))


class MultilingualE5Body(nn.Module):
    def __init__(self, hf_model, seq_len=128):
        super().__init__()
        self.h = hf_model.config.num_attention_heads
        self.layers = nn.ModuleList([OldBertLayer(l, seq_len=seq_len) for l in hf_model.encoder.layer])

    def forward(self, hidden, mask_flat):
        # mask_flat: [B, 128, 128 * H] -> reshape to [B, H, 128, 128] (zero broadcast in Hailo NHWC!)
        b, t, _ = hidden.shape
        mask_4d = mask_flat.reshape(b, t, self.h, t).permute(0, 2, 1, 3)
        x = hidden
        for lyr in self.layers:
            x = lyr(x, mask_4d)
        return x


def main():
    t0 = time.time()
    out_dir = Path("custom_models/_downloads/multilingual_e5_small")
    out_dir.mkdir(parents=True, exist_ok=True)
    model_id = "intfloat/multilingual-e5-small"
    tok = AutoTokenizer.from_pretrained(model_id)
    hf = AutoModel.from_pretrained(model_id).float().eval()
    body = MultilingualE5Body(hf, seq_len=128).float().eval()
    n_heads = hf.config.num_attention_heads

    # Real French + English sentences for calibration + accuracy check
    sentences = [
        "query: Quelle est la latence de Whisper large-v3-turbo sur l'ASUS UGen300 ?",
        "passage: Les 32 couches de Whisper large-v3-turbo tournent en 505 ms sur l'ASUS UGen300.",
        "query: How many concurrent models fit on the Hailo-10H NPU?",
        "passage: Up to 17 heterogeneous vision and NLP models run simultaneously on one VDevice.",
        "query: Pourquoi les blocs 20 à 31 posent-ils un problème en INT8 ?",
        "passage: Au bloc 20, Whisper injecte un outlier massif de 278 qui écrase la quantification INT8.",
        "query: Comment fonctionne la directive mirror dans qwen2_1.5b_instruct_compilation.alls ?",
        "passage: Le compilateur Hailo résout uniquement block0 puis le clone sur block1 à block27 via mirror.",
        "query: What is the memory capacity of the ASUS UGen300?",
        "passage: The ASUS UGen300 features a Hailo-10H accelerator with 8 GB LPDDR4X memory over USB 3.2.",
        "query: Peut-on faire tourner un RAG 100 % local sur le NPU ?",
        "passage: Oui, MiniLM ou E5-small et Qwen3-4B coexistent simultanément sur un unique VDevice.",
        "query: Quelle est la précision du décodeur Whisper 4 couches en HEF ?",
        "passage: Le décodeur 4 couches tourne à 157 ms par token et atteint 0% WER sur en_5s.wav.",
        "query: Explain the QuaRot Hadamard rotation for transformer quantization.",
        "passage: Multiplying activations by an orthogonal Hadamard matrix spreads outlier spikes across channels.",
    ]

    cal_h, cal_m, ref_vecs = [], [], []
    with torch.no_grad():
        for s in sentences:
            enc = tok(s, padding="max_length", truncation=True, max_length=128, return_tensors="pt")
            e = hf.embeddings(input_ids=enc["input_ids"], token_type_ids=enc.get("token_type_ids"))
            m1 = enc["attention_mask"][0].float()  # [128]
            m2 = torch.where(m1[None, :] > 0.5, torch.tensor(0.0), torch.tensor(-30.0))  # [1, 128]
            m_flat = m2.unsqueeze(0).unsqueeze(2).repeat(1, 128, n_heads, 1).reshape(1, 128, n_heads * 128)
            got = body(e, m_flat)
            ref = hf(**enc).last_hidden_state
            if len(cal_h) == 0:
                diff = (got - ref).abs().max().item()
                print(f"[e5-export] OldBert vs HF max_abs_diff = {diff:.2e}")
                assert diff < 1e-4, f"Too large diff: {diff}"
            cal_h.append(e.numpy().reshape(1, 128, 384))
            cal_m.append(m_flat.numpy().reshape(1, 128, n_heads * 128))
            v = (ref[0].numpy() * m1.numpy()[:, None]).sum(0) / max(1.0, float(m1.sum()))
            ref_vecs.append(v / (np.linalg.norm(v) + 1e-12))

    # Export ONNX opset 9
    onnx_path = out_dir / "multilingual_e5_small_body.onnx"
    with torch.no_grad():
        torch.onnx.export(
            body,
            (torch.from_numpy(cal_h[0]), torch.from_numpy(cal_m[0])),
            str(onnx_path),
            opset_version=9,
            input_names=["hidden", "mask"],
            output_names=["hidden_out"],
            do_constant_folding=True,
            dynamo=False,
        )
    np.savez(
        out_dir / "calib_e5.npz",
        hidden=np.stack(cal_h, axis=0).astype(np.float32),  # [16, 1, 128, 384]
        mask=np.stack(cal_m, axis=0).astype(np.float32),    # [16, 1, 128, 1536]
        ref_vecs=np.stack(ref_vecs, axis=0).astype(np.float32),
    )
    print(f"[e5-export] wrote {onnx_path} ({onnx_path.stat().st_size/1e6:.2f} MB) + calib_e5.npz in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
