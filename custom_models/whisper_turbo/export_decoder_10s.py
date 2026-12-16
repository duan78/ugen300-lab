"""
export_decoder_10s.py - Export Whisper large-v3-turbo 4-layer static decoder (10s_no_kqs_decoder)
in Hailo-10H DFC-friendly ONNX format (opset 9).

Matches Hailo's official whisper_*_10s_no_kqs_decoder contract:
  IN1 (enc_out): [1, 500, 1280]  (10s encoder hidden states)
  IN2 (tok_emb): [1, 64, 1280]   (token_embedding + positional_embedding computed on host)
  OUT (4 splits): [1, 64, 12967], [1, 64, 12967], [1, 64, 12966], [1, 64, 12966] -> 51866 vocab logits

No KV-cache needed: all 4 layers run in one static pass!
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import whisper


class CausalSelfMHA(torch.nn.Module):
    def __init__(self, attn, seq_len=64):
        super().__init__()
        c = attn.out.in_features
        self.h = attn.n_head
        self.dk = c // self.h
        self.scale = self.dk ** -0.5
        self.wqkv = torch.nn.Parameter(
            torch.cat([attn.query.weight, attn.key.weight, attn.value.weight], 0).t().contiguous()
        )
        self.bqkv = torch.nn.Parameter(
            torch.cat([attn.query.bias, torch.zeros_like(attn.query.bias), attn.value.bias])
        )
        self.wo = torch.nn.Parameter(attn.out.weight.t().contiguous())
        self.bo = torch.nn.Parameter(attn.out.bias)
        mask = torch.full((seq_len, seq_len), -30.0)
        mask = torch.triu(mask, diagonal=1).reshape(1, 1, seq_len, seq_len)
        self.register_buffer("mask", mask)

    def forward(self, x):
        b, t, c = x.shape
        qkv = torch.matmul(x, self.wqkv) + self.bqkv
        qkv = qkv.reshape(b, t, 3, self.h, self.dk).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        att = torch.matmul(q, k.transpose(-1, -2)) * self.scale + self.mask
        att = torch.softmax(att, dim=-1)
        y = torch.matmul(att, v).transpose(1, 2).reshape(b, t, c)
        return torch.matmul(y, self.wo) + self.bo


class CrossMHA(torch.nn.Module):
    def __init__(self, attn, head_groups=4):
        super().__init__()
        c = attn.out.in_features
        self.h = attn.n_head
        self.dk = c // self.h
        self.scale = self.dk ** -0.5
        self.head_groups = head_groups
        self.h_per_g = self.h // head_groups
        self.c_per_g = self.h_per_g * self.dk
        wq = attn.query.weight.chunk(head_groups, dim=0)
        bq = attn.query.bias.chunk(head_groups, dim=0)
        wk = attn.key.weight.chunk(head_groups, dim=0)
        wv = attn.value.weight.chunk(head_groups, dim=0)
        bk = torch.zeros_like(attn.query.bias).chunk(head_groups, dim=0)
        bv = attn.value.bias.chunk(head_groups, dim=0)
        self.wqs = torch.nn.ParameterList([torch.nn.Parameter(wq[g].t().contiguous()) for g in range(head_groups)])
        self.bqs = torch.nn.ParameterList([torch.nn.Parameter(bq[g].contiguous()) for g in range(head_groups)])
        self.wkvs = torch.nn.ParameterList([
            torch.nn.Parameter(torch.cat([wk[g], wv[g]], 0).t().contiguous()) for g in range(head_groups)
        ])
        self.bkvs = torch.nn.ParameterList([
            torch.nn.Parameter(torch.cat([bk[g], bv[g]], 0).contiguous()) for g in range(head_groups)
        ])
        self.wo = torch.nn.Parameter(attn.out.weight.t().contiguous())
        self.bo = torch.nn.Parameter(attn.out.bias.clone())

    def forward(self, x, xa):
        b, t, c = x.shape
        s = xa.shape[1]
        ys = []
        for g in range(self.head_groups):
            q = (torch.matmul(x, self.wqs[g]) + self.bqs[g]).reshape(b, t, self.h_per_g, self.dk).permute(0, 2, 1, 3)
            kv = (torch.matmul(xa, self.wkvs[g]) + self.bkvs[g]).reshape(b, s, 2, self.h_per_g, self.dk).permute(2, 0, 3, 1, 4)
            k, v = kv[0], kv[1]
            att = torch.matmul(q, k.transpose(-1, -2)) * self.scale
            att = torch.softmax(att, dim=-1)
            y = torch.matmul(att, v).transpose(1, 2).reshape(b, t, self.c_per_g)
            ys.append(y)
        y_all = torch.cat(ys, dim=-1) if len(ys) > 1 else ys[0]
        return torch.matmul(y_all, self.wo) + self.bo


class DecoderBlock(torch.nn.Module):
    def __init__(self, blk, seq_len=64):
        super().__init__()
        self.attn_ln = blk.attn_ln
        self.attn = CausalSelfMHA(blk.attn, seq_len=seq_len)
        self.cross_attn_ln = blk.cross_attn_ln
        self.cross_attn = CrossMHA(blk.cross_attn)
        self.mlp_ln = blk.mlp_ln
        self.fc1 = blk.mlp[0]
        self.fc2 = blk.mlp[2]

    def forward(self, x, xa):
        x = x + self.attn(self.attn_ln(x))
        x = x + self.cross_attn(self.cross_attn_ln(x), xa)
        return x + self.fc2(F.gelu(self.fc1(self.mlp_ln(x))))


class StaticDecoder10s(torch.nn.Module):
    def __init__(self, dec, seq_len=64, n_splits=4, body_only=False):
        super().__init__()
        self.body_only = body_only
        self.blocks = torch.nn.ModuleList([DecoderBlock(b, seq_len=seq_len) for b in dec.blocks])
        self.ln = dec.ln
        if not body_only:
            w = dec.token_embedding.weight.detach().clone()  # [51866, 1280]
            chunks = torch.tensor_split(w, n_splits, dim=0)
            self.heads = torch.nn.ParameterList([torch.nn.Parameter(ch.t().contiguous()) for ch in chunks])

    def forward(self, enc_out, tok_emb):
        h = tok_emb
        for blk in self.blocks:
            h = blk(h, enc_out)
        h = self.ln(h)
        if self.body_only:
            return h
        return tuple(torch.matmul(h, w) for w in self.heads)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pt-dir", default="custom_models/_downloads/whisper_openai_pt")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seq-len", type=int, default=64)
    ap.add_argument("--audio-ctx", type=int, default=500)
    ap.add_argument("--body-only", action="store_true", help="export 4 decoder blocks + ln without 64x51866 LM head")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()

    model = whisper.load_model("large-v3-turbo", download_root=a.pt_dir).float().eval()
    dec = StaticDecoder10s(model.decoder, seq_len=a.seq_len, body_only=a.body_only).float().eval()

    enc_out = torch.randn(1, a.audio_ctx, 1280)
    tok_ids = torch.randint(0, 50000, (1, a.seq_len))
    with torch.no_grad():
        tok_emb = model.decoder.token_embedding(tok_ids) + model.decoder.positional_embedding[: a.seq_len]
        if a.check and not a.body_only:
            ref = model.decoder(tok_ids, enc_out)
            got = torch.cat(dec(enc_out, tok_emb), dim=-1)
            diff = (ref - got).abs().max().item()
            print(f"[check] StaticDecoder10s vs OpenAI decoder: max abs diff = {diff:.2e}")
            assert diff < 1e-3, f"Mismatch too large: {diff}"

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"whisper_turbo_dec{'_body' if a.body_only else ''}_10s_seq{a.seq_len}"
    onnx_path = out / f"{tag}.onnx"
    out_names = ["hidden"] if a.body_only else ["logits_0", "logits_1", "logits_2", "logits_3"]
    with torch.no_grad():
        torch.onnx.export(
            dec, (enc_out, tok_emb), str(onnx_path),
            opset_version=9,
            input_names=["enc_out", "tok_emb"],
            output_names=out_names,
            do_constant_folding=True,
            dynamo=False,
        )
    np.savez(
        out / "decoder_embeddings.npz",
        token_embedding=model.decoder.token_embedding.weight.detach().numpy().astype(np.float16),
        positional_embedding=model.decoder.positional_embedding[: a.seq_len].detach().numpy().astype(np.float16),
    )
    info = {
        "file": onnx_path.name,
        "net_name": tag,
        "inputs": {"enc_out": list(enc_out.shape), "tok_emb": list(tok_emb.shape)},
        "outputs": out_names,
        "seq_len": a.seq_len,
        "audio_ctx": a.audio_ctx,
        "body_only": bool(a.body_only),
        "vocab_size": int(model.decoder.token_embedding.weight.shape[0]),
    }
    (out / f"{tag}.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    outs = sess.run(None, {"enc_out": enc_out.numpy(), "tok_emb": tok_emb.numpy()})
    got_ort = outs[0] if a.body_only else np.concatenate(outs, axis=-1)
    with torch.no_grad():
        ref_np = (dec(enc_out, tok_emb) if a.body_only else torch.cat(dec(enc_out, tok_emb), dim=-1)).numpy()
    print(f"[export] {onnx_path} ({onnx_path.stat().st_size / 1e6:.1f} MB) | ORT diff = {np.abs(got_ort - ref_np).max():.2e}")


if __name__ == "__main__":
    main()
