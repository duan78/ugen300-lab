# Post forum Hailo (à publier sur community.hailo.ai, threads 19368 / 19685 / 20105)

Titre : Hailo-10H USB (ASUS UGen300): measured requests — Whisper large-v3-turbo HEF, Ministral-3 3B HEF, logits/constrained output

---

Hello Hailo team,

We benchmarked the ASUS UGen300 USB (Hailo-10H, 8 GB, HailoRT 5.5.0, Windows 11) end-to-end:
226 zoo HEFs measured, custom vision models compiled with DFC 5.5.0, and a chunked
whisper-large-v3-turbo pipeline running on the module. Repo (code + results):
https://github.com/duan78/ugen300

Measured on the module (USB adds 12–25 ms per synchronous call; decode ≈ 15.4 GB/s ÷ HEF
size; context capped at 2048 tokens in all GenAI HEFs):

- LLM: Llama3.2-1B 10.2 tok/s, Qwen3-4B 2.1 tok/s (FR quality 88 % on a 34-question probe).
- VLM: Qwen3-VL-2B TTFT 1.5 s; Qwen3-VL-4B 100 % on OCR/chart/counting (needs
  optimize_memory_on_device=True).
- STT: Whisper-Medium 1× realtime, 19 % WER French; Parakeet TDT 0.6B (community 6-HEF set)
  9–11× realtime, WER 0–2.6 % English but 28–30 % French.
- Custom whisper-large-v3-turbo by 10 s chunks: encoder 505 ms/10 s window on NPU, hybrid
  3.1–4.2× realtime (EN WER 2.3–3.5 %, FR 14.3 %). In 100 % HEF the quality collapses
  (WER 100 %) — root cause found: a massive-activation sink at block 20 (±278 on ~5 of
  1280 channels) vs a ~1-amplitude bulk. Per-tensor INT8 (the only activation mode on 10H)
  then has resolution ~2.2 and drowns the bulk: raw cosine says 0.99 (dominated by the
  sink channels) but per-token standardized cosine is 0.2 and post-LayerNorm cosine 0.05.
  QuaRot folds the peak to ±57 but the bulk is still lost (resolution 0.45). a16_w16/a16_w8
  hit allocator walls on the target ("precision_change" unsupported on residual adds,
  LayerNorm decomposition crashes in 16-bit on 3D tensors). Question: is per-channel
  activation quantization or a 16-bit residual path available on Hailo-10H for such
  transformers? A Whisper large-v3-turbo HEF compiled with your internal (Saitama-style)
  flow would sidestep all of this.

Requests:

1. A Whisper large-v3-turbo (or large-v3) HEF for hailo10h — it would be the best STT on this
   module (projected 2.6–2.9× realtime between Small and Medium with much better accuracy).
2. Aministral-3 3B Instruct HEF (Apache-2.0, fits 8 GB) and/or exposure of logits/logprobs
   + constrained (grammar/JSON) decoding on Hailo-10H — currently not exposed (thread 20105);
   we measure 83 % first-pass JSON schema rate and rely on retries.
3. Confirmation of the 2048-token context cap: is it a software parameter (cache_size in the
   .alls / hailo-config.json) that a recompile can raise to 4k/8k, and is sliding-window
   attention (sliding_cache_size) usable for Mistral/Gemma-style long context on 10H?

Happy to share detailed measurements. Thanks!
