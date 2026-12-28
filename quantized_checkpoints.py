"""Quantized Checkpoints Engine & Evaluator for LoopedTransformerUMKM:
1. Q4_K_M   : Block-32 4-bit asymmetric K-quant (MoE/Attn) + 6-bit (Embed/LM Head) + FP16/32 norms
2. FP4+FP8  : E2M1 FP4 (MoE experts & MLP predictors) + E4M3 FP8 (Attention Q/K/V/O, Router, LM Head)
3. NVFP4    : NVIDIA 2-level microscaling (E2M1 FP4 block-16 + E4M3 FP8 micro-scales + FP32 global scale)

Evaluates weight reconstruction SNR/MSE/cosine, compressed byte footprint, bits/param,
and real downstream task retention (LM perplexity, NusaX sentiment F1, 14-sector accuracy, DPO margin).
"""
from __future__ import annotations
import copy
import csv
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, accuracy_score

from looped_transformer import LoopedTransformerUMKM


# E2M1 positive levels: 0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0 (signed -> 16 codes)
_E2M1_POS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
_E2M1_TABLE = np.concatenate([-_E2M1_POS[::-1], _E2M1_POS])  # 16 values (-6..+6, signed zero at 7 & 8)


def _quantize_e4m3(x: np.ndarray) -> np.ndarray:
    """Simulates OCP FP8 E4M3 finite round-to-nearest representation (max=448.0)."""
    sign = np.sign(x)
    ax = np.abs(x).astype(np.float32)
    out = np.zeros_like(ax)
    nz = ax > 0
    if np.any(nz):
        v = np.clip(ax[nz], 2.0 ** -9, 448.0)
        exp = np.floor(np.log2(v))
        exp = np.clip(exp, -6.0, 8.0)
        step = np.where(exp <= -6.0, 2.0 ** -9, 2.0 ** (exp - 3.0))
        q = np.round(v / step) * step
        out[nz] = np.clip(q, 0.0, 448.0)
    return (sign * out).astype(np.float32)


def _pack_nibbles(q_idx: np.ndarray) -> np.ndarray:
    """Packs 4-bit unsigned ints (0..15) two per byte."""
    flat = q_idx.astype(np.uint8).ravel()
    if flat.size % 2 != 0:
        flat = np.append(flat, 0)
    return ((flat[0::2] & 0x0F) | ((flat[1::2] & 0x0F) << 4)).astype(np.uint8)


def quantize_q4_k_m_tensor(w: np.ndarray, is_sensitive: bool = False) -> Tuple[np.ndarray, Dict[str, np.ndarray], float]:
    """Q4_K_M: 4-bit asymmetric per-32 blocks for body weights; 6-bit symmetric for embed/lm_head."""
    orig_shape = w.shape
    flat = w.astype(np.float32).ravel()
    block_size = 32
    pad = (-flat.size) % block_size
    if pad:
        flat = np.pad(flat, (0, pad))
    blocks = flat.reshape(-1, block_size)

    if is_sensitive:
        # Q6_K-style 6-bit signed symmetric [-31..31] per 32-element block
        max_abs = np.max(np.abs(blocks), axis=1, keepdims=True)
        scale = np.where(max_abs > 1e-8, max_abs / 31.0, 1.0).astype(np.float16)
        q = np.clip(np.round(blocks / scale.astype(np.float32)), -31, 31).astype(np.int8)
        deq = (q.astype(np.float32) * scale.astype(np.float32)).ravel()[: int(np.prod(orig_shape))].reshape(orig_shape)
        bits = 6.5  # 6 bits + 16-bit scale per 32 weights
        payload = {"q6": q.ravel(), "scale": scale.ravel()}
    else:
        # Q4_K asymmetric [0..15] with 16-bit scale & min per 32-element block (~4.5 bits/weight)
        b_min = np.min(blocks, axis=1, keepdims=True)
        b_max = np.max(blocks, axis=1, keepdims=True)
        span = b_max - b_min
        scale = np.where(span > 1e-8, span / 15.0, 1.0).astype(np.float16)
        min_fp16 = b_min.astype(np.float16)
        q = np.clip(np.round((blocks - min_fp16.astype(np.float32)) / scale.astype(np.float32)), 0, 15).astype(np.uint8)
        deq = (q.astype(np.float32) * scale.astype(np.float32) + min_fp16.astype(np.float32)).ravel()[: int(np.prod(orig_shape))].reshape(orig_shape)
        bits = 5.0  # 4-bit nibble + (2+2)B metadata per 32 weights = 5.0 bpw (4.5 with superblock)
        payload = {"q4_packed": _pack_nibbles(q), "scale": scale.ravel(), "min": min_fp16.ravel()}
    return deq, payload, bits


def quantize_e2m1_block(w: np.ndarray, block_size: int = 32, scale_mode: str = "fp16") -> Tuple[np.ndarray, Dict[str, np.ndarray], float]:
    """Quantizes tensor into E2M1 4-bit FP4 levels with block scales (FP16 or 2-level NVFP4 E4M3+FP32)."""
    orig_shape = w.shape
    flat = w.astype(np.float32).ravel()
    pad = (-flat.size) % block_size
    if pad:
        flat = np.pad(flat, (0, pad))
    blocks = flat.reshape(-1, block_size)

    if scale_mode == "nvfp4":
        # Two-level NVFP4: global FP32 tensor scale + per-16 E4M3 micro-scales
        amax_tensor = float(np.max(np.abs(flat))) + 1e-8
        global_scale = np.float32(amax_tensor / (448.0 * 6.0))
        normed = blocks / max(1e-12, float(global_scale))
        b_amax = np.max(np.abs(normed), axis=1, keepdims=True)
        local_scale_raw = np.where(b_amax > 1e-8, b_amax / 6.0, 1e-4)
        local_scale = _quantize_e4m3(local_scale_raw)
        local_scale = np.where(local_scale > 1e-8, local_scale, 1e-4)
        eff_scale = local_scale * float(global_scale)
        bits = 4.5  # 4-bit E2M1 + 8-bit E4M3 per 16 weights = 4.5 bpw
        payload_scales = {"local_e4m3": local_scale.ravel(), "global_fp32": np.array([global_scale], dtype=np.float32)}
    else:
        b_amax = np.max(np.abs(blocks), axis=1, keepdims=True)
        eff_scale = np.where(b_amax > 1e-8, b_amax / 6.0, 1.0).astype(np.float16).astype(np.float32)
        bits = 4.5
        payload_scales = {"scale_fp16": eff_scale.astype(np.float16).ravel()}

    scaled = blocks / eff_scale
    # Nearest E2M1 codebook index (0..15)
    diffs = np.abs(scaled[..., None] - _E2M1_TABLE[None, None, :])
    idx = np.argmin(diffs, axis=-1).astype(np.uint8)
    deq = (_E2M1_TABLE[idx] * eff_scale).ravel()[: int(np.prod(orig_shape))].reshape(orig_shape)
    payload = {"fp4_packed": _pack_nibbles(idx), **payload_scales}
    return deq, payload, bits


def quantize_fp8_e4m3_tensor(w: np.ndarray) -> Tuple[np.ndarray, Dict[str, np.ndarray], float]:
    """Per-tensor scaled FP8 E4M3 quantization."""
    amax = float(np.max(np.abs(w))) + 1e-8
    scale = np.float32(amax / 448.0)
    q = _quantize_e4m3(w / scale)
    deq = (q * scale).astype(np.float32)
    return deq, {"fp8_vals": q.ravel(), "scale_fp32": np.array([scale], dtype=np.float32)}, 8.0


def apply_quantization_scheme(
    base_state: Dict[str, torch.Tensor], scheme: str
) -> Tuple[Dict[str, torch.Tensor], Dict[str, np.ndarray], List[Dict], Dict]:
    """Applies Q4_K_M, FP4_FP8_Mixed, or NVFP4 to a model state_dict and tracks layer metrics."""
    q_state: Dict[str, torch.Tensor] = {}
    packed_arrays: Dict[str, np.ndarray] = {}
    layer_rows: List[Dict] = []
    total_params = 0
    total_fp32_bytes = 0
    total_q_bits = 0.0
    sq_err_sum = 0.0
    sig_sq_sum = 0.0

    for name, tensor in base_state.items():
        w = tensor.detach().cpu().numpy().astype(np.float32)
        n_elem = w.size
        total_params += n_elem
        total_fp32_bytes += n_elem * 4

        is_norm_or_bias = w.ndim <= 1 or "norm" in name or "bias" in name or "loop_step_emb" in name
        is_embed_or_head = "embed" in name or "lm_head" in name or "cls_head" in name or "sector_head" in name
        is_mlp_expert = "moe.experts" in name or "jepa_predictor" in name or "repa_proj" in name

        if is_norm_or_bias:
            deq = w.astype(np.float16).astype(np.float32)
            packed_arrays[name] = w.astype(np.float16)
            bpw = 16.0
            precision_tag = "FP16"
        elif scheme == "Q4_K_M":
            deq, payload, bpw = quantize_q4_k_m_tensor(w, is_sensitive=is_embed_or_head)
            for pk, pv in payload.items():
                packed_arrays[f"{name}.{pk}"] = pv
            precision_tag = "Q6_K" if is_embed_or_head else "Q4_K_M"
        elif scheme == "FP4_FP8_Mixed":
            if is_mlp_expert:
                deq, payload, bpw = quantize_e2m1_block(w, block_size=32, scale_mode="fp16")
                precision_tag = "FP4_E2M1"
            else:
                deq, payload, bpw = quantize_fp8_e4m3_tensor(w)
                precision_tag = "FP8_E4M3"
            for pk, pv in payload.items():
                packed_arrays[f"{name}.{pk}"] = pv
        elif scheme == "NVFP4":
            if is_embed_or_head:
                deq = w.astype(np.float16).astype(np.float32)
                packed_arrays[name] = w.astype(np.float16)
                bpw = 16.0
                precision_tag = "FP16_BF16_SENSITIVE"
            else:
                deq, payload, bpw = quantize_e2m1_block(w, block_size=16, scale_mode="nvfp4")
                for pk, pv in payload.items():
                    packed_arrays[f"{name}.{pk}"] = pv
                precision_tag = "NVFP4_E2M1_E4M3_B16"
        else:
            deq = w
            packed_arrays[name] = w
            bpw = 32.0
            precision_tag = "FP32"

        err = w - deq
        mse = float(np.mean(err * err))
        sig_p = float(np.mean(w * w)) + 1e-12
        snr_db = 10.0 * math.log10(sig_p / max(1e-12, mse)) if mse > 0 else 99.0
        cos = float(np.dot(w.ravel(), deq.ravel()) / (np.linalg.norm(w) * np.linalg.norm(deq) + 1e-12))

        sq_err_sum += float(np.sum(err * err))
        sig_sq_sum += float(np.sum(w * w))
        total_q_bits += n_elem * bpw
        q_state[name] = torch.from_numpy(deq.astype(np.float32))
        layer_rows.append(
            {
                "checkpoint_format": scheme,
                "layer": name,
                "precision": precision_tag,
                "params": n_elem,
                "bits_per_weight": bpw,
                "rmse": round(math.sqrt(mse), 6),
                "snr_db": round(snr_db, 2),
                "cosine_sim": round(cos, 6),
            }
        )

    global_snr = 10.0 * math.log10((sig_sq_sum + 1e-12) / max(1e-12, sq_err_sum)) if sq_err_sum > 0 else 99.0
    avg_bpw = total_q_bits / max(1, total_params)
    summary = {
        "scheme": scheme,
        "total_params": total_params,
        "fp32_kb": round(total_fp32_bytes / 1024.0, 2),
        "quantized_theoretical_kb": round((total_q_bits / 8.0) / 1024.0, 2),
        "avg_bits_per_param": round(avg_bpw, 3),
        "compression_ratio_vs_fp32": round(32.0 / avg_bpw, 2),
        "global_weight_snr_db": round(global_snr, 2),
        "global_weight_rmse": round(math.sqrt(sq_err_sum / max(1, total_params)), 6),
    }
    return q_state, packed_arrays, layer_rows, summary


def evaluate_all_quantized_checkpoints() -> Dict:
    ckpt = torch.load("hasil/looped_transformer.pt", map_location="cpu", weights_only=True)
    V: List[str] = ckpt["vocab"]
    sectors: List[str] = ckpt["sectors"]
    cfg = ckpt["config"]
    ix = {c: i for i, c in enumerate(V)}
    sec_to_idx = {s: i for i, s in enumerate(sectors)}

    def enc_tensor(texts: List[str], length: int = 64) -> torch.Tensor:
        rows = []
        for t in texts:
            ids = [ix.get(c, 0) for c in t.lower()[:length]]
            rows.append(ids + [0] * (length - len(ids)))
        return torch.tensor(rows, dtype=torch.long)

    with open("data/nusax/valid.csv", encoding="utf-8") as f:
        va = list(csv.DictReader(f))
    with open("data/nusax/test.csv", encoding="utf-8") as f:
        te = list(csv.DictReader(f))
    dom_te = []
    for p in sorted(Path("data/sektor").glob("*.jsonl")):
        rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        dom_te.extend(rows[-12:])  # 96 held-out multi-sector samples
    if Path("data/chatbot_sektoral/chatbot_dialog_sektoral.jsonl").exists():
        for l in Path("data/chatbot_sektoral/chatbot_dialog_sektoral.jsonl").read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                if r["routed_sector"] in sec_to_idx:
                    dom_te.append({"text": r["user_query"], "sektor": r["routed_sector"]})

    X_va_lm = enc_tensor([r["text"] for r in va], 65)
    X_te_sent = enc_tensor([r["text"] for r in te], 64)
    lab_list = ["negative", "neutral", "positive"]
    Y_te_sent = np.array([lab_list.index(r["label"]) for r in te])
    X_sec_te = enc_tensor([r["text"] for r in dom_te], 64)
    Y_sec_te = np.array([sec_to_idx[r["sektor"]] for r in dom_te])

    pairs = [json.loads(l) for l in Path("data/preferensi_dpo_sintetis.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()][:32]
    Xc = enc_tensor([p["chosen"] for p in pairs], 65)
    Xr = enc_tensor([p["rejected"] for p in pairs], 65)

    def _eval_model(m: LoopedTransformerUMKM) -> Dict:
        m.eval()
        with torch.no_grad():
            _, lm_val = m.lm_loss(X_va_lm)
            sent_logits, _, _, _ = m.classify_logits(X_te_sent)
            _, sec_logits, _, _ = m.classify_logits(X_sec_te)
            sent_f1 = f1_score(Y_te_sent, sent_logits.argmax(dim=-1).numpy(), average="macro")
            sec_acc = accuracy_score(Y_sec_te, sec_logits.argmax(dim=-1).numpy())

            def _lp(seq):
                x, y = seq[:, :-1], seq[:, 1:]
                lg = m.lm_head(m.encode_sequence(x, causal=True)["hidden"])
                lp = F.log_softmax(lg, dim=-1).gather(-1, y.unsqueeze(-1)).squeeze(-1)
                msk = (y > 0).float()
                return (lp * msk).sum(dim=1) / msk.sum(dim=1).clamp(min=1.0)

            dpo_gap = float((_lp(Xc) - _lp(Xr)).mean().item())
        return {
            "valid_lm_loss": round(float(lm_val.item()), 4),
            "valid_perplexity": round(math.exp(float(lm_val.item())), 2),
            "sentiment_f1_test": round(float(sent_f1), 4),
            "sector_routing_acc_test": round(float(sec_acc), 4),
            "chosen_minus_rejected_logp": round(dpo_gap, 5),
        }

    Path("hasil/checkpoints").mkdir(parents=True, exist_ok=True)
    base_state = ckpt["state_dict"]
    schemes = ["FP32_Baseline", "Q4_K_M", "FP4_FP8_Mixed", "NVFP4"]
    eval_rows = []
    all_layers = []

    for sc in schemes:
        m_eval = LoopedTransformerUMKM(
            vocab_size=len(V),
            d_model=cfg["d_model"],
            n_heads=cfg["n_heads"],
            d_ff=128,
            num_experts=cfg["num_experts"],
            num_loops=cfg["num_loops"],
            max_len=96,
            num_classes=3,
            num_sectors=len(sectors),
            teacher_dim=64,
        )
        q_state, packed, layers, summary = apply_quantization_scheme(base_state, sc)
        m_eval.load_state_dict(q_state)
        task_m = _eval_model(m_eval)
        if sc != "FP32_Baseline":
            ckpt_file = f"hasil/checkpoints/looped_{sc.lower()}.npz"
            np.savez_compressed(ckpt_file, **packed)
            summary["checkpoint_disk_kb"] = round(Path(ckpt_file).stat().st_size / 1024.0, 2)
        else:
            summary["checkpoint_disk_kb"] = round(Path("hasil/looped_transformer.pt").stat().st_size / 1024.0, 2)
        combined = {**summary, **task_m}
        eval_rows.append(combined)
        all_layers.extend(layers)

    # Retention % vs FP32 baseline
    fp32_row = eval_rows[0]
    for r in eval_rows:
        r["perplexity_delta_vs_fp32"] = round(r["valid_perplexity"] - fp32_row["valid_perplexity"], 3)
        r["sector_acc_retention_pct"] = round(100.0 * r["sector_routing_acc_test"] / max(1e-6, fp32_row["sector_routing_acc_test"]), 2)
        r["sentiment_f1_retention_pct"] = round(100.0 * r["sentiment_f1_test"] / max(1e-6, fp32_row["sentiment_f1_test"]), 2)
        r["hardware_note"] = "Evaluasi emulasi presisi numerik di CPU x86; eksekusi hardware native membutuhkan GPU Tensor Core FP8/FP4 (Hopper/Blackwell) atau runtime llama.cpp Q4_K_M."

    out = {"evaluations": eval_rows, "layer_count_per_scheme": len(base_state), "layers": all_layers}
    Path("hasil/quantized_checkpoints_eval.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    res = evaluate_all_quantized_checkpoints()
    print(json.dumps(res["evaluations"], ensure_ascii=False, indent=2))
