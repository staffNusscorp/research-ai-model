"""NTP vs MTP Experimental Suite on LoopedTransformerUMKM:
- Next-Token Prediction (NTP): causal autoregressive objective for Human Agent & Chatbot Classification (14 sectors + escalation).
- Multi-Token Prediction (MTP, K=4 future horizons): auxiliary multi-horizon heads for 8-sector UMKM + CSV/XLSX/WAV manifest understanding.
Compares Baseline (NTP only) vs Proposed (NTP + MTP K=4) across identical seed/splits.
"""
from __future__ import annotations
import csv
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score

from looped_transformer import LoopedTransformerUMKM


class DualNTPMTPModel(nn.Module):
    """Wraps LoopedTransformerUMKM with K-horizon Multi-Token Prediction (MTP) auxiliary heads."""

    def __init__(self, base: LoopedTransformerUMKM, horizon_k: int = 4):
        super().__init__()
        self.base = base
        self.horizon_k = horizon_k
        d = base.d_model
        # K auxiliary future token projection heads (head 0 shares base.lm_head for k=1)
        self.mtp_heads = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, base.vocab_size, bias=False))
                for _ in range(horizon_k - 1)
            ]
        )

    def ntp_loss(self, seq: torch.Tensor) -> torch.Tensor:
        x, y = seq[:, :-1], seq[:, 1:]
        out = self.base.encode_sequence(x, causal=True)
        logits = self.base.lm_head(out["hidden"])
        return F.cross_entropy(logits.reshape(-1, self.base.vocab_size), y.reshape(-1), ignore_index=0)

    def mtp_loss(self, seq: torch.Tensor) -> Dict[str, object]:
        # seq shape: (B, L+K) so horizons 1..K align cleanly at each t
        x = seq[:, :-self.horizon_k]
        out = self.base.encode_sequence(x, causal=True)
        h = out["hidden"]
        t_len = x.size(1)

        losses = []
        # k = 1 uses primary NTP head
        y1 = seq[:, 1 : 1 + t_len]
        l1 = F.cross_entropy(self.base.lm_head(h).reshape(-1, self.base.vocab_size), y1.reshape(-1), ignore_index=0)
        losses.append(l1)

        weights = [1.0] + [0.35 / k for k in range(2, self.horizon_k + 1)]
        for k_idx, head in enumerate(self.mtp_heads, start=2):
            yk = seq[:, k_idx : k_idx + t_len]
            lk = F.cross_entropy(head(h).reshape(-1, self.base.vocab_size), yk.reshape(-1), ignore_index=0)
            losses.append(lk)

        total = sum(w * l for w, l in zip(weights, losses)) + 0.01 * out["moe_aux_loss"]
        return {
            "total": total,
            "per_horizon": [round(float(l.item()), 4) for l in losses],
            "weights": [round(w, 4) for w in weights],
        }


def run_ntp_vs_mtp_experiments() -> Dict:
    random.seed(7)
    np.random.seed(7)
    torch.manual_seed(7)

    # Load domain & chatbot corpora
    chat_rows = [json.loads(l) for l in Path("data/chatbot_sektoral/chatbot_dialog_sektoral.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    sektor8_rows = []
    for p in sorted(Path("data/sektor").glob("*.jsonl")):
        sektor8_rows.extend(json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip())
    asr_rows = [json.loads(l) for l in Path("data/asr_research/asr_umkm_indonesia.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    # Build character vocabulary
    all_texts = (
        [r["user_query"] + " | " + r["assistant_response"] for r in chat_rows]
        + [r["text"] for r in sektor8_rows]
        + [r["transcript_normalized"] + " | " + r["tips_umkm_dan_sektoral"] for r in asr_rows]
    )
    V = ["<pad>"] + sorted({c for t in all_texts for c in t.lower()})
    ix = {c: i for i, c in enumerate(V)}
    L, K = 96, 4

    def enc(texts: List[str], length: int) -> torch.Tensor:
        rows = []
        for t in texts:
            ids = [ix.get(c, 0) for c in t.lower()[:length]]
            rows.append(ids + [0] * (length - len(ids)))
        return torch.tensor(rows, dtype=torch.long)

    # Split 8-sector + ASR + chatbot datasets cleanly (70/15/15)
    dom_pairs = [(r["text"], r["sektor"]) for r in sektor8_rows] + [
        (r["transcript_normalized"], r["sektor"]) for r in asr_rows if r.get("skala_usaha") == "umkm"
    ]
    random.shuffle(dom_pairs)
    n_d = len(dom_pairs)
    d_tr, d_va, d_te = dom_pairs[: int(0.7 * n_d)], dom_pairs[int(0.7 * n_d) : int(0.85 * n_d)], dom_pairs[int(0.85 * n_d) :]

    # Chatbot 14-sector + human escalation dataset (include full context hints + ASR 14-sector rows in stratified split)
    chat_pairs_all = [
        (f"{r['user_query']} [{r['context_window_hint']}]", r["routed_sector"]) for r in chat_rows
    ] + [
        (r["transcript_normalized"], r["sektor"]) for r in asr_rows
    ]
    sec14 = sorted({s for _, s in chat_pairs_all})
    sec14_map = {s: i for i, s in enumerate(sec14)}
    chat_tr, chat_te = [], []
    for s in sec14:
        sub = [p for p in chat_pairs_all if p[1] == s]
        chat_tr.extend(sub[:-1] if len(sub) > 1 else sub)
        chat_te.append(sub[-1])

    sec8 = sorted({s for _, s in dom_pairs})
    sec8_map = {s: i for i, s in enumerate(sec8)}

    X_lm_tr = enc([t for t, _ in d_tr] + [t for t, _ in chat_tr], L + K)
    X_lm_va = enc([t for t, _ in d_va], L + K)
    X_8_tr = enc([t for t, _ in d_tr], L)
    Y_8_tr = torch.tensor([sec8_map[s] for _, s in d_tr], dtype=torch.long)
    X_8_te = enc([t for t, _ in d_te], L)
    Y_8_te = np.array([sec8_map[s] for _, s in d_te])

    X_c_tr = enc([t for t, _ in chat_tr], L)
    Y_c_tr = torch.tensor([sec14_map[s] for _, s in chat_tr], dtype=torch.long)
    X_c_te = enc([t for t, _ in chat_te], L)
    Y_c_te = np.array([sec14_map[s] for _, s in chat_te])

    def _train_eval(use_mtp: bool) -> Dict:
        torch.manual_seed(7)
        base = LoopedTransformerUMKM(
            vocab_size=len(V), d_model=64, n_heads=4, d_ff=128,
            num_experts=4, num_loops=3, max_len=128, num_classes=len(sec8), num_sectors=len(sec14), teacher_dim=64
        )
        wrapper = DualNTPMTPModel(base, horizon_k=K)
        opt = torch.optim.AdamW(wrapper.parameters(), lr=3e-3, weight_decay=1e-2)

        t0 = time.perf_counter()
        wrapper.train()
        last_horizons = []
        for _ in range(70):
            bi = torch.randint(0, X_lm_tr.size(0), (24,))
            b8 = torch.randint(0, X_8_tr.size(0), (24,))
            bc = torch.randint(0, X_c_tr.size(0), (len(chat_tr),))
            if use_mtp:
                m_out = wrapper.mtp_loss(X_lm_tr[bi])
                loss_lm = m_out["total"]
                last_horizons = m_out["per_horizon"]
            else:
                loss_lm = wrapper.ntp_loss(X_lm_tr[bi])
            cls8, _, aux1, _ = base.classify_logits(X_8_tr[b8])
            _, sec14_lg, aux2, _ = base.classify_logits(X_c_tr[bc])
            loss = loss_lm + 0.8 * F.cross_entropy(cls8, Y_8_tr[b8]) + 0.8 * F.cross_entropy(sec14_lg, Y_c_tr[bc]) + 0.01 * (aux1 + aux2)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(wrapper.parameters(), 1.0)
            opt.step()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        wrapper.eval()
        with torch.no_grad():
            va_ntp = float(wrapper.ntp_loss(X_lm_va[:, : L + 1]).item())
            m_va = wrapper.mtp_loss(X_lm_va)
            p8, _, _, _ = base.classify_logits(X_8_te)
            _, p14, _, _ = base.classify_logits(X_c_te)
            acc8 = accuracy_score(Y_8_te, p8.argmax(dim=-1).numpy())
            f1_8 = f1_score(Y_8_te, p8.argmax(dim=-1).numpy(), average="macro")
            acc14 = accuracy_score(Y_c_te, p14.argmax(dim=-1).numpy())
            f1_14 = f1_score(Y_c_te, p14.argmax(dim=-1).numpy(), average="macro")

        return {
            "mode": f"NTP+MTP_K{K}" if use_mtp else "NTP_Only_Baseline",
            "train_time_ms": round(elapsed_ms, 1),
            "ms_per_step": round(elapsed_ms / 70.0, 2),
            "valid_ntp_loss": round(va_ntp, 4),
            "valid_perplexity": round(math.exp(va_ntp), 2),
            "valid_mtp_per_horizon_losses": m_va["per_horizon"] if use_mtp else [round(va_ntp, 4)],
            "umkm_8sektor_test_acc": round(float(acc8), 4),
            "umkm_8sektor_test_f1": round(float(f1_8), 4),
            "chatbot_14sektor_test_acc": round(float(acc14), 4),
            "chatbot_14sektor_test_f1": round(float(f1_14), 4),
            "train_final_horizon_losses": last_horizons,
        }

    res_ntp = _train_eval(use_mtp=False)
    res_mtp = _train_eval(use_mtp=True)
    report = {
        "experiment": "Experimental Comparison: Next-Token Prediction (NTP) vs Multi-Token Prediction (MTP K=4)",
        "dataset_sizes": {"domain_train": len(d_tr), "domain_valid": len(d_va), "domain_test": len(d_te), "chatbot_train": len(chat_tr), "chatbot_test": len(chat_te)},
        "ntp_baseline": res_ntp,
        "mtp_proposed": res_mtp,
        "scientific_interpretation": (
            "NTP memfokuskan kapasitas pada prediksi token kausal langkah-tunggal untuk klasifikasi & respons human agent chatbot; "
            "MTP (K=4) melatih head bantu multi-horizon secara paralel untuk memperkaya representasi struktural 8-sektor & manifest, "
            "dengan overhead komputasi terukur per langkah dan berbeda dari speculative decoding (yang hanya mempercepat inferensi via draft-verify)."
        ),
    }
    Path("hasil/ntp_mtp_experiments.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run_ntp_vs_mtp_experiments(), ensure_ascii=False, indent=2))
