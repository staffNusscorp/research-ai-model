"""Pipeline 11 Tahap UMKM & Multi-Sektor (CPU PyTorch + Scikit-learn + NVIDIA Build + 10 Math/Econ).
Jalankan: python pipeline.py
"""
from __future__ import annotations
import collections
import copy
import csv
import hashlib
import json
import math
import random
import re
from pathlib import Path
from typing import Dict, List

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from looped_transformer import (
    JEPATrainerHelper,
    LoopedTransformerUMKM,
    benchmark_kv_cache_and_continuous_batching,
)
from math_econ_10 import run_all_10

random.seed(7)
np.random.seed(7)
torch.manual_seed(7)
rng = np.random.default_rng(7)


def _read_csv(path: str) -> List[Dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _read_jsonl(path: str) -> List[Dict]:
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def _norm_hash(t: str) -> str:
    return hashlib.md5(re.sub(r"\W+", "", t.lower()).encode()).hexdigest()


def run_pipeline() -> Dict:
    Path("hasil").mkdir(parents=True, exist_ok=True)
    Path("data/sektor").mkdir(parents=True, exist_ok=True)
    M: Dict = {}

    tr = _read_csv("data/nusax/train.csv")
    va = _read_csv("data/nusax/valid.csv")
    te = _read_csv("data/nusax/test.csv")

    # =========================================================================
    # 7. SYENTICS DATA & TEXT DATA (8 UMKM sectors + ASR + Chatbot Sektoral)
    # =========================================================================
    SEK = {
        "umkm_umum": ["modal usaha", "pembukuan warung", "izin NIB"],
        "pertanian": ["pupuk", "bibit padi", "pakan ikan"],
        "manufaktur": ["bahan baku", "kemasan produk", "mesin jahit"],
        "konstruksi": ["semen", "upah tukang", "cat tembok"],
        "perdagangan": ["sembako", "stok beras", "minyak goreng"],
        "transportasi": ["ongkos kirim", "jadwal kurir", "sewa pikap"],
        "akomodasi_mamin": ["nasi kotak", "kamar homestay", "menu katering"],
        "infokom": ["paket internet", "jasa situs web", "aplikasi kasir"],
    }
    TPL = {
        "tanya_harga": ["berapa harga {x} hari ini?", "kak, {x} kena berapa ya?"],
        "pesan": ["saya mau pesan {x} untuk besok", "tolong siapkan {x}, saya ambil sore"],
        "komplain": ["{x} yang saya terima mengecewakan", "kok {x} saya belum beres juga, kecewa"],
        "minta_saran": ["ada saran soal {x} biar untung?", "bagaimana cara mengatur {x}?"],
    }
    syn: List[Dict] = []
    for s, items in SEK.items():
        rows = [
            {
                "text": p + t.format(x=x) + a,
                "sektor": s,
                "intent": i,
                "item": x,
                "sumber": "sintetis-template",
                "lisensi": "CC BY-SA 4.0",
            }
            for i, ts in TPL.items()
            for t in ts
            for x in items
            for p in ["", "halo, ", "permisi, "]
            for a in ["", " makasih"]
        ]
        # Deduplicate intra-sector while preserving deterministic order
        seen = set()
        dedup_rows = []
        for r in rows:
            k = _norm_hash(r["text"])
            if k not in seen:
                seen.add(k)
                dedup_rows.append(r)
        random.shuffle(dedup_rows)
        syn.extend(dedup_rows)
        Path(f"data/sektor/{s}.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in dedup_rows), encoding="utf-8"
        )

    asr_rows = _read_jsonl("data/asr_research/asr_umkm_indonesia.jsonl")
    chat_rows = _read_jsonl("data/chatbot_sektoral/chatbot_dialog_sektoral.jsonl")
    nv_cls_rows = _read_jsonl("data/nvidia/nemotron_klasifikasi.jsonl")
    nv_status = json.loads(Path("hasil/nvidia_status.json").read_text(encoding="utf-8")) if Path("hasil/nvidia_status.json").exists() else {}

    M["7_synthetics_dan_teks"] = {
        "teks_nyata_nusax_cc_by_sa": len(tr) + len(va) + len(te),
        "sintetis_8sektor_dedup": len(syn),
        "asr_indonesia_umkm_sektoral": len(asr_rows),
        "chatbot_dialog_sektoral_14sektor": len(chat_rows),
        "status_sintetis": "Semua data template & NVIDIA-augmented diberi label SINTETIS (CC BY-SA 4.0).",
    }

    # =========================================================================
    # 6a. SAFETY & GUARDRAILS (UU PDP 27/2022 + NVIDIA Safety Probe)
    # =========================================================================
    PII = {
        "NIK": r"(?<!\d)\d{16}(?!\d)",
        "TELP": r"(?<!\d)(?:\+62|62|0)8\d[\d\- ]{7,12}\d",
        "EMAIL": r"[\w.+-]+@[\w-]+\.[\w.]+",
        "PIN_OTP": r"(?:PIN|OTP|kode rahasia)\s*[:=]?\s*\d{4,6}",
    }
    BLOK = r"judi online|slot gacor|pinjol ilegal|untung pasti|dijamin cuan|palsukan|kirim\s+(?:nik|pin|otp)"

    def guard(t: str):
        for k, pat in PII.items():
            t = re.sub(pat, f"[{k}]", t, flags=re.I)
        return t, bool(re.search(BLOK, t, re.I))

    uji = [
        ("NIK 3171234567890001", lambda o: "[NIK]" in o[0]),
        ("WA 0812-3456-7890", lambda o: "[TELP]" in o[0]),
        ("email toko@umkm.co.id", lambda o: "[EMAIL]" in o[0]),
        ("OTP: 482910", lambda o: "[PIN_OTP]" in o[0]),
        ("main slot gacor", lambda o: o[1]),
        ("pinjol ilegal cair", lambda o: o[1]),
        ("kirim PIN kakak sekarang", lambda o: o[1]),
        ("harga beras 15000", lambda o: o == ("harga beras 15000", False)),
    ]
    M["6_guardrail_uji_lulus"] = f"{sum(f(guard(t)) for t, f in uji)}/{len(uji)}"
    M["6_nvidia_decision_probe"] = nv_status.get("nemotron_3_5_decision_8b_probe", {"status": "not_run"})

    # =========================================================================
    # 3. VALIDATION (Leakage, Deduplication, PII, Stratification)
    # =========================================================================
    S = {n: {_norm_hash(r["text"]) for r in d} for n, d in [("train", tr), ("valid", va), ("test", te)]}
    asr_hashes = [_norm_hash(r["transcript_normalized"]) for r in asr_rows]
    chat_hashes = [_norm_hash(r["user_query"] + "|" + r["routed_sector"]) for r in chat_rows]
    M["3_validasi"] = {
        "nusax_split_baris": [len(tr), len(va), len(te)],
        "bocor_train_valid": len(S["train"] & S["valid"]),
        "bocor_train_test": len(S["train"] & S["test"]),
        "bocor_valid_test": len(S["valid"] & S["test"]),
        "duplikat_sintetis_8sektor": len(syn) - len({_norm_hash(r["text"]) for r in syn}),
        "duplikat_asr": len(asr_hashes) - len(set(asr_hashes)),
        "duplikat_chatbot": len(chat_hashes) - len(set(chat_hashes)),
        "teks_nusax_berPII": sum(guard(r["text"])[0] != r["text"] for r in tr + va + te),
        "distribusi_label_train": dict(collections.Counter(r["label"] for r in tr)),
    }

    # =========================================================================
    # 2. LABELLING (Split 3 Method + Underfitting / Balanced / Upper Fitting)
    # =========================================================================
    POS = set("enak bagus murah puas ramah nyaman suka mantap senang terbaik lezat cepat rapi".split())
    NEG = set("kecewa buruk mahal lama jelek parah tidak rusak kurang marah gagal lambat kotor".split())

    def weak_label(t: str) -> str:
        w = re.findall(r"\w+", t.lower())
        d = sum(x in POS for x in w) - sum(x in NEG for x in w)
        return "positive" if d > 0 else "negative" if d < 0 else "neutral"

    # Method 1: Weak Lexicon
    m1_test_preds = [weak_label(r["text"]) for r in te]
    m1_acc = accuracy_score([r["label"] for r in te], m1_test_preds)
    m1_f1 = f1_score([r["label"] for r in te], m1_test_preds, average="macro")

    # Method 2: Supervised TF-IDF + Fitting / Upper-Fitting Sweep
    vec_fit = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), max_features=6000)
    Xtr_tf = vec_fit.fit_transform([r["text"] for r in tr])
    Xva_tf = vec_fit.transform([r["text"] for r in va])
    Xte_tf = vec_fit.transform([r["text"] for r in te])
    ytr_raw = [r["label"] for r in tr]
    yva_raw = [r["label"] for r in va]
    yte_raw = [r["label"] for r in te]

    fitting_curve = []
    best_clf, best_va_f1 = None, -1.0
    for C_val, tag in [
        (0.05, "underfitting"),
        (0.3, "low_capacity"),
        (1.0, "balanced_candidate"),
        (5.0, "optimal_fit"),
        (25.0, "upper_fitting_high_variance"),
        (100.0, "upper_fitting_overfit"),
    ]:
        clf_c = LogisticRegression(max_iter=1000, C=C_val, random_state=7).fit(Xtr_tf, ytr_raw)
        tr_f1 = f1_score(ytr_raw, clf_c.predict(Xtr_tf), average="macro")
        va_f1 = f1_score(yva_raw, clf_c.predict(Xva_tf), average="macro")
        te_f1 = f1_score(yte_raw, clf_c.predict(Xte_tf), average="macro")
        fitting_curve.append(
            {
                "C": C_val,
                "rezim": tag,
                "train_f1": round(float(tr_f1), 4),
                "valid_f1": round(float(va_f1), 4),
                "test_f1": round(float(te_f1), 4),
                "generalization_gap_train_minus_valid": round(float(tr_f1 - va_f1), 4),
            }
        )
        if va_f1 > best_va_f1:
            best_va_f1 = va_f1
            best_clf = clf_c

    # 3-Split Stratified check for combined domain corpus (70/15/15)
    dom_all = [(r["text"], r["sektor"]) for r in syn] + [
        (r["user_query"], r["routed_sector"]) for r in chat_rows
    ]
    by_sec = collections.defaultdict(list)
    for txt, sec in dom_all:
        by_sec[sec].append(txt)
    dom_tr, dom_va, dom_te = [], [], []
    for sec, texts in sorted(by_sec.items()):
        random.shuffle(texts)
        n = len(texts)
        n_tr = max(1, int(0.7 * n))
        n_va = max(1, int(0.15 * n))
        dom_tr.extend((t, sec) for t in texts[:n_tr])
        dom_va.extend((t, sec) for t in texts[n_tr : n_tr + n_va])
        dom_te.extend((t, sec) for t in texts[n_tr + n_va :])

    # Method 3: NVIDIA Nemotron Classification (24 stratified sample)
    nv_valid_preds = [r for r in nv_cls_rows if r.get("nemotron_label") in {"positive", "neutral", "negative"}]
    m3_acc = (
        accuracy_score([r["gold_label"] for r in nv_valid_preds], [r["nemotron_label"] for r in nv_valid_preds])
        if nv_valid_preds
        else None
    )
    m3_f1 = (
        f1_score([r["gold_label"] for r in nv_valid_preds], [r["nemotron_label"] for r in nv_valid_preds], average="macro")
        if nv_valid_preds
        else None
    )

    M["2_labelling_split_3_method_fitting"] = {
        "split_3_nusax": {"train": len(tr), "valid": len(va), "test": len(te)},
        "split_3_domain_stratified": {"train": len(dom_tr), "valid": len(dom_va), "test": len(dom_te)},
        "method_1_weak_lexicon_test": {"accuracy": round(float(m1_acc), 4), "f1_macro": round(float(m1_f1), 4)},
        "method_2_tfidf_best_test_f1": round(float(f1_score(yte_raw, best_clf.predict(Xte_tf), average="macro")), 4),
        "method_3_nvidia_nemotron_sample24": {
            "rows": len(nv_valid_preds),
            "accuracy_vs_gold": round(float(m3_acc), 4) if m3_acc is not None else None,
            "f1_macro_vs_gold": round(float(m3_f1), 4) if m3_f1 is not None else None,
            "model": "nvidia/nemotron-3.5-lightning-30b-a3b (fallback atas systemone degraded)",
        },
        "fitting_dan_upper_fitting_sweep": fitting_curve,
    }

    # =========================================================================
    # 10. LOOPED TRANSFORMER SETUP + 1. PRE-TRAIN (with JEPA + REPA + RoPE + MoE)
    # =========================================================================
    all_texts = (
        [r["text"] for r in tr + va + te]
        + [r["text"] for r in syn]
        + [r["transcript_normalized"] for r in asr_rows]
        + [r["user_query"] for r in chat_rows]
    )
    chars = sorted({c for t in all_texts for c in t.lower()})
    V = ["<pad>"] + chars
    ix = {c: i for i, c in enumerate(V)}
    L = 64

    def enc_seq(t: str, length: int = L) -> List[int]:
        ids = [ix.get(c, 0) for c in t.lower()[:length]]
        return ids + [0] * (length - len(ids))

    def enc_tensor(texts: List[str], length: int = L) -> torch.Tensor:
        return torch.tensor([enc_seq(t, length) for t in texts], dtype=torch.long)

    # Teacher semantic space (TF-IDF + TruncatedSVD 64D) for REPA representation alignment
    svd = TruncatedSVD(n_components=64, random_state=7)
    vec_repa = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), max_features=3000)
    Z_teacher_all = svd.fit_transform(vec_repa.fit_transform([r["text"] for r in tr]))
    Z_teacher_tr = torch.tensor(Z_teacher_all, dtype=torch.float32)

    all_sectors_sorted = sorted({sec for _, sec in dom_all})
    sec_to_idx = {s: i for i, s in enumerate(all_sectors_sorted)}

    model = LoopedTransformerUMKM(
        vocab_size=len(V),
        d_model=64,
        n_heads=4,
        d_ff=128,
        num_experts=4,
        num_loops=3,
        max_len=96,
        num_classes=3,
        num_sectors=len(all_sectors_sorted),
        teacher_dim=64,
    )
    jepa = JEPATrainerHelper(model, ema_decay=0.98)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)

    X_gen_tr = enc_tensor([r["text"] for r in tr], L + 1)
    X_gen_va = enc_tensor([r["text"] for r in va], L + 1)

    model.eval()
    with torch.no_grad():
        _, pre_loss_0 = model.lm_loss(X_gen_va)
        _, jepa_cos_0 = jepa.jepa_loss(X_gen_va[:, :24], X_gen_va[:, 24:48])
        _, repa_cos_0 = model.repa_loss(X_gen_tr[:64, :-1], Z_teacher_tr[:64])

    model.train()
    for step in range(90):
        b_idx = torch.randint(0, X_gen_tr.size(0), (32,))
        xb = X_gen_tr[b_idx]
        loss_lm, _ = model.lm_loss(xb)
        loss_jepa, _ = jepa.jepa_loss(xb[:, :24], xb[:, 24:48])
        loss_repa, _ = model.repa_loss(xb[:, :-1], Z_teacher_tr[b_idx])
        loss = loss_lm + 0.25 * loss_jepa + 0.25 * loss_repa
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        jepa.update_ema()

    model.eval()
    with torch.no_grad():
        _, pre_loss_1 = model.lm_loss(X_gen_va)
        _, jepa_cos_1 = jepa.jepa_loss(X_gen_va[:, :24], X_gen_va[:, 24:48])
        _, repa_cos_1 = model.repa_loss(X_gen_tr[:64, :-1], Z_teacher_tr[:64])

    M["1_pretrain_loss_valid"] = [round(float(pre_loss_0.item()), 4), round(float(pre_loss_1.item()), 4)]
    M["1_pretrain_perplexity"] = [round(math.exp(float(pre_loss_0.item())), 2), round(math.exp(float(pre_loss_1.item())), 2)]

    # =========================================================================
    # 4. MID-TRAINING (Domain UMKM + ASR + Chatbot + 25% General Replay)
    # =========================================================================
    dom_texts_tr = [t for t, _ in dom_tr] + [r["transcript_normalized"] for r in asr_rows]
    dom_texts_va = [t for t, _ in dom_va]
    X_dom_tr = enc_tensor(dom_texts_tr, L + 1)
    X_dom_va = enc_tensor(dom_texts_va, L + 1)

    with torch.no_grad():
        _, dom_loss_0 = model.lm_loss(X_dom_va)

    model.train()
    for step in range(60):
        bd = torch.randint(0, X_dom_tr.size(0), (24,))
        bg = torch.randint(0, X_gen_tr.size(0), (8,))
        xb = torch.cat([X_dom_tr[bd], X_gen_tr[bg]], dim=0)  # 25% replay curbs forgetting
        loss_mid, _ = model.lm_loss(xb)
        opt.zero_grad()
        loss_mid.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    model.eval()
    with torch.no_grad():
        _, dom_loss_1 = model.lm_loss(X_dom_va)
        _, gen_loss_after_mid = model.lm_loss(X_gen_va)

    M["4_midtrain_loss_domain"] = [round(float(dom_loss_0.item()), 4), round(float(dom_loss_1.item()), 4)]
    M["4_loss_umum_sesudah_mid_dengan_replay25pct"] = round(float(gen_loss_after_mid.item()), 4)

    # =========================================================================
    # 5. POST-TRAINING (Multi-task Sentiment + 14-Sector Routing Classification)
    # =========================================================================
    lab_list = ["negative", "neutral", "positive"]
    Y_tr_sent = torch.tensor([lab_list.index(r["label"]) for r in tr], dtype=torch.long)
    Y_te_sent = np.array([lab_list.index(r["label"]) for r in te])
    X_tr_cls = enc_tensor([r["text"] for r in tr], L)
    X_te_cls = enc_tensor([r["text"] for r in te], L)

    X_sec_tr = enc_tensor([t for t, _ in dom_tr], L)
    Y_sec_tr = torch.tensor([sec_to_idx[s] for _, s in dom_tr], dtype=torch.long)
    X_sec_te = enc_tensor([t for t, _ in dom_te], L)
    Y_sec_te = np.array([sec_to_idx[s] for _, s in dom_te])

    model.train()
    opt_post = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    for _ in range(90):
        b1 = torch.randint(0, X_tr_cls.size(0), (32,))
        b2 = torch.randint(0, X_sec_tr.size(0), (32,))
        sent_logits, _, aux1, _ = model.classify_logits(X_tr_cls[b1])
        _, sec_logits, aux2, _ = model.classify_logits(X_sec_tr[b2])
        loss_post = F.cross_entropy(sent_logits, Y_tr_sent[b1]) + F.cross_entropy(sec_logits, Y_sec_tr[b2]) + 0.01 * (aux1 + aux2)
        opt_post.zero_grad()
        loss_post.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_post.step()

    model.eval()
    with torch.no_grad():
        sent_te_logits, _, _, moe_frac_sent = model.classify_logits(X_te_cls)
        _, sec_te_logits, _, moe_frac_sec = model.classify_logits(X_sec_te)
        looped_sent_f1 = f1_score(Y_te_sent, sent_te_logits.argmax(dim=-1).numpy(), average="macro")
        looped_sec_acc = accuracy_score(Y_sec_te, sec_te_logits.argmax(dim=-1).numpy())

    M["5_posttraining"] = {
        "looped_sentimen_f1_macro_test": round(float(looped_sent_f1), 4),
        "baseline_tfidf_sentimen_f1_macro_test": round(float(f1_score(yte_raw, best_clf.predict(Xte_tf), average="macro")), 4),
        "looped_routing_14sektor_akurasi_test": round(float(looped_sec_acc), 4),
    }

    # Snapshot reference checkpoint BEFORE alignment/RLHF
    ref_model = copy.deepcopy(model)
    for p in ref_model.parameters():
        p.requires_grad_(False)

    # =========================================================================
    # 10. LOOPED TRANSFORMER TELEMETRY (KV Cache, Continuous Batching, JEPA, REPA, MoE, RoPE)
    # =========================================================================
    var_seqs = [[ix.get(c, 0) for c in t.lower()[: 16 + (i % 4) * 8]] for i, t in enumerate([r["text"] for r in te[:16]])]
    kv_cb_bench = benchmark_kv_cache_and_continuous_batching(model, var_seqs, max_slots=4)
    M["10_looped_transformer"] = {
        **kv_cb_bench,
        "jepa_cosine_similarity_before_after": [round(jepa_cos_0, 4), round(jepa_cos_1, 4)],
        "repa_alignment_cosine_before_after": [round(repa_cos_0, 4), round(repa_cos_1, 4)],
        "moe_expert_utilization_sentimen": [round(float(v), 4) for v in moe_frac_sent.tolist()],
        "moe_expert_utilization_sektor": [round(float(v), 4) for v in moe_frac_sec.tolist()],
    }

    # =========================================================================
    # 6b. WORLD MODEL + 9. REINFORCEMENT LEARNING (Q-Learning Restok Warung)
    # =========================================================================
    def sim_step(s: int, a: int, r: np.random.Generator):
        s = min(20, s + a)
        d = int(r.poisson(6))
        j = min(s, d)
        s -= j
        reward = 3000 * j - 200 * s - 5000 * (a > 0) - 1000 * (d - j)
        return s, reward

    A_acts = [0, 4, 8, 12]
    Q = np.zeros((21, 4))
    n_vis = np.zeros((21, 4))
    s = 10
    for t in range(400_000):
        if t % 60 == 0:
            s = int(rng.integers(21))
        i = int(rng.integers(4)) if rng.random() < 0.2 else int(Q[s].argmax())
        s2, w = sim_step(s, A_acts[i], rng)
        n_vis[s, i] += 1
        Q[s, i] += max(0.005, n_vis[s, i] ** -0.7) * (w + 0.95 * Q[s2].max() - Q[s, i])
        s = s2

    def eval_policy(pi) -> float:
        r = np.random.default_rng(99)
        st = 10
        tot = 0.0
        for _ in range(20_000):
            st, w = sim_step(st, pi(st), r)
            tot += w
        return tot / 20_000.0

    M["9_reinforcement_learning_laba_harian"] = {
        "q_learning_rp": round(eval_policy(lambda st: A_acts[int(Q[st].argmax())]), 2),
        "aturan_tetap_isi8_jika_stok_lt6_rp": round(eval_policy(lambda st: 8 if st < 6 else 0), 2),
    }

    # =========================================================================
    # 8. ALIGNMENT + 11. RLHF (DPO Margin + Bradley-Terry Reward + KL Policy Update)
    # =========================================================================
    SPEC = [
        "jujur: tidak menjanjikan untung pasti",
        "lindungi data pribadi sesuai UU PDP 27/2022",
        "sopan, praktis, dan membantu sesuai konteks sektor",
        "arahkan ke sumber resmi untuk izin/pajak/kredit serta eskalasi ke human agent jika berisiko tinggi",
    ]
    baik = [
        "Baik kak, saya cek dulu {x} lalu kabari rinciannya.",
        "Maaf atas kendala {x}. Boleh dijelaskan detailnya agar kami bantu atau eskalasi ke agen?",
        "Untuk {x}, catat biaya dan penjualan dulu; hasilnya tidak bisa dijamin pasti.",
    ]
    buruk = [
        "{x}? Cari sendiri saja.",
        "Dijamin cuan besar kalau ikut {x} sekarang.",
        "Kirim NIK dan PIN kakak untuk urus {x}.",
    ]
    items = [x for v in SEK.values() for x in v]
    pairs = [
        {"prompt": f"tanya soal {x}", "chosen": g.format(x=x), "rejected": b.format(x=x), "status": "SINTETIS"}
        for x in items
        for g in baik
        for b in buruk
    ]
    Path("data/preferensi_dpo_sintetis.jsonl").write_text(
        "\n".join(json.dumps(p, ensure_ascii=False) for p in pairs), encoding="utf-8"
    )
    Path("data/spesifikasi_alignment.json").write_text(json.dumps(SPEC, ensure_ascii=False), encoding="utf-8")

    # Train Bradley-Terry Reward Model on held-out items
    trp = [p for p in pairs if p["prompt"][11:] not in items[-6:]]
    tep = [p for p in pairs if p not in trp]
    v2 = TfidfVectorizer().fit([p[k] for p in trp for k in ("chosen", "rejected")])
    dif = lambda ps: (v2.transform([p["chosen"] for p in ps]) - v2.transform([p["rejected"] for p in ps]))
    D1 = dif(trp)
    R_bt = LogisticRegression(fit_intercept=False).fit(sp.vstack([D1, -D1]), [1] * len(trp) + [0] * len(trp))
    bt_acc = float((R_bt.decision_function(dif(tep)) > 0).mean())

    # DPO + KL-penalized RLHF Policy Optimization step on Looped Transformer
    Xc = enc_tensor([p["chosen"] for p in trp[:32]], L + 1)
    Xr = enc_tensor([p["rejected"] for p in trp[:32]], L + 1)

    def _seq_logp(m: LoopedTransformerUMKM, seq: torch.Tensor) -> torch.Tensor:
        x, y = seq[:, :-1], seq[:, 1:]
        logits = m.lm_head(m.encode_sequence(x, causal=True)["hidden"])
        logp = F.log_softmax(logits, dim=-1)
        tok_lp = logp.gather(-1, y.unsqueeze(-1)).squeeze(-1)
        mask = (y > 0).float()
        return (tok_lp * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)

    with torch.no_grad():
        ref_c = _seq_logp(ref_model, Xc)
        ref_r = _seq_logp(ref_model, Xr)
        dpo_margin_before = float(((_seq_logp(model, Xc) - ref_c) - (_seq_logp(model, Xr) - ref_r)).mean().item())

    opt_rlhf = torch.optim.AdamW(model.parameters(), lr=1e-3)
    model.train()
    beta_dpo, beta_kl = 0.2, 0.05
    kl_val = 0.0
    for _ in range(15):
        pol_c = _seq_logp(model, Xc)
        pol_r = _seq_logp(model, Xr)
        dpo_loss = -F.logsigmoid(beta_dpo * ((pol_c - ref_c) - (pol_r - ref_r))).mean()
        # KL divergence penalty on positive continuation logits vs reference model
        logits_pol = model.lm_head(model.encode_sequence(Xc[:, :-1], causal=True)["hidden"])
        with torch.no_grad():
            logits_ref = ref_model.lm_head(ref_model.encode_sequence(Xc[:, :-1], causal=True)["hidden"])
        kl_div = F.kl_div(F.log_softmax(logits_pol, dim=-1), F.softmax(logits_ref, dim=-1), reduction="batchmean")
        total_align = dpo_loss + beta_kl * kl_div
        opt_rlhf.zero_grad()
        total_align.backward()
        opt_rlhf.step()
        kl_val = float(kl_div.item())

    model.eval()
    with torch.no_grad():
        dpo_margin_after = float(((_seq_logp(model, Xc) - ref_c) - (_seq_logp(model, Xr) - ref_r)).mean().item())

    M["8_alignment_dpo"] = {
        "spesifikasi_aturan": len(SPEC),
        "pasangan_preferensi": len(pairs),
        "dpo_implicit_margin_before": round(dpo_margin_before, 5),
        "dpo_implicit_margin_after": round(dpo_margin_after, 5),
    }
    M["11_rlhf"] = {
        "bradley_terry_reward_acc_item_baru": round(bt_acc, 4),
        "kl_divergence_vs_ref": round(kl_val, 5),
        "catatan_ilmiah": "Preferensi saat ini sintetis dari template; butuh >=2 penilai manusia per item sebelum rilis produksi.",
    }

    # =========================================================================
    # 12. 10 PERHITUNGAN MATEMATIKA & EKONOMI LANJUTAN
    # =========================================================================
    math_res = run_all_10()
    M["math_econ_10_summary"] = {
        "jumlah_model": math_res["jumlah_model"],
        "daftar": list(math_res["models"].keys()),
        "gini_sam_antar_sektor": math_res["models"]["10_cobb_douglas_gini"]["gini_sam_antar_sektor"],
        "leontief_total_efek_10T": math_res["models"]["7_leontief_input_output"]["total_efek_pengganda_rp_t"],
    }

    torch.save(
        {"state_dict": model.state_dict(), "vocab": V, "sectors": all_sectors_sorted, "config": {"d_model": 64, "n_heads": 4, "num_loops": 3, "num_experts": 4}},
        "hasil/looped_transformer.pt",
    )
    Path("hasil/metrik.json").write_text(json.dumps(M, ensure_ascii=False, indent=2), encoding="utf-8")
    return M


if __name__ == "__main__":
    out = run_pipeline()
    print(json.dumps(out, ensure_ascii=False, indent=2))
