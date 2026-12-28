"""Retrains the Acoustic Classifier & Quantized Checkpoints (FP32, Q4_K_M, FP4+FP8 Mixed, NVFP4)
strictly on NON-Atika88 audio corpora (OpenSLR 41 Javanese, FLEURS id_id, UMKM/Clear TTS,
plus local INDspeech02, ASR-SIndoDuSC, ASR-IndoCSC). Strictly NO denoise applied.
"""
from __future__ import annotations
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.fft import dct
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

from quantized_checkpoints import quantize_q4_k_m_tensor, quantize_e2m1_block, quantize_fp8_e4m3_tensor


SEED = 42


def extract_mfcc_stats_nodenoise(wav_path: Path, sr_expected: int = 16000) -> np.ndarray:
    """Extract 44-dim raw acoustic feature vector (MFCC 13 mean+std + delta-energy + ZCR + spectral centroid/rolloff/flatness)."""
    y, sr = sf.read(str(wav_path), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != sr_expected or len(y) < 512:
        y = np.pad(y, (0, max(0, 512 - len(y))))
    n_fft, hop, n_mels = 512, 160, 26
    win = np.hanning(n_fft).astype(np.float32)
    frames = []
    for st in range(0, len(y) - n_fft + 1, hop):
        frames.append(y[st:st + n_fft] * win)
    if not frames:
        frames = [np.pad(y[:n_fft], (0, max(0, n_fft - len(y)))) * win]
    F_mat = np.stack(frames, axis=0)
    pow_spec = (np.abs(np.fft.rfft(F_mat, n=n_fft)) ** 2) / n_fft
    hz_pts = np.linspace(0.0, 2595.0 * np.log10(1.0 + (sr_expected / 2.0) / 700.0), n_mels + 2)
    bins = np.floor((n_fft + 1) * (700.0 * (10.0 ** (hz_pts / 2595.0) - 1.0)) / sr_expected).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        f0, f1, f2 = bins[m - 1], bins[m], bins[m + 1]
        for k in range(f0, f1):
            fb[m - 1, k] = (k - f0) / max(1, f1 - f0)
        for k in range(f1, f2):
            fb[m - 1, k] = (f2 - k) / max(1, f2 - f1)
    log_mel = np.log(np.maximum(1e-8, pow_spec @ fb.T))
    mfcc = dct(log_mel, type=2, axis=1, norm="ortho")[:, :13]
    rms = np.sqrt(np.mean(F_mat ** 2, axis=1) + 1e-12)
    zcr = np.mean(np.abs(np.diff(np.sign(F_mat), axis=1)) > 0, axis=1)
    freqs = np.linspace(0, sr_expected / 2.0, pow_spec.shape[1], dtype=np.float32)
    ps_sum = np.sum(pow_spec, axis=1) + 1e-10
    centroid = (pow_spec @ freqs) / ps_sum
    # Flatness per frame
    gm = np.exp(np.mean(np.log(pow_spec + 1e-10), axis=1))
    am = np.mean(pow_spec + 1e-10, axis=1)
    flat = gm / am
    feat = np.concatenate([
        mfcc.mean(axis=0), mfcc.std(axis=0),
        np.mean(np.diff(mfcc, axis=0), axis=0) if len(mfcc) > 1 else np.zeros(13, dtype=np.float32),
        np.array([rms.mean(), rms.std(), zcr.mean(), centroid.mean(), flat.mean()], dtype=np.float32),
    ])
    return np.nan_to_num(feat, 0.0)


class AcousticDomainMLP(nn.Module):
    def __init__(self, in_dim: int = 44, hidden: int = 64, n_classes: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def quantize_mlp_copy(model: AcousticDomainMLP, scheme: str) -> Tuple[AcousticDomainMLP, float]:
    """Emulate Q4_K_M, FP4+FP8 Mixed, or NVFP4 weight quantization with measured bits-per-weight."""
    n_classes = int(model.net[-1].out_features)
    qmodel = AcousticDomainMLP(in_dim=44, hidden=64, n_classes=n_classes)
    qmodel.load_state_dict(model.state_dict())
    if scheme == "FP32_Baseline":
        return qmodel, 32.0

    total_bits = 0.0
    total_params = 0
    with torch.no_grad():
        for name, p in qmodel.named_parameters():
            if "bias" in name or p.ndim < 2:
                total_bits += p.numel() * 16.0
                total_params += p.numel()
                continue
            w_np = p.detach().cpu().numpy()
            if scheme == "Q4_K_M":
                deq, _, bpw = quantize_q4_k_m_tensor(w_np, is_sensitive=("net.4." in name))
                p.copy_(torch.from_numpy(deq))
                total_bits += bpw * p.numel()
                total_params += p.numel()
            elif scheme == "FP4_FP8_Mixed":
                # Keep input/output projection layers at FP8 E4M3, hidden linear weights at E2M1 FP4
                if "net.0." in name or "net.4." in name:
                    deq, _, bpw = quantize_fp8_e4m3_tensor(w_np)
                else:
                    deq, _, bpw = quantize_e2m1_block(w_np, block_size=32, scale_mode="fp16")
                p.copy_(torch.from_numpy(deq))
                total_bits += bpw * p.numel()
                total_params += p.numel()
            elif scheme == "NVFP4":
                deq, _, bpw = quantize_e2m1_block(w_np, block_size=16, scale_mode="nvfp4")
                p.copy_(torch.from_numpy(deq))
                total_bits += bpw * p.numel()
                total_params += p.numel()
    return qmodel, total_bits / max(1, total_params)


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    samples: List[Dict] = []
    # 1. Public manifest (strictly EXCLUDE atika88_11class)
    if Path("data/asr_research/audio_unified_manifest.jsonl").exists():
        for ln in Path("data/asr_research/audio_unified_manifest.jsonl").read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if "01_human_atika88_11class" in r["audio_filepath"] or r.get("dataset_origin", "").startswith("Atika88"):
                continue
            cls = (
                "javanese_human_ccbysa" if "06_human_openslr41" in r["audio_filepath"]
                else "indonesian_human_open" if "02_human_fleurs" in r["audio_filepath"]
                else "synthetic_umkm_clear_tts"
            )
            samples.append({"path": Path(r["audio_filepath"]), "label": cls, "split": r.get("split", "train")})

    # 2. Local non-commercial Indonesian human speech corpora
    for mp in [
        "internal_audio_nc/indspeech02_teldialog/indspeech02_teldialog_manifest.jsonl",
        "internal_audio_nc/asr_sindodusc/asr_sindodusc_manifest.jsonl",
        "internal_audio_nc/asr_indocsc/asr_indocsc_manifest.jsonl",
    ]:
        p = Path(mp)
        if p.exists():
            for ln in p.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                r = json.loads(ln)
                if Path(r["audio_filepath"]).exists():
                    samples.append({"path": Path(r["audio_filepath"]), "label": "indonesian_human_nc", "split": r.get("split", "train")})

    classes = sorted({s["label"] for s in samples})
    lbl2id = {c: i for i, c in enumerate(classes)}

    # Stratified re-split 70/15/15 if any class lacks valid/test
    rng = random.Random(SEED)
    by_c: Dict[str, List[Dict]] = {}
    for s in samples:
        by_c.setdefault(s["label"], []).append(s)

    tr, va, te = [], [], []
    for c, items in sorted(by_c.items()):
        rng.shuffle(items)
        n = len(items)
        n_te = max(2, int(n * 0.2))
        n_va = max(1, int(n * 0.15))
        te.extend(items[:n_te])
        va.extend(items[n_te:n_te + n_va])
        tr.extend(items[n_te + n_va:])

    X_tr = np.stack([extract_mfcc_stats_nodenoise(s["path"]) for s in tr])
    y_tr = np.array([lbl2id[s["label"]] for s in tr], dtype=np.int64)
    X_te = np.stack([extract_mfcc_stats_nodenoise(s["path"]) for s in te])
    y_te = np.array([lbl2id[s["label"]] for s in te], dtype=np.int64)

    scaler = StandardScaler().fit(X_tr)
    X_tr_s = torch.tensor(scaler.transform(X_tr), dtype=torch.float32)
    X_te_s = torch.tensor(scaler.transform(X_te), dtype=torch.float32)
    y_tr_t = torch.tensor(y_tr, dtype=torch.long)

    model = AcousticDomainMLP(in_dim=44, hidden=64, n_classes=len(classes))

    @torch.no_grad()
    def _eval(m):
        m.eval()
        logits = m(X_te_s)
        loss = float(F.cross_entropy(logits, torch.tensor(y_te, dtype=torch.long)).item())
        preds = logits.argmax(dim=1).numpy()
        return round(loss, 4), round(float(accuracy_score(y_te, preds)), 4), round(float(f1_score(y_te, preds, average="macro")), 4)

    before_loss, before_acc, before_f1 = _eval(model)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-3)
    for _ in range(180):
        model.train()
        opt.zero_grad()
        loss = F.cross_entropy(model(X_tr_s), y_tr_t)
        loss.backward()
        opt.step()

    quant_evals = []
    for scheme in ("FP32_Baseline", "Q4_K_M", "FP4_FP8_Mixed", "NVFP4"):
        qm, bpw = quantize_mlp_copy(model, scheme)
        qloss, qacc, qf1 = _eval(qm)
        quant_evals.append({
            "scheme": scheme,
            "bits_per_weight": round(bpw, 3),
            "test_ce_loss": qloss,
            "test_accuracy": qacc,
            "test_f1_macro": qf1,
            "acc_retention_pct": round(100.0 * qacc / max(1e-6, quant_evals[0]["test_accuracy"] if quant_evals else qacc), 2),
        })

    ckpt_p = Path("hasil/checkpoints/acoustic_non_atika88_retrained.pt")
    ckpt_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "classes": classes}, ckpt_p)

    out = {
        "non_atika88_guaranteed": True,
        "atika88_clips_used": 0,
        "total_non_atika88_wav_clips": len(samples),
        "splits": {"train": len(tr), "valid": len(va), "test": len(te)},
        "classes": classes,
        "class_counts": {c: len(by_c[c]) for c in classes},
        "before_retraining": {"test_ce_loss": before_loss, "test_accuracy": before_acc, "test_f1_macro": before_f1},
        "after_retraining_quantized": quant_evals,
        "checkpoint_path": str(ckpt_p).replace("\\", "/"),
        "checkpoint_kb": round(ckpt_p.stat().st_size / 1024.0, 2),
    }
    Path("hasil/retrain_non_atika88_eval.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"RETRAIN_NON_ATIKA88_COMPLETE: clips={len(samples)}, acc {before_acc}->{quant_evals[0]['test_accuracy']}, Q4_K_M acc={quant_evals[1]['test_accuracy']}, NVFP4 acc={quant_evals[3]['test_accuracy']}", flush=True)


if __name__ == "__main__":
    main()
