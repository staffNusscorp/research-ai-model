"""End-to-End CPU Full Fine-Tuning for Speech-to-Text (Whisper-tiny, 37.18M params) on NON-Atika88 Corpora.

Training & Evaluation Sources (100% NON-Atika88):
- OpenSLR 41 Javanese (CC BY-SA 4.0) -> audio_wav_qc/06_human_openslr41_javanese_ccbysa/
- INDspeech02 TELDIALOG (CC BY-NC-SA 4.0, local) -> internal_audio_nc/indspeech02_teldialog/
- ASR-SIndoDuSC (MagicData local) -> internal_audio_nc/asr_sindodusc/
- ASR-IndoCSC (MagicData local) -> internal_audio_nc/asr_indocsc/
- Google FLEURS id_id (CC BY 4.0) -> audio_wav_qc/02_human_fleurs_id/

Measures real Before vs After Cross-Entropy Loss, Perplexity, WER, and CER per corpus,
respecting strict license boundaries (only CC BY / CC BY-SA sample texts published publicly).
"""
from __future__ import annotations
import hashlib
import json
import math
import os
import random
import re
import sys
import time
import types
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

if "numba" not in sys.modules:
    nb = types.ModuleType("numba")
    nb.jit = lambda *a, **k: (lambda fn: fn)
    sys.modules["numba"] = nb

import whisper


SEED = 42


def norm_asr_text(text: str) -> str:
    s = text.lower().strip()
    s = re.sub(r"\b([a-z0-9]+)_(?:letter|nou|prep|conj|adv|pron|adj|verb|num)\b", r"\1", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def levenshtein_ops(ref_tokens: List[str], hyp_tokens: List[str]) -> Tuple[int, int]:
    """Return (edit_distance, ref_len)."""
    n, m = len(ref_tokens), len(hyp_tokens)
    if n == 0:
        return m, 1
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            cur = dp[j]
            cost = 0 if ref_tokens[i - 1] == hyp_tokens[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[m], n


def compute_wer_cer(ref: str, hyp: str) -> Tuple[float, float]:
    r_n = norm_asr_text(ref)
    h_n = norm_asr_text(hyp)
    rw, hw = r_n.split(), h_n.split()
    wd, wn = levenshtein_ops(rw, hw)
    cd, cn = levenshtein_ops(list(r_n.replace(" ", "")), list(h_n.replace(" ", "")))
    return wd / max(1, wn), cd / max(1, cn)


def load_non_atika88_records() -> List[Dict]:
    records: List[Dict] = []

    # 1. OpenSLR 41 Javanese (CC BY-SA 4.0)
    slr_idx = Path("data/asr_research/openslr41_javanese_full_index.jsonl")
    slr_dir = Path("audio_wav_qc/06_human_openslr41_javanese_ccbysa")
    if slr_idx.exists() and slr_dir.exists():
        meta = {}
        for ln in slr_idx.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                meta[r["id"]] = r
        wavs = sorted(slr_dir.glob("*.wav"))
        for i, wf in enumerate(wavs):
            m = meta.get(wf.stem)
            if not m:
                continue
            sp = "train" if i < int(len(wavs) * 0.65) else ("valid" if i < int(len(wavs) * 0.82) else "test")
            records.append({
                "id": f"slr41_{wf.stem}",
                "text": m["text"],
                "language": "jw",
                "whisper_lang": "jw",
                "audio_filepath": str(wf).replace("\\", "/"),
                "split": sp,
                "dataset_origin": "OpenSLR_41_Javanese",
                "public_text_allowed": True,
            })

    # 2. FLEURS id_id (CC BY 4.0) from canonical manifest (skip Atika88!)
    um = Path("data/asr_research/audio_unified_manifest.jsonl")
    if um.exists():
        for ln in um.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("dataset_origin") == "google/fleurs_id_id" and Path(r["audio_filepath"]).exists():
                records.append({
                    "id": r["id"],
                    "text": r["text"],
                    "language": "id",
                    "whisper_lang": "id",
                    "audio_filepath": r["audio_filepath"],
                    "split": r.get("split", "train"),
                    "dataset_origin": "FLEURS_id_id",
                    "public_text_allowed": True,
                })

    # 3. Local-only NC / MagicData corpora (NEVER exported with raw text publicly)
    local_manifests = [
        ("internal_audio_nc/indspeech02_teldialog/indspeech02_teldialog_manifest.jsonl", "INDspeech02_TELDIALOG_SVCSR"),
        ("internal_audio_nc/asr_sindodusc/asr_sindodusc_manifest.jsonl", "ASR_SIndoDuSC"),
        ("internal_audio_nc/asr_indocsc/asr_indocsc_manifest.jsonl", "ASR_IndoCSC"),
    ]
    for mp, origin_tag in local_manifests:
        p = Path(mp)
        if not p.exists():
            continue
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if not Path(r["audio_filepath"]).exists():
                continue
            if not norm_asr_text(r["text"]):
                continue
            records.append({
                "id": r["id"],
                "text": r["text"],
                "language": "id",
                "whisper_lang": "id",
                "audio_filepath": r["audio_filepath"],
                "split": r.get("split", "train"),
                "dataset_origin": origin_tag,
                "public_text_allowed": False,
            })

    return records


def build_balanced_splits(records: List[Dict], train_cap_per_src: int = 12, valid_cap_per_src: int = 4, test_cap_per_src: int = 5) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """Create balanced stratified splits across all available non-Atika88 corpora."""
    rng = random.Random(SEED)
    by_src: Dict[str, List[Dict]] = {}
    for r in records:
        by_src.setdefault(r["dataset_origin"], []).append(r)

    train_set, valid_set, test_set = [], [], []
    for src, rows in sorted(by_src.items()):
        rng.shuffle(rows)
        n = len(rows)
        n_test = min(test_cap_per_src, max(2, n // 5))
        n_valid = min(valid_cap_per_src, max(1, (n - n_test) // 5))
        n_train = min(train_cap_per_src, max(1, n - n_test - n_valid))
        test_set.extend(rows[:n_test])
        valid_set.extend(rows[n_test:n_test + n_valid])
        train_set.extend(rows[n_test + n_valid:n_test + n_valid + n_train])
    return train_set, valid_set, test_set


def load_mel(wav_path: str) -> torch.Tensor:
    y, sr = sf.read(wav_path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    audio = whisper.pad_or_trim(y.astype(np.float32))
    return whisper.log_mel_spectrogram(audio)


def encode_sample(r: Dict, tok_id, tok_jw) -> Tuple[torch.Tensor, List[int]]:
    mel = load_mel(r["audio_filepath"])
    tok = tok_jw if r["whisper_lang"] == "jw" else tok_id
    clean = norm_asr_text(r["text"])
    seq = list(tok.sot_sequence_including_notimestamps) + tok.encode(" " + clean) + [tok.eot]
    return mel, seq


def collate_batch(items: List[Tuple[torch.Tensor, List[int]]]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mels = torch.stack([it[0] for it in items], dim=0)
    max_len = max(len(it[1]) for it in items)
    bsz = len(items)
    dec_in = torch.full((bsz, max_len - 1), 50257, dtype=torch.long)
    targets = torch.full((bsz, max_len - 1), -100, dtype=torch.long)
    for i, (_, seq) in enumerate(items):
        inp = seq[:-1]
        tgt = seq[1:]
        dec_in[i, :len(inp)] = torch.tensor(inp, dtype=torch.long)
        t_ten = torch.tensor(tgt, dtype=torch.long)
        # Mask out the 3 prefix control tokens (<|lang|>, <|transcribe|>, <|notimestamps|>)
        t_ten[:3] = -100
        targets[i, :len(tgt)] = t_ten
    return mels, dec_in, targets


@torch.no_grad()
def evaluate_loss(model, cached_items: List[Tuple[torch.Tensor, List[int]]], batch_size: int = 4) -> Tuple[float, float]:
    model.eval()
    tot_loss = 0.0
    tot_tok = 0
    for i in range(0, len(cached_items), batch_size):
        chunk = cached_items[i:i + batch_size]
        mels, dec_in, targets = collate_batch(chunk)
        logits = model(mels, dec_in)
        mask = targets != -100
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100, reduction="sum")
        tot_loss += float(loss.item())
        tot_tok += int(mask.sum().item())
    mean_loss = tot_loss / max(1, tot_tok)
    return mean_loss, math.exp(min(20.0, mean_loss))


@torch.no_grad()
def evaluate_decode(model, test_rows: List[Dict]) -> Tuple[Dict, List[Dict]]:
    model.eval()
    per_row = []
    by_src: Dict[str, List[Tuple[float, float]]] = {}
    for r in test_rows:
        y, _ = sf.read(r["audio_filepath"], dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        res = model.transcribe(
            y.astype(np.float32),
            language=r["whisper_lang"],
            task="transcribe",
            fp16=False,
            without_timestamps=True,
            temperature=0.0,
        )
        hyp = (res.get("text") or "").strip()
        wer, cer = compute_wer_cer(r["text"], hyp)
        by_src.setdefault(r["dataset_origin"], []).append((wer, cer))
        per_row.append({
            "id": r["id"],
            "dataset_origin": r["dataset_origin"],
            "whisper_lang": r["whisper_lang"],
            "public_text_allowed": r["public_text_allowed"],
            "ref": r["text"],
            "hyp": hyp,
            "wer": round(wer, 4),
            "cer": round(cer, 4),
        })

    summary = {
        "overall_mean_wer": round(float(np.mean([p["wer"] for p in per_row])), 4),
        "overall_mean_cer": round(float(np.mean([p["cer"] for p in per_row])), 4),
        "by_source": {
            s: {
                "clips": len(vals),
                "mean_wer": round(float(np.mean([v[0] for v in vals])), 4),
                "mean_cer": round(float(np.mean([v[1] for v in vals])), 4),
            }
            for s, vals in sorted(by_src.items())
        },
    }
    return summary, per_row


def main():
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)

    records = load_non_atika88_records()
    train_rows, valid_rows, test_rows = build_balanced_splits(records, train_cap_per_src=11, valid_cap_per_src=4, test_cap_per_src=5)
    print(f"Loaded non-Atika88 records={len(records)} -> train={len(train_rows)}, valid={len(valid_rows)}, test={len(test_rows)}", flush=True)

    tok_id = whisper.tokenizer.get_tokenizer(True, language="id", task="transcribe")
    tok_jw = whisper.tokenizer.get_tokenizer(True, language="jw", task="transcribe")
    train_cached = [encode_sample(r, tok_id, tok_jw) for r in train_rows]
    valid_cached = [encode_sample(r, tok_id, tok_jw) for r in valid_rows]

    model = whisper.load_model("scratch/whisper_tiny_azure.pt", device="cpu")
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Snapshot initial weights norm for delta audit
    init_enc_vec = torch.cat([p.detach().flatten()[:2000] for p in model.encoder.parameters()]).clone()
    init_dec_vec = torch.cat([p.detach().flatten()[:2000] for p in model.decoder.parameters()]).clone()

    # Baseline (Before Full Fine-Tuning)
    t_b0 = time.perf_counter()
    valid_loss_before, valid_ppl_before = evaluate_loss(model, valid_cached, batch_size=4)
    before_summary, before_rows = evaluate_decode(model, test_rows)
    print(f"[BEFORE FT] valid_loss={valid_loss_before:.4f}, ppl={valid_ppl_before:.2f}, WER={before_summary['overall_mean_wer']}, CER={before_summary['overall_mean_cer']} ({time.perf_counter()-t_b0:.1f}s)", flush=True)

    # Full End-to-End Fine-Tuning across ALL 37.18M parameters (differential LR for stability)
    epochs = 2
    batch_size = 4
    optimizer = torch.optim.AdamW(
        [
            {"params": list(model.encoder.parameters()), "lr": 8e-6},
            {"params": list(model.decoder.parameters()), "lr": 2.5e-5},
        ],
        weight_decay=0.01,
    )
    steps_per_epoch = math.ceil(len(train_cached) / batch_size)
    total_steps = epochs * steps_per_epoch
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, total_steps), eta_min=1e-6)

    epoch_logs = []
    t_train_start = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        order = list(range(len(train_cached)))
        random.shuffle(order)
        ep_loss_sum = 0.0
        ep_tok_cnt = 0
        t_ep = time.perf_counter()
        for step_idx in range(0, len(order), batch_size):
            batch_ids = order[step_idx:step_idx + batch_size]
            mels, dec_in, targets = collate_batch([train_cached[i] for i in batch_ids])
            optimizer.zero_grad()
            logits = model(mels, dec_in)
            mask = targets != -100
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100, reduction="mean")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            ep_loss_sum += float(loss.item()) * int(mask.sum().item())
            ep_tok_cnt += int(mask.sum().item())

        tr_loss = ep_loss_sum / max(1, ep_tok_cnt)
        va_loss, va_ppl = evaluate_loss(model, valid_cached, batch_size=4)
        ep_dur = time.perf_counter() - t_ep
        epoch_logs.append({
            "epoch": ep,
            "train_ce_loss": round(tr_loss, 4),
            "valid_ce_loss": round(va_loss, 4),
            "valid_perplexity": round(va_ppl, 2),
            "epoch_time_sec": round(ep_dur, 2),
        })
        print(f"  Epoch {ep}/{epochs}: train_loss={tr_loss:.4f}, valid_loss={va_loss:.4f}, ppl={va_ppl:.2f} ({ep_dur:.1f}s)", flush=True)

    total_train_sec = time.perf_counter() - t_train_start

    # Save heavy full-finetuned checkpoint locally (gitignored)
    heavy_dir = Path("hasil/checkpoints_heavy")
    heavy_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = heavy_dir / "whisper_tiny_id_jv_fullft.pt"
    torch.save(model.state_dict(), ckpt_path)

    # Parameter update proof (L2 delta > 0 across encoder & decoder)
    fin_enc_vec = torch.cat([p.detach().flatten()[:2000] for p in model.encoder.parameters()])
    fin_dec_vec = torch.cat([p.detach().flatten()[:2000] for p in model.decoder.parameters()])
    enc_delta_l2 = float(torch.norm(fin_enc_vec - init_enc_vec).item())
    dec_delta_l2 = float(torch.norm(fin_dec_vec - init_dec_vec).item())

    # After Full Fine-Tuning Evaluation
    after_summary, after_rows = evaluate_decode(model, test_rows)
    print(f"[AFTER FT] valid_loss={epoch_logs[-1]['valid_ce_loss']}, ppl={epoch_logs[-1]['valid_perplexity']}, WER={after_summary['overall_mean_wer']}, CER={after_summary['overall_mean_cer']}", flush=True)

    # Pair predictions; partition strictly by public_text_allowed
    paired_all = []
    public_samples = []
    for b, a in zip(before_rows, after_rows):
        rec = {
            "id": b["id"],
            "dataset_origin": b["dataset_origin"],
            "whisper_lang": b["whisper_lang"],
            "baseline_wer": b["wer"],
            "finetuned_wer": a["wer"],
            "baseline_cer": b["cer"],
            "finetuned_cer": a["cer"],
            "reference": b["ref"],
            "baseline_pred": b["hyp"],
            "finetuned_pred": a["hyp"],
        }
        paired_all.append(rec)
        if b["public_text_allowed"]:
            public_samples.append(rec)

    # Save private full predictions locally under internal_audio_nc/
    Path("internal_audio_nc").mkdir(parents=True, exist_ok=True)
    Path("internal_audio_nc/whisper_nc_eval_details.json").write_text(
        json.dumps({"total_test_clips": len(paired_all), "predictions": paired_all}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Save public license-safe evaluation metrics & CC-BY/CC-BY-SA samples
    out_summary = {
        "model": "openai-whisper-tiny (full end-to-end fine-tuning CPU)",
        "total_params": total_params,
        "trainable_params": trainable_params,
        "non_atika88_guaranteed": True,
        "dataset_splits": {"train": len(train_rows), "valid": len(valid_rows), "test": len(test_rows)},
        "before_finetuning": {
            "valid_ce_loss": round(valid_loss_before, 4),
            "valid_perplexity": round(valid_ppl_before, 2),
            **before_summary,
        },
        "after_finetuning": {
            "valid_ce_loss": epoch_logs[-1]["valid_ce_loss"],
            "valid_perplexity": epoch_logs[-1]["valid_perplexity"],
            **after_summary,
        },
        "delta": {
            "valid_ce_loss_reduction": round(valid_loss_before - epoch_logs[-1]["valid_ce_loss"], 4),
            "wer_reduction": round(before_summary["overall_mean_wer"] - after_summary["overall_mean_wer"], 4),
            "cer_reduction": round(before_summary["overall_mean_cer"] - after_summary["overall_mean_cer"], 4),
            "encoder_sample_delta_l2": round(enc_delta_l2, 6),
            "decoder_sample_delta_l2": round(dec_delta_l2, 6),
        },
        "epoch_logs": epoch_logs,
        "total_train_time_sec": round(total_train_sec, 2),
        "checkpoint_local_only_path": str(ckpt_path).replace("\\", "/"),
        "checkpoint_fp32_mb": round(ckpt_path.stat().st_size / (1024 * 1024), 2),
        "estimated_q4km_mb": round((total_params * 5.272 / 8.0) / (1024 * 1024), 2),
        "estimated_nvfp4_mb": round((total_params * 5.498 / 8.0) / (1024 * 1024), 2),
        "public_ccby_samples": public_samples[:12],
    }
    Path("hasil").mkdir(parents=True, exist_ok=True)
    Path("hasil/whisper_finetune_eval.json").write_text(json.dumps(out_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    Path("data/asr_research").mkdir(parents=True, exist_ok=True)
    Path("data/asr_research/whisper_sample_predictions.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in public_samples), encoding="utf-8"
    )
    print("WHISPER_FULL_FT_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
