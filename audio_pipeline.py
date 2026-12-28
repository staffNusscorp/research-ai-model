"""Open-Licensed Indonesian Audio Curation, Feature Extraction (NO Denoise),
faster-whisper CPU ASR Evaluation, & Multimodal Audio Classifier Training.

Sources (All Open-Licensed / Synthetic):
1. Atika88/Indonesian-ASR-11-Class-Dataset (CC BY 4.0) - human clips across 11 sentence classes
2. google/fleurs id_id (CC BY 4.0) - human Indonesian read speech
3. edge-tts Indonesian neural voices (SINTETIS, CC BY-SA 4.0) - 8 UMKM sectors
Strictly NO denoise applied (denoise_applied = False). All WAVs saved as 16 kHz, 16-bit mono PCM.
"""
from __future__ import annotations
import asyncio
import collections
import io
import json
import math
import re
import subprocess
import tarfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

import sys
import types
if "numba" not in sys.modules:
    # whisper.timing decorates unused DTW helpers with @numba.jit; numba mismatches NumPy 2.5
    _nb = types.ModuleType("numba")
    _nb.jit = lambda *a, **k: (lambda f: f)
    sys.modules["numba"] = _nb

import edge_tts
import numpy as np
import pandas as pd
import requests
import soundfile as sf
import torch
import whisper
from scipy.fft import dct
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

from quantized_checkpoints import quantize_q4_k_m_tensor, quantize_e2m1_block, quantize_fp8_e4m3_tensor


WAV_ROOT = Path("data/asr_audio_wav")
HF_BASE = "https://huggingface.co/datasets"


def _to_wav_16k_mono_nodenoise(src_bytes: bytes, dst_wav: Path, ext_hint: str = ".wav") -> None:
    """Converts audio bytes to 16kHz 16-bit mono PCM WAV without any denoise/filtering."""
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp_in = dst_wav.with_suffix(f".tmp{ext_hint}")
    tmp_in.write_bytes(src_bytes)
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp_in), "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(dst_wav)],
            check=True,
        )
    finally:
        if tmp_in.exists():
            tmp_in.unlink()


def _levenshtein(a: List[str], b: List[str]) -> int:
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev = dp[0]
        dp[0] = i
        for j, cb in enumerate(b, 1):
            cur = dp[j]
            dp[j] = prev if ca == cb else 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return dp[-1]


def _norm_words(t: str) -> List[str]:
    return re.findall(r"\w+", t.lower())


def _wer_cer(ref: str, hyp: str) -> Tuple[float, float]:
    rw, hw = _norm_words(ref), _norm_words(hyp)
    rc, hc = list(" ".join(rw)), list(" ".join(hw))
    wer = _levenshtein(rw, hw) / max(1, len(rw))
    cer = _levenshtein(rc, hc) / max(1, len(rc))
    return round(wer, 4), round(cer, 4)


def _fetch_bytes_cached(url: str, cache_path: Path, min_bytes: int = 500) -> bytes:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists() and cache_path.stat().st_size >= min_bytes:
        return cache_path.read_bytes()
    for attempt in range(4):
        try:
            r = requests.get(url, timeout=45)
            r.raise_for_status()
            if len(r.content) >= min_bytes:
                cache_path.write_bytes(r.content)
                return r.content
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"Empty download from {url}")


def curate_atika88_human(clips_per_class: int = 2) -> List[Dict]:
    """Streams the first 2 human non-synthetic WAV clips encountered per class (all 11 classes)."""
    out_dir = WAV_ROOT / "atika88_11class"
    out_dir.mkdir(parents=True, exist_ok=True)
    dfs = []
    for sp in ("train", "val", "test"):
        u = f"{HF_BASE}/Atika88/Indonesian-ASR-11-Class-Dataset/resolve/main/viewer/metadata/{sp}.parquet"
        raw_pq = _fetch_bytes_cached(u, Path(f"scratch/cache_atika88_{sp}.parquet"), min_bytes=50000)
        dfs.append(pd.read_parquet(io.BytesIO(raw_pq)))
    df = pd.concat(dfs, ignore_index=True)
    human_df = df[(df["speaker_type"] == "human") & (df["is_synthetic"] == False)]
    by_path = {row["audio_path"]: row for _, row in human_df.iterrows()}
    categories = sorted(human_df["category"].unique())
    records: List[Dict] = []

    for cat in categories:
        existing_cat = sorted(out_dir.glob(f"atika88_{cat.lower()}_*.wav"))
        if len(existing_cat) >= clips_per_class:
            for dst in existing_cat[:clips_per_class]:
                # Match back by stem or fall back to first human rows
                matched = [r for _, r in human_df[human_df["category"] == cat].iterrows() if f"atika88_{cat.lower()}_{r['speaker_id']}_{Path(r['audio_path']).stem}" == dst.stem]
                if matched:
                    records.append(_make_atika_rec(matched[0], dst))
            continue

        tar_url = f"{HF_BASE}/Atika88/Indonesian-ASR-11-Class-Dataset/resolve/main/data/audio_shards/by_category/{cat}.tar"
        collected = 0
        with requests.get(tar_url, stream=True, timeout=60) as rs:
            rs.raise_for_status()
            tf = tarfile.open(fileobj=rs.raw, mode="r|")
            for member in tf:
                if not member.isfile():
                    continue
                row = by_path.get(member.name)
                if row is None:
                    continue
                dst = out_dir / f"atika88_{cat.lower()}_{row['speaker_id']}_{Path(member.name).stem}.wav"
                raw_bytes = tf.extractfile(member).read()
                _to_wav_16k_mono_nodenoise(raw_bytes, dst, ".wav")
                records.append(_make_atika_rec(row, dst))
                collected += 1
                if collected >= clips_per_class:
                    break
        print(f"      Atika88 {cat}: {collected} clips", flush=True)
    return records


def _make_atika_rec(row, dst: Path) -> Dict:
    return {
        "id": dst.stem,
        "sumber_dataset": "Atika88/Indonesian-ASR-11-Class-Dataset",
        "lisensi": "CC BY 4.0",
        "domain_asal": "atika88_11class",
        "kelas_kalimat": str(row["category"]),
        "sektor": "umkm_umum",
        "speaker_id": str(row["speaker_id"]),
        "speaker_type": "human",
        "gender": str(row["speaker_gender"]),
        "status_sintetis": "MANUSIA_ASLI",
        "denoise_applied": False,
        "transcript_ref": str(row["transcript"]),
        "wav_path": str(dst).replace("\\", "/"),
    }


def curate_fleurs_human(target_count: int = 12) -> List[Dict]:
    """Streams real Indonesian human speech clips from google/fleurs id_id dev split."""
    out_dir = WAV_ROOT / "fleurs_id_human"
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(out_dir.glob("*.wav"))
    tsv_bytes = _fetch_bytes_cached(
        f"{HF_BASE}/google/fleurs/resolve/main/data/id_id/dev.tsv",
        Path("scratch/cache_fleurs_dev.tsv"),
        min_bytes=10000,
    )
    tsv_text = tsv_bytes.decode("utf-8")
    by_fname: Dict[str, Dict] = {}
    for line in tsv_text.splitlines():
        parts = line.split("\t")
        if len(parts) >= 7:
            by_fname[parts[1]] = {
                "speaker_id": parts[0],
                "transcript_raw": parts[2],
                "transcript_norm": parts[3],
                "gender": parts[6],
            }

    records: List[Dict] = []
    if len(existing) >= target_count:
        for dst in existing[:target_count]:
            orig_fname = dst.stem.replace("fleurs_", "") + ".wav"
            info = by_fname.get(orig_fname, {"speaker_id": "unknown", "transcript_raw": "", "gender": "UNKNOWN"})
            records.append(_make_fleurs_rec(orig_fname, info, dst))
        return records

    tar_url = f"{HF_BASE}/google/fleurs/resolve/main/data/id_id/audio/dev.tar.gz"
    records.clear()
    with requests.get(tar_url, stream=True, timeout=60) as rs:
        rs.raise_for_status()
        tf = tarfile.open(fileobj=rs.raw, mode="r|gz")
        for member in tf:
            if not member.isfile():
                continue
            fname = Path(member.name).name
            info = by_fname.get(fname)
            if not info:
                continue
            dst = out_dir / f"fleurs_{fname}"
            if not dst.exists() or dst.stat().st_size < 1000:
                raw_bytes = tf.extractfile(member).read()
                _to_wav_16k_mono_nodenoise(raw_bytes, dst, ".wav")
            records.append(_make_fleurs_rec(fname, info, dst))
            if len(records) >= target_count:
                break
    return records


def _make_fleurs_rec(fname: str, info: Dict, dst: Path) -> Dict:
    return {
        "id": dst.stem,
        "sumber_dataset": "google/fleurs (id_id)",
        "lisensi": "CC BY 4.0",
        "domain_asal": "fleurs_id_human",
        "kelas_kalimat": "ReadSpeech",
        "sektor": "umkm_umum",
        "speaker_id": f"fleurs_{info['speaker_id']}",
        "speaker_type": "human",
        "gender": info["gender"],
        "status_sintetis": "MANUSIA_ASLI",
        "denoise_applied": False,
        "transcript_ref": info["transcript_raw"],
        "wav_path": str(dst).replace("\\", "/"),
    }


async def _synth_edge_tts_clip(text: str, voice: str, out_mp3: Path) -> str:
    clean_text = text.strip()
    if not clean_text.endswith((".", "?", "!")):
        clean_text += "."
    alt_voice = "id-ID-GadisNeural" if voice == "id-ID-ArdiNeural" else "id-ID-ArdiNeural"
    candidates = [
        (voice, clean_text),
        (voice, "Permisi, " + clean_text),
        (alt_voice, clean_text),
        (alt_voice, "Pertanyaan UMKM: " + clean_text),
    ]
    last_err = None
    for v_try, t_try in candidates:
        try:
            comm = edge_tts.Communicate(t_try, v_try)
            await comm.save(str(out_mp3))
            if out_mp3.exists() and out_mp3.stat().st_size > 500:
                return v_try
        except Exception as exc:
            last_err = exc
            await asyncio.sleep(1.0)
    raise RuntimeError(f"edge-tts failed for {clean_text}: {last_err}")


def curate_umkm_edge_tts() -> List[Dict]:
    """Generates synthetic Indonesian UMKM audio WAV clips (8 sectors, NO denoise)."""
    out_dir = WAV_ROOT / "umkm_sintetis"
    out_dir.mkdir(parents=True, exist_ok=True)
    for tmp in out_dir.glob("*.tmp.mp3"):
        tmp.unlink()
    asr_path = Path("data/asr_research/asr_umkm_indonesia.jsonl")
    asr_rows = [json.loads(l) for l in asr_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    umkm_rows = [r for r in asr_rows if r.get("skala_usaha") == "umkm"][:16]

    used_voices: Dict[str, str] = {}

    async def _gen_all():
        for idx, row in enumerate(umkm_rows):
            voice = "id-ID-GadisNeural" if idx % 2 == 0 else "id-ID-ArdiNeural"
            dst = out_dir / f"{row['id']}.wav"
            if not dst.exists() or dst.stat().st_size < 1000:
                tmp_mp3 = out_dir / f"{row['id']}.tmp.mp3"
                v_used = await _synth_edge_tts_clip(row["transcript_normalized"], voice, tmp_mp3)
                used_voices[row["id"]] = v_used
                _to_wav_16k_mono_nodenoise(tmp_mp3.read_bytes(), dst, ".mp3")
                if tmp_mp3.exists():
                    tmp_mp3.unlink()
                await asyncio.sleep(0.4)
            else:
                used_voices[row["id"]] = voice

    asyncio.run(_gen_all())
    records: List[Dict] = []
    for idx, row in enumerate(umkm_rows):
        voice = used_voices.get(row["id"], "id-ID-GadisNeural" if idx % 2 == 0 else "id-ID-ArdiNeural")
        gender = "Female" if "Gadis" in voice else "Male"
        dst = out_dir / f"{row['id']}.wav"
        records.append(
            {
                "id": row["id"],
                "sumber_dataset": f"edge-tts ({voice})",
                "lisensi": "CC BY-SA 4.0",
                "domain_asal": "umkm_sintetis",
                "kelas_kalimat": "UMKM_Dialog",
                "sektor": row["sektor"],
                "speaker_id": voice,
                "speaker_type": "synthetic_tts",
                "gender": gender,
                "status_sintetis": "SINTETIS",
                "denoise_applied": False,
                "transcript_ref": row["transcript_normalized"],
                "wav_path": str(dst).replace("\\", "/"),
            }
        )
    return records


def _mel_filterbank(sr: int, n_fft: int, n_mels: int = 26) -> np.ndarray:
    fmax = sr / 2.0
    mel_min, mel_max = 0.0, 2595.0 * math.log10(1.0 + fmax / 700.0)
    mels = np.linspace(mel_min, mel_max, n_mels + 2)
    hz = 700.0 * (10.0 ** (mels / 2595.0) - 1.0)
    bins = np.floor((n_fft + 1) * hz / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        for k in range(left, center):
            if center > left:
                fb[m - 1, k] = (k - left) / (center - left)
        for k in range(center, right):
            if right > center:
                fb[m - 1, k] = (right - k) / (right - center)
    return fb


def extract_acoustic_features(rec: Dict) -> Tuple[Dict, np.ndarray]:
    """Extracts raw waveform & MFCC acoustic features without denoise (pure NumPy/SciPy)."""
    y, sr = sf.read(rec["wav_path"], dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    dur = len(y) / sr
    rms = float(np.sqrt(np.mean(y * y) + 1e-12))
    rms_dbfs = round(20.0 * math.log10(max(1e-8, rms)), 2)
    zcr = float(np.mean(np.abs(np.diff(np.signbit(y).astype(np.int8)))))

    n_fft, hop = 512, 256
    win = np.hanning(n_fft).astype(np.float32)
    n_frames = max(1, 1 + max(0, len(y) - n_fft) // hop)
    padded = np.pad(y, (0, max(n_fft, n_frames * hop + n_fft) - len(y)))
    frames = np.lib.stride_tricks.sliding_window_view(padded, n_fft)[::hop][:n_frames]
    mag = np.abs(np.fft.rfft(frames * win, axis=1))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    cent = float(np.mean((mag @ freqs) / (np.sum(mag, axis=1) + 1e-9)))

    fb = _mel_filterbank(sr, n_fft, n_mels=26)
    power = (mag ** 2) / n_fft
    log_mel = np.log(np.maximum(1e-10, power @ fb.T))
    mfcc = dct(log_mel, type=2, axis=1, norm="ortho")[:, :13]
    mfcc_mean = np.mean(mfcc, axis=0)
    mfcc_std = np.std(mfcc, axis=0)
    feat_vec = np.concatenate([[dur, rms, zcr, cent / 1000.0], mfcc_mean, mfcc_std]).astype(np.float32)

    enriched = {
        **rec,
        "sample_rate_hz": int(sr),
        "channels": 1,
        "duration_sec": round(dur, 3),
        "rms_dbfs": rms_dbfs,
        "zcr_mean": round(zcr, 5),
        "spectral_centroid_hz": round(cent, 2),
        "mfcc_1_mean": round(float(mfcc_mean[0]), 3),
        "mfcc_2_mean": round(float(mfcc_mean[1]), 3),
        "mfcc_3_mean": round(float(mfcc_mean[2]), 3),
    }
    return enriched, feat_vec


def run_audio_asr_and_classification() -> Dict:
    WAV_ROOT.mkdir(parents=True, exist_ok=True)
    print("1/5 Curating Atika88 human clips (11 classes, NO denoise)...", flush=True)
    a_recs = curate_atika88_human(clips_per_class=2)
    print(f"    -> {len(a_recs)} Atika88 WAVs ready.", flush=True)
    print("2/5 Curating Google FLEURS id_id human clips (NO denoise)...", flush=True)
    f_recs = curate_fleurs_human(target_count=12)
    print(f"    -> {len(f_recs)} FLEURS WAVs ready.", flush=True)
    print("3/5 Generating edge-tts UMKM sectoral clips (NO denoise, SINTETIS)...", flush=True)
    u_recs = curate_umkm_edge_tts()
    print(f"    -> {len(u_recs)} UMKM TTS WAVs ready.", flush=True)
    all_raw = a_recs + f_recs + u_recs

    print("4/5 Extracting acoustic features (RMS, ZCR, Spectral Centroid, MFCC)...", flush=True)
    enriched_rows: List[Dict] = []
    X_acoust_list: List[np.ndarray] = []
    for rec in all_raw:
        enr, fvec = extract_acoustic_features(rec)
        enriched_rows.append(enr)
        X_acoust_list.append(fvec)

    # Evaluate faster-whisper tiny on a balanced 18-clip subset (6 Atika88 + 6 FLEURS + 6 UMKM)
    eval_subset_idx = []
    counts_src = collections.Counter()
    for i, r in enumerate(enriched_rows):
        if counts_src[r["domain_asal"]] < 6:
            eval_subset_idx.append(i)
            counts_src[r["domain_asal"]] += 1

    print("5/5 Loading openai-whisper tiny (local Azure checkpoint CPU) for ASR WER/CER evaluation...", flush=True)
    wm = whisper.load_model("scratch/whisper_tiny_azure.pt", device="cpu")
    wer_list, cer_list = [], []
    wer_by_src = collections.defaultdict(list)
    for idx in range(len(enriched_rows)):
        enriched_rows[idx]["whisper_hyp"] = ""
        enriched_rows[idx]["whisper_wer"] = None
        enriched_rows[idx]["whisper_cer"] = None
        enriched_rows[idx]["nvidia_omni_hyp"] = ""
        enriched_rows[idx]["nvidia_omni_wer"] = None

    for idx in eval_subset_idx:
        r = enriched_rows[idx]
        audio_arr, _ = sf.read(r["wav_path"], dtype="float32")
        if audio_arr.ndim > 1:
            audio_arr = audio_arr.mean(axis=1)
        res_w = wm.transcribe(audio_arr, language="id", fp16=False)
        hyp = (res_w.get("text") or "").strip()
        wer, cer = _wer_cer(r["transcript_ref"], hyp)
        r["whisper_hyp"] = hyp
        r["whisper_wer"] = wer
        r["whisper_cer"] = cer
        wer_list.append(wer)
        cer_list.append(cer)
        wer_by_src[r["domain_asal"]].append(wer)

    # Also benchmark NVIDIA Nemotron Omni audio transcription on 6 open-licensed clips (2 per source)
    import base64, os
    env = dict(os.environ)
    if Path(".env").exists():
        for ln in Path(".env").read_text(encoding="utf-8").splitlines():
            if "=" in ln and not ln.startswith("#"):
                k, v = ln.split("=", 1)
                env.setdefault(k.strip(), v.strip())
    nv_key = env.get("NVIDIA_BUILD_API_KEY", "")
    omni_wers = []
    if nv_key:
        omni_picked = collections.Counter()
        for r in enriched_rows:
            if omni_picked[r["domain_asal"]] >= 2:
                continue
            omni_picked[r["domain_asal"]] += 1
            try:
                wav_b64 = base64.b64encode(Path(r["wav_path"]).read_bytes()).decode()
                ro = requests.post(
                    "https://integrate.api.nvidia.com/v1/chat/completions",
                    headers={"Authorization": f"Bearer {nv_key}", "Content-Type": "application/json"},
                    json={
                        "model": "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
                        "messages": [{"role": "user", "content": [
                            {"type": "text", "text": "Transkrip audio bahasa Indonesia ini secara persis tanpa penjelasan:"},
                            {"type": "input_audio", "input_audio": {"data": wav_b64, "format": "wav"}}
                        ]}],
                        "max_tokens": 180,
                        "chat_template_kwargs": {"enable_thinking": False},
                    },
                    timeout=25,
                )
                if ro.ok:
                    ohyp = (ro.json()["choices"][0]["message"].get("content") or "").strip()
                    ower, _ = _wer_cer(r["transcript_ref"], ohyp)
                    r["nvidia_omni_hyp"] = ohyp
                    r["nvidia_omni_wer"] = ower
                    omni_wers.append(ower)
            except Exception:
                pass

    # 3-split stratified multimodal (Acoustic MFCC + Transcript TF-IDF) Classification
    X_acoust = np.vstack(X_acoust_list)
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), max_features=600)
    X_txt = vec.fit_transform([r["transcript_ref"] for r in enriched_rows]).toarray()

    y_domain = np.array([r["domain_asal"] for r in enriched_rows])
    dom_classes = sorted(set(y_domain))
    dom_to_id = {c: i for i, c in enumerate(dom_classes)}
    y_dom_id = np.array([dom_to_id[c] for c in y_domain])

    # Stratified split 60/20/20
    tr_idx, va_idx, te_idx = [], [], []
    for c in dom_classes:
        idxs = [i for i, y in enumerate(y_domain) if y == c]
        n = len(idxs)
        n_tr = max(2, int(0.6 * n))
        n_va = max(1, int(0.2 * n))
        tr_idx.extend(idxs[:n_tr])
        va_idx.extend(idxs[n_tr : n_tr + n_va])
        te_idx.extend(idxs[n_tr + n_va :])

    for i in range(len(enriched_rows)):
        enriched_rows[i]["split"] = "train" if i in tr_idx else "valid" if i in va_idx else "test"

    scaler = StandardScaler().fit(X_acoust[tr_idx])
    X_full = np.hstack([scaler.transform(X_acoust), X_txt]).astype(np.float32)

    # Train audio domain classifier + fitting sweep + evaluate quantized linear heads (FP32, Q4_K_M, FP4+FP8, NVFP4)
    clf_best = LogisticRegression(max_iter=1000, C=2.0, random_state=7).fit(X_full[tr_idx], y_dom_id[tr_idx])
    W_base = clf_best.coef_.astype(np.float32)
    b_base = clf_best.intercept_.astype(np.float32)

    quant_audio_eval = []
    for q_name in ["FP32_Baseline", "Q4_K_M", "FP4_FP8_Mixed", "NVFP4"]:
        if q_name == "Q4_K_M":
            W_q, _, bpw = quantize_q4_k_m_tensor(W_base, is_sensitive=False)
        elif q_name == "FP4_FP8_Mixed":
            W_q, _, bpw = quantize_e2m1_block(W_base, block_size=32, scale_mode="fp16")
        elif q_name == "NVFP4":
            W_q, _, bpw = quantize_e2m1_block(W_base, block_size=16, scale_mode="nvfp4")
        else:
            W_q, bpw = W_base, 32.0
        logits = X_full[te_idx] @ W_q.T + b_base
        preds = np.argmax(logits, axis=1)
        quant_audio_eval.append(
            {
                "scheme": q_name,
                "bits_per_weight": bpw,
                "test_accuracy": round(float(accuracy_score(y_dom_id[te_idx], preds)), 4),
                "test_f1_macro": round(float(f1_score(y_dom_id[te_idx], preds, average="macro")), 4),
            }
        )

    # Also train 11-class classifier on Atika88 (22 clips -> LOOCV / train-test split acoustic+text)
    atika_idx = [i for i, r in enumerate(enriched_rows) if r["domain_asal"] == "atika88_11class"]
    atika_tr = atika_idx[0::2]
    atika_te = atika_idx[1::2]
    y_atika = [enriched_rows[i]["kelas_kalimat"] for i in atika_idx]
    clf_11 = LogisticRegression(max_iter=1000, C=3.0, random_state=7).fit(
        X_full[atika_tr], [enriched_rows[i]["kelas_kalimat"] for i in atika_tr]
    )
    atika_11_acc = accuracy_score([enriched_rows[i]["kelas_kalimat"] for i in atika_te], clf_11.predict(X_full[atika_te]))

    # Also train 8-sector classifier on UMKM TTS WAV clips (odd/even split)
    umkm_idx = [i for i, r in enumerate(enriched_rows) if r["domain_asal"] == "umkm_sintetis"]
    umkm_tr = umkm_idx[0::2]
    umkm_te = umkm_idx[1::2]
    clf_sec = LogisticRegression(max_iter=1000, C=3.0, random_state=7).fit(
        X_full[umkm_tr], [enriched_rows[i]["sektor"] for i in umkm_tr]
    )
    umkm_sec_acc = accuracy_score([enriched_rows[i]["sektor"] for i in umkm_te], clf_sec.predict(X_full[umkm_te]))

    Path("data/asr_research").mkdir(parents=True, exist_ok=True)
    Path("data/asr_research/audio_asr_trained_dataset.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in enriched_rows), encoding="utf-8"
    )
    eval_summary = {
        "total_wav_clips": len(enriched_rows),
        "denoise_applied": False,
        "format_wav": "16kHz 16-bit mono PCM (tanpa denoise)",
        "asr_engine": "openai-whisper tiny (CPU, openaipublic.azureedge.net)",
        "counts_by_source": dict(collections.Counter(r["domain_asal"] for r in enriched_rows)),
        "split_counts": dict(collections.Counter(r["split"] for r in enriched_rows)),
        "faster_whisper_tiny_eval_clips": len(eval_subset_idx),
        "faster_whisper_mean_wer": round(float(np.mean(wer_list)), 4),
        "faster_whisper_mean_cer": round(float(np.mean(cer_list)), 4),
        "faster_whisper_wer_by_source": {k: round(float(np.mean(v)), 4) for k, v in wer_by_src.items()},
        "nvidia_omni_audio_eval_clips": len(omni_wers),
        "nvidia_omni_mean_wer": round(float(np.mean(omni_wers)), 4) if omni_wers else None,
        "domain_3class_quantized_head_eval": quant_audio_eval,
        "atika88_11class_test_accuracy": round(float(atika_11_acc), 4),
        "umkm_8sektor_audio_test_accuracy": round(float(umkm_sec_acc), 4),
    }
    Path("hasil/audio_asr_eval.json").write_text(json.dumps(eval_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return eval_summary


if __name__ == "__main__":
    summary = run_audio_asr_and_classification()
    print(json.dumps(summary, ensure_ascii=False, indent=2))
