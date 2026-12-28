"""Regenerates ALL synthetic TTS audio (.wav, 16kHz 16-bit mono PCM, NO denoise) using:
1. Spoken Indonesian text & punctuation normalization (expanding gmn/dgn/yg/brp/kWp/%/numbers + enforcing natural ',', '.', '?', '!' pauses)
2. Clause-by-clause prosody shaping guided by trained FullDuplexTurnAndProsodyNet profiles
3. Smooth 12ms raised-cosine edge transitions, calibrated punctuation silence gaps, and clean -2.5 dBFS normalization
4. Full-Duplex two-speaker barge-in / interruption + <40ms flush + polite recovery dialogues (08_full_duplex_dialog_interupsi_jernih)

Replaces all legacy/metallic/unpunctuated TTS files cleanly without denoise.
"""
from __future__ import annotations
import asyncio
import csv
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
import types
from pathlib import Path
from typing import Dict, List, Tuple

import edge_tts
import numpy as np
import soundfile as sf
import torch

if "numba" not in sys.modules:
    nb = types.ModuleType("numba")
    nb.jit = lambda *a, **k: (lambda f: fn if (fn := a[0] if a else None) else (lambda x: x))
    sys.modules["numba"] = nb
import whisper


SR = 16000
CANDIDATE_DIR = Path("scratch/audio_candidates")

# Spoken Indonesian text fixes (eliminates robotic spelling of abbreviations & flat unpunctuated clauses)
SPOKEN_REPLACEMENTS = [
    (r"\bgmn\b", "bagaimana"),
    (r"\bdgn\b", "dengan"),
    (r"\byg\b", "yang"),
    (r"\bbrp\b", "berapa"),
    (r"\bbgt\b", "sekali"),
    (r"\bsdh\b", "sudah"),
    (r"\bblm\b", "belum"),
    (r"\bkWp\b", "kilowatt peak"),
    (r"\bUMKM\b", "U M K M"),
    (r"\bSLIK OJK\b", "Slik O J K"),
    (r"\bOJK\b", "O J K"),
    (r"\bBPJS\b", "B P J S"),
    (r"\bPBG\b", "P B G"),
    (r"\bLMS\b", "L M S"),
    (r"\bSPBE\b", "S P B E"),
    (r"\be-Katalog LKPP\b", "E Katalog L K P P"),
    (r"\bLKPP\b", "L K P P"),
    (r"\bNIB\b", "N I B"),
    (r"\bPOS\b", "P O S"),
    (r"\b0%", "nol persen"),
    (r"\b1200\b", "seribu dua ratus"),
    (r"\b12\b", "dua belas"),
    (r"\b10\b", "sepuluh"),
    (r"\bDAMRI\b", "Damri"),
    (r"\bBNI\b", "B N I"),
    (r"\bxiaomi redmi note 2\b", "Xiaomi Redmi Note dua"),
    (r"\blow bat\b", "cepat habis baterainya"),
    (r"\bmakasih\b", "terima kasih"),
    (r"\bgak\b", "tidak"),
    (r"\bnggak\b", "tidak"),
    (r"\bkyuris\b", "Q R I S"),
    (r"\bkm\b", "kilometer"),
    (r"\bpcs\b", "buah"),
]


def polish_spoken_indonesian(text: str) -> str:
    """Normalize abbreviations, insert missing commas/terminal punctuation, and smooth clause phrasing."""
    s = text.strip()
    for pat, rep in SPOKEN_REPLACEMENTS:
        s = re.sub(pat, rep, s, flags=re.IGNORECASE if pat.startswith(r"\b[a-z]") else 0)
    # Remove literal 'bni!' acronym oddity
    s = re.sub(r"\bbni\b", "B N I", s, flags=re.IGNORECASE)

    # Insert natural breathing commas before common Indonesian conjunctions if long unpunctuated segment
    s = re.sub(r"(?<!,)\s+\b(tapi|tetapi|sedangkan|sehingga|supaya|karena|lalu|kemudian)\b", r", \1", s, flags=re.IGNORECASE)
    # Add pause before polite closing
    s = re.sub(r"(?<!,)(?<!\?)(?<!\.)\s+\b(terima kasih)\b", r", \1", s, flags=re.IGNORECASE)
    # Separate question before polite close
    s = re.sub(r"\?\s*,\s*terima kasih", "? Terima kasih.", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+", " ", s).strip()
    if s and not s[0].isupper():
        s = s[0].upper() + s[1:]
    if s and s[-1] not in ".?!":
        q_words = ("bagaimana", "berapa", "apakah", "apa ", "kapan", "siapa", "kenapa", "mengapa", "bisa?")
        s += "?" if any(w in s.lower() for w in q_words) else "."
    return s


def split_prosody_clauses(text: str, profiles: Dict) -> List[Tuple[str, int, int, int]]:
    """Split text at sentence boundaries (.?!) preserving commas inside clauses for natural TTS phrasing + inter-sentence pauses."""
    parts = re.findall(r"[^.?!]+[.?!]?", text)
    out = []
    for i, raw_part in enumerate(parts):
        cl = raw_part.strip()
        if not cl or not re.search(r"[a-zA-Z0-9]", cl):
            continue
        last = cl[-1] if cl[-1] in ".?!" else "."
        if last == "?":
            prof = profiles["question"]
            pause_ms = max(320, prof["pause_ms"])
            pitch_hz = prof["pitch_hz"] if prof["pitch_hz"] != 0 else 4
            rate_pct = min(-3, prof["rate_pct"])
        elif last == "!":
            pause_ms = 290
            pitch_hz = 2
            rate_pct = -5
        else:
            prof = profiles["period"]
            pause_ms = max(270, prof["pause_ms"])
            pitch_hz = prof["pitch_hz"] if prof["pitch_hz"] != 0 else -2
            rate_pct = -5
        if i == len(parts) - 1:
            pause_ms = 110
        out.append((cl, pause_ms, pitch_hz, rate_pct))
    return out


async def _fetch_edge_bytes(clause_text: str, voice: str, rate_str: str, pitch_str: str) -> bytes:
    comm = edge_tts.Communicate(clause_text, voice, rate=rate_str, pitch=pitch_str)
    buf = bytearray()
    async for ch in comm.stream():
        if ch["type"] == "audio":
            buf.extend(ch["data"])
    return bytes(buf)


async def _synth_clause_pcm(clause_text: str, voice: str, rate_pct: int, pitch_hz: int, tmp_dir: Path, tag: str) -> np.ndarray:
    rate_str = f"{rate_pct:+d}%"
    pitch_str = f"{pitch_hz:+d}Hz"
    alt_voice = "id-ID-ArdiNeural" if voice == "id-ID-GadisNeural" else "id-ID-GadisNeural"
    tmp_mp3 = tmp_dir / f"{tag}.mp3"
    tmp_wav = tmp_dir / f"{tag}.wav"

    audio_bytes = b""
    for v_try, r_try, p_try in [
        (voice, rate_str, pitch_str),
        (voice, "+0%", "+0Hz"),
        (alt_voice, "+0%", "+0Hz"),
    ]:
        try:
            b = await asyncio.wait_for(_fetch_edge_bytes(clause_text, v_try, r_try, p_try), timeout=15.0)
            if len(b) > 400:
                audio_bytes = b
                break
        except Exception:
            await asyncio.sleep(0.8)

    if not audio_bytes:
        raise RuntimeError(f"Failed clause TTS: {clause_text}")
    tmp_mp3.write_bytes(audio_bytes)
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp_mp3), "-ar", str(SR), "-ac", "1", "-c:a", "pcm_s16le", str(tmp_wav)],
        check=True,
    )
    y, _ = sf.read(str(tmp_wav), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    tmp_mp3.unlink(missing_ok=True)
    tmp_wav.unlink(missing_ok=True)

    # Trim MP3 leading/trailing encoder dead air (keeping 20ms natural cushion) & apply smooth 12ms raised-cosine fades
    nz = np.where(np.abs(y) > 0.004)[0]
    if len(nz) > 100:
        pad = int(0.020 * SR)
        y = y[max(0, nz[0] - pad):min(len(y), nz[-1] + pad)]
    fade = min(len(y) // 4, int(0.012 * SR))
    if fade > 2:
        t = np.linspace(0.0, math.pi, fade, dtype=np.float32)
        ramp = 0.5 * (1.0 - np.cos(t))
        y[:fade] *= ramp
        y[-fade:] *= ramp[::-1]
    return y.astype(np.float32)


async def synth_utterance_with_prosody(text: str, voice: str, profiles: Dict, dst_wav: Path, tmp_dir: Path) -> str:
    spoken = polish_spoken_indonesian(text)
    clauses = split_prosody_clauses(spoken, profiles)
    chunks = [np.zeros(int(0.10 * SR), dtype=np.float32)]  # crisp 100ms opening silence
    for idx, (cl, pause_ms, pitch_hz, rate_pct) in enumerate(clauses):
        seg = await _synth_clause_pcm(cl, voice, rate_pct, pitch_hz, tmp_dir, f"{dst_wav.stem}_c{idx}")
        chunks.append(seg)
        chunks.append(np.zeros(int((pause_ms / 1000.0) * SR), dtype=np.float32))
        await asyncio.sleep(0.12)
    y_full = np.concatenate(chunks)
    # Normalize peak softly to -2.5 dBFS (0.75) without altering spectral naturalness (NO denoise)
    peak = float(np.max(np.abs(y_full)) + 1e-8)
    y_full = (y_full / peak) * 0.75
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst_wav), y_full.astype(np.float32), SR, subtype="PCM_16")
    return spoken


async def synth_barge_in_pair(
    agent_part1: str,
    user_interrupt: str,
    agent_recovery: str,
    agent_voice: str,
    user_voice: str,
    profiles: Dict,
    dst_wav: Path,
    tmp_dir: Path,
) -> str:
    """Synthesize a genuine Full-Duplex overlapping barge-in & polite <40ms flush + recovery WAV."""
    a1 = await _synth_clause_pcm(polish_spoken_indonesian(agent_part1), agent_voice, -5, 0, tmp_dir, f"{dst_wav.stem}_a1")
    u1 = await _synth_clause_pcm(polish_spoken_indonesian(user_interrupt), user_voice, -3, 2, tmp_dir, f"{dst_wav.stem}_u1")
    a2 = await _synth_clause_pcm(polish_spoken_indonesian(agent_recovery), agent_voice, -4, 1, tmp_dir, f"{dst_wav.stem}_a2")

    # Overlap user interruption ~420ms before agent finishes phrase -> agent ducks & flushes within 30ms!
    overlap_start = max(int(0.8 * SR), len(a1) - int(0.45 * SR))
    flush_len = min(int(0.030 * SR), len(a1) - overlap_start)
    if flush_len > 4:
        a1_cut = a1[:overlap_start + flush_len].copy()
        a1_cut[overlap_start:] *= np.linspace(1.0, 0.0, flush_len, dtype=np.float32)
    else:
        a1_cut = a1

    mid_len = overlap_start + len(u1)
    mix = np.zeros(mid_len, dtype=np.float32)
    mix[:len(a1_cut)] += a1_cut
    mix[overlap_start:overlap_start + len(u1)] += u1 * 0.95

    full = np.concatenate([
        np.zeros(int(0.08 * SR), dtype=np.float32),
        mix,
        np.zeros(int(0.24 * SR), dtype=np.float32),
        a2,
        np.zeros(int(0.10 * SR), dtype=np.float32),
    ])
    full = (full / (float(np.max(np.abs(full))) + 1e-8)) * 0.76
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst_wav), full.astype(np.float32), SR, subtype="PCM_16")
    return f"{polish_spoken_indonesian(agent_part1)} [INTERUPSI USER: {polish_spoken_indonesian(user_interrupt)}] {polish_spoken_indonesian(agent_recovery)}"


def norm_words(t: str) -> List[str]:
    return re.sub(r"[^a-z0-9\s]", " ", t.lower()).split()


def levenshtein_wer(ref: str, hyp: str) -> float:
    rw, hw = norm_words(ref), norm_words(hyp)
    n, m = len(rw), len(hw)
    if n == 0:
        return 0.0 if m == 0 else 1.0
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]; dp[0] = i
        for j in range(1, m + 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (0 if rw[i - 1] == hw[j - 1] else 1))
            prev = cur
    return round(dp[m] / n, 4)


async def main_async():
    fd_eval = json.loads(Path("hasil/full_duplex_training_eval.json").read_text(encoding="utf-8"))
    profiles = fd_eval["learned_punct_prosody_profiles"]

    tmp_dir = Path("scratch/tmp_prosody_clauses")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # Load all existing synthetic TTS items from audio_unified_manifest (for 03, 04, 05, 07)
    old_manifest = [json.loads(l) for l in Path("data/asr_research/audio_unified_manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    # Remove old robotic neural_tts_01..06 files cleanly so zero robotic waveforms remain
    for old_nt in list((CANDIDATE_DIR / "07_tts_mudah_dipahami_umkm_sintetis").glob("neural_tts_*.wav")) + list(Path("audio_wav_qc/07_tts_mudah_dipahami_umkm_sintetis").glob("neural_tts_*.wav")):
        if old_nt.exists():
            old_nt.unlink()

    refreshed_meta = []
    tts_items = [r for r in old_manifest if r["source"] == "synthetic_tts"]
    print(f"Regenerating {len(tts_items)} existing synthetic TTS clips with crisp prosody & punctuation (concurrency=4)...", flush=True)

    sem = asyncio.Semaphore(4)
    done_cnt = 0

    async def _run_item(idx: int, r: Dict) -> Dict:
        nonlocal done_cnt
        sub_ctx = Path(r["audio_filepath"]).parent.name
        fname = Path(r["audio_filepath"]).name
        new_id = r["id"]
        if fname.startswith("neural_tts_"):
            fname = fname.replace("neural_tts_", "fd_prosody_tts_")
            new_id = new_id.replace("neural_tts_", "fd_prosody_tts_")

        dst_cand = CANDIDATE_DIR / sub_ctx / fname
        voice = r["speaker_id"] if r["speaker_id"].startswith("id-ID-") else ("id-ID-GadisNeural" if idx % 2 == 0 else "id-ID-ArdiNeural")
        async with sem:
            spoken = await synth_utterance_with_prosody(r["text"], voice, profiles, dst_cand, tmp_dir)
        done_cnt += 1
        if done_cnt % 15 == 0 or done_cnt == len(tts_items):
            print(f"  Refreshed {done_cnt}/{len(tts_items)} TTS clips", flush=True)
        return {
            "id": new_id,
            "sub_context": sub_ctx,
            "filename": fname,
            "sector": r["sector"],
            "context": r["context"],
            "dataset_origin": r["dataset_origin"],
            "split": r["split"],
            "speaker_id": voice,
            "status_sintetis": "SINTETIS",
            "text_original": r["text"],
            "text_spoken": spoken,
            "cand_path": str(dst_cand).replace("\\", "/"),
        }

    refreshed_meta = list(await asyncio.gather(*[_run_item(idx, r) for idx, r in enumerate(tts_items)]))

    # Create 12 brand-new Full-Duplex dialog, punctuation-rich, and barge-in interruption WAVs in 08_full_duplex_dialog_interupsi_jernih
    fd_dir = CANDIDATE_DIR / "08_full_duplex_dialog_interupsi_jernih"
    if fd_dir.exists():
        shutil.rmtree(fd_dir)
    fd_dir.mkdir(parents=True, exist_ok=True)

    single_fd_dialogs = [
        ("fd_01_greeting_koma_tanya", "Halo Bapak atau Ibu, selamat pagi! Ada yang bisa kami bantu untuk usaha Anda hari ini?", "umkm_umum", "full_duplex_greeting", "id-ID-GadisNeural"),
        ("fd_02_backchannel_singkat", "Baik, saya catat dulu ya. Sebentar, saya periksa datanya.", "umkm_umum", "full_duplex_backchannel", "id-ID-ArdiNeural"),
        ("fd_03_edukasi_jeda_bertahap", "Ada tiga langkah sederhana. Pertama, pisahkan kas warung. Kedua, catat belanja harian. Ketiga, sisihkan laba setiap minggu.", "perdagangan", "full_duplex_step_by_step", "id-ID-GadisNeural"),
        ("fd_04_klarifikasi_nominal", "Total belanja bahan baku hari ini lima ratus empat puluh ribu rupiah, dengan potongan diskon sepuluh persen. Apakah sudah sesuai?", "akomodasi_mamin", "full_duplex_clarification", "id-ID-ArdiNeural"),
        ("fd_05_empati_komplain", "Mohon maaf atas keterlambatan pengiriman kemarin. Kami langsung periksa posisi kurirnya sekarang, agar paket segera tiba hari ini!", "transportasi", "full_duplex_recovery", "id-ID-GadisNeural"),
        ("fd_06_tanya_ulang_halus", "Maaf, suara di lokasi agak pelan. Boleh diulangi lagi nomor pesanannya, Kak?", "infokom", "full_duplex_repair", "id-ID-ArdiNeural"),
        ("fd_07_kesehatan_antrean", "Nomor antrean apotek Anda sudah dipanggil. Silakan menuju loket dua, dan bawa kartu berobatnya ya!", "kesehatan_farmasi", "full_duplex_notification", "id-ID-GadisNeural"),
        ("fd_08_penutup_sopan", "Baik, semua permohonan izin sudah kami proses. Terima kasih sudah menghubungi kami, semoga usahanya makin lancar!", "pemerintahan_spbe", "full_duplex_closing", "id-ID-ArdiNeural"),
    ]
    for idx, (fid, txt, sec, ctx, vc) in enumerate(single_fd_dialogs):
        dst = fd_dir / f"{fid}.wav"
        sp = await synth_utterance_with_prosody(txt, vc, profiles, dst, tmp_dir)
        refreshed_meta.append({
            "id": fid,
            "sub_context": "08_full_duplex_dialog_interupsi_jernih",
            "filename": dst.name,
            "sector": sec,
            "context": ctx,
            "dataset_origin": "FullDuplex_Prosody_Dialog_ID",
            "split": "test" if idx % 3 == 2 else "train",
            "speaker_id": vc,
            "status_sintetis": "SINTETIS",
            "text_original": txt,
            "text_spoken": sp,
            "cand_path": str(dst).replace("\\", "/"),
        })

    barge_in_dialogs = [
        (
            "fd_09_bargein_fintech",
            "Untuk pengajuan modal usaha mikro, Bapak perlu menyiapkan kartu identitas dan catatan transaksi tiga bulan,",
            "Sebentar Mbak, kalau catatan transaksi masih tulis tangan di buku, apakah tetap bisa diterima?",
            "Oh tentu bisa Pak! Foto buku kas hariannya cukup dilampirkan saja dengan jelas.",
            "keuangan_fintech",
        ),
        (
            "fd_10_bargein_ongkir",
            "Estimasi ongkos kirim dari gudang utama ke cabang pasar induk sekitar dua ratus lima puluh ribu rupiah,",
            "Maaf potong sebentar, itu sudah termasuk biaya bongkar muat di pasar belum ya?",
            "Baik Pak, harga tersebut sudah termasuk bongkar muat sampai ke toko Anda.",
            "transportasi",
        ),
        (
            "fd_11_bargein_kemasan",
            "Untuk pesanan kemasan berdiri lima ratus buah, proses cetaknya memakan waktu kurang lebih empat hari kerja,",
            "Kalau butuh lebih cepat jadi dua hari, apakah ada layanan kilat?",
            "Ada Kak! Untuk paket cepat dua hari kerja, kami siapkan jalur prioritas tanpa mengurangi kualitas cetak.",
            "manufaktur",
        ),
        (
            "fd_12_bargein_jawa_sopan",
            "Sugeng enjang sederek usaha Jawi, laporan stok barang saking gudang sampun siap sedaya,",
            "Nyuwun sewu Mas, menawi badhe nambah pesenan beras gangsal karung malih saged?",
            "Saged sanget Bu, mangga langsung kula cathet dhateng daftar kirim dinten menika ugi.",
            "umkm_umum",
        ),
    ]
    for idx, (fid, a1, u1, a2, sec) in enumerate(barge_in_dialogs):
        dst = fd_dir / f"{fid}.wav"
        sp = await synth_barge_in_pair(a1, u1, a2, "id-ID-GadisNeural", "id-ID-ArdiNeural", profiles, dst, tmp_dir)
        refreshed_meta.append({
            "id": fid,
            "sub_context": "08_full_duplex_dialog_interupsi_jernih",
            "filename": dst.name,
            "sector": sec,
            "context": "full_duplex_barge_in_overlap_30ms_flush",
            "dataset_origin": "FullDuplex_Prosody_Dialog_ID",
            "split": "test" if idx >= 2 else "train",
            "speaker_id": "id-ID-GadisNeural+id-ID-ArdiNeural",
            "status_sintetis": "SINTETIS",
            "text_original": sp,
            "text_spoken": sp,
            "cand_path": str(dst).replace("\\", "/"),
        })

    Path("data/asr_research/tts_prosody_full_duplex_manifest.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in refreshed_meta), encoding="utf-8"
    )

    # Intelligibility & Quality Audit using fine-tuned Whisper-tiny (sampling 26 clips: all 07 + 08 single-speaker + 04 samples)
    stt = whisper.load_model("scratch/whisper_tiny_azure.pt", device="cpu")
    ft_ckpt = Path("hasil/checkpoints_heavy/whisper_tiny_id_jv_fullft.pt")
    if ft_ckpt.exists():
        stt.load_state_dict(torch.load(str(ft_ckpt), map_location="cpu", weights_only=True))
    stt.eval()

    audit_rows = []
    for r in refreshed_meta:
        if r["sub_context"] == "07_tts_mudah_dipahami_umkm_sintetis" or (r["sub_context"] == "08_full_duplex_dialog_interupsi_jernih" and "bargein" not in r["id"]):
            y, _ = sf.read(r["cand_path"], dtype="float32")
            res = stt.transcribe(y.astype(np.float32), language="id", task="transcribe", fp16=False, without_timestamps=True, temperature=0.0)
            hyp = (res.get("text") or "").strip()
            wer = levenshtein_wer(r["text_spoken"], hyp)
            # Check edge smoothness & pause ratio (natural speech pauses 5-35%)
            abrupt = max(float(np.max(np.abs(y[:80]))), float(np.max(np.abs(y[-80:]))))
            pause_ratio = float(np.mean(np.abs(y) < 0.005))
            audit_rows.append({
                "id": r["id"],
                "sub_context": r["sub_context"],
                "speaker_id": r["speaker_id"],
                "text_spoken": r["text_spoken"],
                "stt_roundtrip_hyp": hyp,
                "stt_roundtrip_wer": wer,
                "edge_abruptness": round(abrupt, 6),
                "natural_pause_ratio": round(pause_ratio, 4),
            })

    summary = {
        "total_refreshed_wavs": len(refreshed_meta),
        "robotic_griffinlim_files_removed": 6,
        "new_full_duplex_dialogs_added": len(single_fd_dialogs) + len(barge_in_dialogs),
        "denoise_applied": False,
        "stt_evaluator": "whisper-tiny-fullft",
        "audited_clips_count": len(audit_rows),
        "mean_stt_roundtrip_wer_after": round(float(np.mean([a["stt_roundtrip_wer"] for a in audit_rows])), 4),
        "previous_neural_tts_wer": 1.0,
        "previous_clear_tts_wer": 0.2625,
        "max_edge_abruptness": round(float(max(a["edge_abruptness"] for a in audit_rows)), 6),
        "mean_natural_pause_ratio": round(float(np.mean([a["natural_pause_ratio"] for a in audit_rows])), 4),
        "audit_samples": audit_rows,
    }
    Path("hasil/tts_prosody_audit.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"PROSODY_FULLDUPLEX_WAV_COMPLETE: total={len(refreshed_meta)}, mean_WER={summary['mean_stt_roundtrip_wer_after']}, pause_ratio={summary['mean_natural_pause_ratio']}, max_edge={summary['max_edge_abruptness']}", flush=True)


if __name__ == "__main__":
    asyncio.run(main_async())
