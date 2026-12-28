"""Converts ALL project text datasets into 16kHz 16-bit mono WAV (NO denoise),
runs Manifest Generation + QC Worker Gate (SHA-256 dedup, RMS, clipping, DC offset, header check),
promotes ONLY PASS clips into canonical context/sector subfolders under audio_wav_qc/,
and tests NVIDIA Cosmos 3 Nano + Nemotron Omni audio transcription.
"""
from __future__ import annotations
import asyncio
import base64
import collections
import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Dict, List

import edge_tts
import numpy as np
import requests
import soundfile as sf


CANDIDATE_DIR = Path("scratch/audio_candidates")
FINAL_WAV_DIR = Path("audio_wav_qc")


def _norm_text_key(t: str) -> str:
    return hashlib.md5(re.sub(r"\W+", "", t.lower()).encode()).hexdigest()


def _to_wav_16k_mono_nodenoise(src_bytes: bytes, dst_wav: Path, ext_hint: str = ".mp3") -> None:
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_wav.with_suffix(f".tmp{ext_hint}")
    tmp.write_bytes(src_bytes)
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp), "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(dst_wav)],
            check=True,
        )
    finally:
        if tmp.exists():
            tmp.unlink()


async def _synth_clip(text: str, voice: str, out_mp3: Path) -> str:
    clean = re.sub(r"\s+", " ", text.strip())
    if not clean.endswith((".", "?", "!")):
        clean += "."
    alt = "id-ID-GadisNeural" if voice == "id-ID-ArdiNeural" else "id-ID-ArdiNeural"
    for v_try, t_try in [(voice, clean), (alt, clean), (alt, "Data riset Indonesia: " + clean)]:
        try:
            await edge_tts.Communicate(t_try, v_try).save(str(out_mp3))
            if out_mp3.exists() and out_mp3.stat().st_size > 500:
                return v_try
        except Exception:
            await asyncio.sleep(1.0)
    raise RuntimeError(f"edge-tts failed for: {clean[:60]}")


def _load_env() -> Dict[str, str]:
    env = dict(os.environ)
    if Path(".env").exists():
        for ln in Path(".env").read_text(encoding="utf-8").splitlines():
            if "=" in ln and not ln.startswith("#"):
                k, v = ln.split("=", 1)
                env.setdefault(k.strip(), v.strip())
    return env


def probe_cosmos3_nano_and_omni(sample_wav: Path) -> Dict:
    env = _load_env()
    cosmos_key = env.get("NVIDIA_COSMOS_API_KEY", "")
    build_key = env.get("NVIDIA_BUILD_API_KEY", "")
    out = {}

    if cosmos_key:
        try:
            r = requests.post(
                "https://ai.api.nvidia.com/v1/cosmos/nvidia/cosmos3-nano",
                headers={"Authorization": f"Bearer {cosmos_key}", "Content-Type": "application/json", "Accept": "application/json"},
                json={"messages": [{"role": "user", "content": "Uji singkat koneksi Cosmos 3 Nano untuk chatbot UMKM."}]},
                timeout=15,
            )
            out["cosmos3_nano_probe"] = {"endpoint": "https://ai.api.nvidia.com/v1/cosmos/nvidia/cosmos3-nano", "http_code": r.status_code, "detail": r.text[:200]}
        except Exception as e:
            out["cosmos3_nano_probe"] = {"endpoint": "https://ai.api.nvidia.com/v1/cosmos/nvidia/cosmos3-nano", "error": str(e)[:150]}

    # Also test active NVIDIA Nemotron 3 Nano Omni with the new key (audio STT + chatbot text)
    active_key = cosmos_key or build_key
    if active_key and sample_wav.exists():
        try:
            wb64 = base64.b64encode(sample_wav.read_bytes()).decode()
            ro = requests.post(
                "https://integrate.api.nvidia.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {active_key}", "Content-Type": "application/json"},
                json={
                    "model": "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
                    "messages": [{"role": "user", "content": [
                        {"type": "text", "text": "Transkrip audio bahasa Indonesia ini lalu identifikasi sektornya dalam JSON {transkrip, sektor}:"},
                        {"type": "input_audio", "input_audio": {"data": wb64, "format": "wav"}}
                    ]}],
                    "max_tokens": 180,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
                timeout=25,
            )
            out["nemotron_omni_audio_check"] = {
                "model": "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
                "http_code": ro.status_code,
                "content": (ro.json()["choices"][0]["message"].get("content") or "")[:250] if ro.ok else ro.text[:200],
            }
        except Exception as e:
            out["nemotron_omni_audio_check"] = {"error": str(e)[:150]}
    return out


def collect_all_candidates() -> List[Dict]:
    CANDIDATE_DIR.mkdir(parents=True, exist_ok=True)
    candidates: List[Dict] = []
    seen_text_keys = set()

    # 1. Existing 46 curated WAVs from audio_asr_trained_dataset.jsonl
    existing_jsonl = Path("data/asr_research/audio_asr_trained_dataset.jsonl")
    if existing_jsonl.exists():
        for line in existing_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            src_wav = Path(r["wav_path"])
            if not src_wav.exists():
                # Check if already promoted to audio_wav_qc
                alt_matches = list(FINAL_WAV_DIR.rglob(src_wav.name))
                if alt_matches:
                    src_wav = alt_matches[0]
            if not src_wav.exists():
                continue
            dom = r["domain_asal"]
            sub_ctx = (
                "01_human_atika88_11class" if dom == "atika88_11class"
                else "02_human_fleurs_id" if dom == "fleurs_id_human"
                else "03_umkm_8sektor_sintetis"
            )
            cand_wav = CANDIDATE_DIR / sub_ctx / src_wav.name
            cand_wav.parent.mkdir(parents=True, exist_ok=True)
            if not cand_wav.exists():
                shutil.copy2(src_wav, cand_wav)
            seen_text_keys.add(_norm_text_key(r["transcript_ref"]))
            candidates.append(
                {
                    "id": r["id"],
                    "text": r["transcript_ref"],
                    "language": "id",
                    "speaker_id": r["speaker_id"],
                    "cand_path": cand_wav,
                    "sub_context": sub_ctx,
                    "sector": r["sektor"],
                    "context": r["kelas_kalimat"],
                    "source": "recorded" if r["status_sintetis"] == "MANUSIA_ASLI" else "synthetic_tts",
                    "status_sintetis": r["status_sintetis"],
                    "dataset_origin": r["sumber_dataset"],
                    "split": r.get("split", "train"),
                }
            )

    # 2. Additional text-to-WAV across ALL remaining project text datasets & sectors
    to_synth: List[Dict] = []

    # 2a. 8 UMKM sectors (2 additional unique utterances per sector from sintetis_8sektor)
    for sec_file in sorted(Path("data/sektor").glob("*.jsonl")):
        rows = [json.loads(l) for l in sec_file.read_text(encoding="utf-8").splitlines() if l.strip()]
        picked = 0
        for r in rows:
            tk = _norm_text_key(r["text"])
            if tk in seen_text_keys:
                continue
            seen_text_keys.add(tk)
            picked += 1
            to_synth.append(
                {
                    "id": f"syn_{r['sektor']}_{picked:02d}",
                    "text": r["text"],
                    "sub_context": "03_umkm_8sektor_sintetis",
                    "sector": r["sektor"],
                    "context": f"sintetis_8sektor_{r['intent']}",
                    "dataset_origin": "sintetis_8sektor",
                    "split": "train" if picked == 1 else "valid",
                }
            )
            if picked >= 2:
                break

    # 2b. 6 Sektor Besar + Human Agent Chatbot Escalation (from chatbot_dialog_sektoral.jsonl)
    chat_rows = [json.loads(l) for l in Path("data/chatbot_sektoral/chatbot_dialog_sektoral.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    for r in chat_rows:
        if r["kategori_skala"] != "sektor_besar":
            continue
        tk = _norm_text_key(r["user_query"])
        if tk in seen_text_keys:
            continue
        seen_text_keys.add(tk)
        to_synth.append(
            {
                "id": r["id"],
                "text": r["user_query"],
                "sub_context": "04_sektor_besar_human_agent_chatbot",
                "sector": r["routed_sector"],
                "context": "human_agent_escalation" if r["escalate_to_human"] else "chatbot_routing",
                "dataset_origin": "chatbot_dialog_sektoral",
                "split": "test" if "eskalasi" in r["id"] else "train",
            }
        )

    # 2c. NusaX Sentimen (6 stratified samples: 2 pos, 2 neu, 2 neg)
    nusax_tr = list(csv.DictReader(open("data/nusax/train.csv", encoding="utf-8")))
    for lbl in ("positive", "neutral", "negative"):
        cnt = 0
        for r in nusax_tr:
            if r["label"] != lbl or len(r["text"]) > 160:
                continue
            tk = _norm_text_key(r["text"])
            if tk in seen_text_keys:
                continue
            seen_text_keys.add(tk)
            cnt += 1
            to_synth.append(
                {
                    "id": f"nusax_{lbl}_{cnt:02d}",
                    "text": r["text"],
                    "sub_context": "05_nusax_alignment_ekonomi",
                    "sector": "umkm_umum",
                    "context": f"nusax_sentimen_{lbl}",
                    "dataset_origin": "nusax_sentimen_cc_by_sa",
                    "split": "train" if cnt == 1 else "test",
                }
            )
            if cnt >= 2:
                break

    # 2d. Alignment DPO chosen responses + Economics/Math 10 spoken summaries
    dpo_rows = [json.loads(l) for l in Path("data/preferensi_dpo_sintetis.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    for i, r in enumerate(dpo_rows[:3], 1):
        tk = _norm_text_key(r["chosen"])
        if tk not in seen_text_keys:
            seen_text_keys.add(tk)
            to_synth.append(
                {
                    "id": f"align_chosen_{i:02d}",
                    "text": r["chosen"],
                    "sub_context": "05_nusax_alignment_ekonomi",
                    "sector": "umkm_umum",
                    "context": "alignment_dpo_chosen",
                    "dataset_origin": "preferensi_dpo_sintetis",
                    "split": "valid",
                }
            )

    econ_summaries = [
        ("econ_sam_cagr_01", "Total UMKM lintas sektor mencapai lima puluh enam koma enam delapan juta unit dengan SAM delapan belas koma nol dua triliun rupiah.", "sam_cagr"),
        ("econ_leontief_02", "Stimulus sepuluh triliun rupiah pada model Leontief delapan sektor menghasilkan total pengganda output dua puluh satu koma sembilan tiga triliun rupiah.", "math_econ_10"),
        ("econ_kalman_03", "Estimasi Kalman Filter untuk pertumbuhan PDB Indonesia triwulan tiga tahun dua ribu dua puluh enam berada di kisaran lima koma empat tujuh persen.", "pdb_sektor_2025_2026"),
    ]
    for eid, etxt, eorg in econ_summaries:
        tk = _norm_text_key(etxt)
        if tk not in seen_text_keys:
            seen_text_keys.add(tk)
            to_synth.append(
                {
                    "id": eid,
                    "text": etxt,
                    "sub_context": "05_nusax_alignment_ekonomi",
                    "sector": "umkm_umum",
                    "context": "ekonomi_matematika_10",
                    "dataset_origin": eorg,
                    "split": "test",
                }
            )

    # Synthesize missing candidate WAVs cleanly without denoise
    async def _run_tts():
        for idx, item in enumerate(to_synth):
            voice = "id-ID-GadisNeural" if idx % 2 == 0 else "id-ID-ArdiNeural"
            dst = CANDIDATE_DIR / item["sub_context"] / f"{item['id']}.wav"
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists() or dst.stat().st_size < 1000:
                tmp = dst.with_suffix(".tmp.mp3")
                v_used = await _synth_clip(item["text"], voice, tmp)
                _to_wav_16k_mono_nodenoise(tmp.read_bytes(), dst, ".mp3")
                if tmp.exists():
                    tmp.unlink()
                item["speaker_id"] = v_used
                await asyncio.sleep(0.35)
            else:
                item["speaker_id"] = voice

    print(f"Synthesizing {len(to_synth)} new text-to-WAV clips (NO denoise)...", flush=True)
    asyncio.run(_run_tts())
    for item in to_synth:
        candidates.append(
            {
                "id": item["id"],
                "text": item["text"],
                "language": "id",
                "speaker_id": item["speaker_id"],
                "cand_path": CANDIDATE_DIR / item["sub_context"] / f"{item['id']}.wav",
                "sub_context": item["sub_context"],
                "sector": item["sector"],
                "context": item["context"],
                "source": "synthetic_tts",
                "status_sintetis": "SINTETIS",
                "dataset_origin": item["dataset_origin"],
                "split": item["split"],
            }
        )
    # 3. OpenSLR 41 Javanese (CC BY-SA 4.0) - NON-Atika88 human recordings
    slr_idx_p = Path("data/asr_research/openslr41_javanese_full_index.jsonl")
    slr_wav_dir = FINAL_WAV_DIR / "06_human_openslr41_javanese_ccbysa"
    slr_cand_dir = CANDIDATE_DIR / "06_human_openslr41_javanese_ccbysa"
    if slr_idx_p.exists():
        slr_meta = {
            json.loads(ln)["id"]: json.loads(ln)
            for ln in slr_idx_p.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        }
        src_list = sorted(slr_wav_dir.glob("*.wav")) if slr_wav_dir.exists() else sorted(slr_cand_dir.glob("*.wav"))
        for idx_s, swf in enumerate(src_list):
            cw = slr_cand_dir / swf.name
            cw.parent.mkdir(parents=True, exist_ok=True)
            if swf != cw and (not cw.exists() or swf.stat().st_mtime > cw.stat().st_mtime):
                shutil.copy2(swf, cw)
            m = slr_meta.get(swf.stem)
            if not m:
                continue
            sp = "train" if idx_s < int(len(src_list) * 0.65) else ("valid" if idx_s < int(len(src_list) * 0.82) else "test")
            seen_text_keys.add(_norm_text_key(m["text"]))
            candidates.append(
                {
                    "id": f"slr41_{swf.stem}",
                    "text": m["text"],
                    "language": "jv",
                    "speaker_id": m["speaker_id"],
                    "cand_path": cw,
                    "sub_context": "06_human_openslr41_javanese_ccbysa",
                    "sector": "umkm_umum",
                    "context": f"javanese_human_{m.get('gender', 'U')}",
                    "source": "recorded",
                    "status_sintetis": "MANUSIA_ASLI",
                    "dataset_origin": "OpenSLR_41_Javanese_CC_BY_SA_4.0",
                    "split": sp,
                }
            )

    # 4. PyTorch NeuralMelTTS + Clear Indonesian Speech (07_tts_mudah_dipahami_umkm_sintetis)
    tts_man_p = Path("data/asr_research/tts_clear_trained_manifest.jsonl")
    tts_cand_dir = CANDIDATE_DIR / "07_tts_mudah_dipahami_umkm_sintetis"
    if tts_man_p.exists():
        tts_rows = [json.loads(ln) for ln in tts_man_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        for idx_t, r in enumerate(tts_rows):
            swf = Path(r["audio_filepath"])
            cw = tts_cand_dir / swf.name
            cw.parent.mkdir(parents=True, exist_ok=True)
            if swf.exists() and (not cw.exists() or swf.stat().st_mtime > cw.stat().st_mtime):
                shutil.copy2(swf, cw)
            if not cw.exists():
                continue
            seen_text_keys.add(_norm_text_key(r["text_ref"]))
            candidates.append(
                {
                    "id": r["id"],
                    "text": r["text_ref"],
                    "language": "id",
                    "speaker_id": r["speaker_id"],
                    "cand_path": cw,
                    "sub_context": "07_tts_mudah_dipahami_umkm_sintetis",
                    "sector": r["sector"],
                    "context": "tts_trained_atau_mudah_dipahami",
                    "source": "synthetic_tts",
                    "status_sintetis": r["jenis_tts"],
                    "dataset_origin": "NeuralMelTTS_&_Clear_Indonesian_TTS",
                    "split": "test" if idx_t % 4 == 3 else "train",
                }
            )

    return candidates


def run_qc_worker_and_promote(candidates: List[Dict]) -> Dict:
    """QC Worker checks format, RMS, clipping, DC offset, text, and SHA-256 uniqueness BEFORE promoting to audio_wav_qc/."""
    if FINAL_WAV_DIR.exists():
        shutil.rmtree(FINAL_WAV_DIR)
    FINAL_WAV_DIR.mkdir(parents=True, exist_ok=True)

    seen_file_sha = set()
    seen_pcm_sha = set()
    seen_text_sha = set()

    qc_rows: List[Dict] = []
    manifest_rows: List[Dict] = []

    for c in candidates:
        p: Path = c["cand_path"]
        reasons = []
        sr = ch = bits = 0
        dur = rms_dbfs = dc_off = clip_rate = 0.0
        file_sha = pcm_sha = ""
        text_sha = _norm_text_key(c["text"])

        if not p.exists() or p.stat().st_size < 1000:
            reasons.append("missing_or_tiny_file")
        else:
            raw_bytes = p.read_bytes()
            file_sha = hashlib.sha256(raw_bytes).hexdigest()
            with wave.open(str(p), "rb") as wf:
                ch = wf.getnchannels()
                sr = wf.getframerate()
                bits = wf.getsampwidth() * 8
            y, sr_sf = sf.read(str(p), dtype="float32")
            if y.ndim > 1:
                y = y.mean(axis=1)
            pcm_sha = hashlib.sha256(y.tobytes()).hexdigest()
            dur = len(y) / max(1, sr_sf)
            rms = float(np.sqrt(np.mean(y * y) + 1e-12))
            rms_dbfs = 20.0 * math.log10(max(1e-8, rms))
            dc_off = float(np.mean(y))
            clip_rate = float(np.mean(np.abs(y) >= 0.999))

            if sr != 16000 or ch != 1 or bits != 16:
                reasons.append(f"invalid_header_{sr}hz_{ch}ch_{bits}bit")
            if dur < 0.4 or dur > 30.0:
                reasons.append(f"duration_out_of_range_{dur:.2f}s")
            if rms_dbfs <= -55.0:
                reasons.append(f"too_quiet_{rms_dbfs:.1f}dBFS")
            if clip_rate >= 0.01:
                reasons.append(f"high_clipping_{clip_rate:.4f}")
            if abs(dc_off) >= 0.05:
                reasons.append(f"high_dc_offset_{dc_off:.4f}")
            if file_sha in seen_file_sha or pcm_sha in seen_pcm_sha:
                reasons.append("duplicate_audio_sha256")
            if text_sha in seen_text_sha:
                reasons.append("duplicate_text_hash")
            if not c["text"].strip():
                reasons.append("empty_transcript")

        passed = len(reasons) == 0
        final_rel = f"audio_wav_qc/{c['sub_context']}/{p.name}"
        if passed:
            seen_file_sha.add(file_sha)
            seen_pcm_sha.add(pcm_sha)
            seen_text_sha.add(text_sha)
            dst_final = Path(final_rel)
            dst_final.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst_final)

            manifest_rows.append(
                {
                    "id": c["id"],
                    "text": c["text"],
                    "language": c["language"],
                    "speaker_id": c["speaker_id"],
                    "audio_filepath": final_rel,
                    "sample_rate": sr,
                    "channels": ch,
                    "bit_depth": bits,
                    "duration": round(dur, 3),
                    "source": c["source"],
                    "split": c["split"],
                    "sector": c["sector"],
                    "context": c["context"],
                    "status_sintetis": c["status_sintetis"],
                    "denoise_applied": False,
                    "dataset_origin": c["dataset_origin"],
                    "sha256": file_sha,
                }
            )

        qc_rows.append(
            {
                "id": c["id"],
                "candidate_file": str(p).replace("\\", "/"),
                "promoted_filepath": final_rel if passed else "",
                "qc_status": "PASS" if passed else "REJECT",
                "reject_reasons": "|".join(reasons) if reasons else "none",
                "sample_rate": sr,
                "channels": ch,
                "bit_depth": bits,
                "duration_sec": round(dur, 3),
                "rms_dbfs": round(rms_dbfs, 2),
                "dc_offset": round(dc_off, 6),
                "clipping_rate": round(clip_rate, 6),
                "denoise_applied": False,
                "sha256": file_sha[:16],
            }
        )

    # Save manifest & QC report JSONL
    Path("data/asr_research").mkdir(parents=True, exist_ok=True)
    Path("data/asr_research/audio_unified_manifest.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in manifest_rows), encoding="utf-8"
    )
    Path("data/asr_research/qc_worker_audio_report.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in qc_rows), encoding="utf-8"
    )

    # Mathematical dataset distribution & storage calculation D = (fs * C * B * T) / 8
    total_dur = sum(r["duration"] for r in manifest_rows)
    total_storage_bytes = int((16000 * 1 * 16 * total_dur) / 8.0)
    n_tot = max(1, len(manifest_rows))
    src_counts = collections.Counter(r["source"] for r in manifest_rows)
    spk_counts = collections.Counter(r["speaker_id"] for r in manifest_rows)
    sec_counts = collections.Counter(r["sector"] for r in manifest_rows)
    sub_counts = collections.Counter(Path(r["audio_filepath"]).parent.name for r in manifest_rows)
    weights_by_source = {k: round(n_tot / (len(src_counts) * v), 4) for k, v in src_counts.items()}

    # Probe Cosmos 3 Nano & Nemotron Omni
    sample_wav = Path(manifest_rows[0]["audio_filepath"]) if manifest_rows else Path("none")
    nv_probe = probe_cosmos3_nano_and_omni(sample_wav)

    summary = {
        "total_candidates": len(candidates),
        "qc_passed_promoted": len(manifest_rows),
        "qc_rejected": len(candidates) - len(manifest_rows),
        "denoise_applied": False,
        "total_audio_duration_sec": round(total_dur, 2),
        "calculated_pcm_storage_D_bytes": total_storage_bytes,
        "calculated_pcm_storage_MB": round(total_storage_bytes / (1024 ** 2), 3),
        "P_source": {k: round(v / n_tot, 4) for k, v in src_counts.items()},
        "P_speaker_top5": {k: round(v / n_tot, 4) for k, v in spk_counts.most_common(5)},
        "counts_by_sector": dict(sec_counts),
        "counts_by_subfolder": dict(sub_counts),
        "weighted_training_wi_by_source": weights_by_source,
        "nvidia_probes": nv_probe,
    }
    Path("hasil/audio_qc_manifest_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    cands = collect_all_candidates()
    res = run_qc_worker_and_promote(cands)
    print(json.dumps(res, ensure_ascii=False, indent=2))
