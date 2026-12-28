"""Drop-in ingest & QC Worker script for gated Indonesian speech corpora:
1. BabelSpeech/40hours_Indonesian_Colloquial_ASR_Speech_Dataset (requires HF_TOKEN env var + accepted HF terms)
2. Mozilla Common Voice Scripted Speech 28.0 Indonesian (requires user-downloaded .tar.gz from Mozilla Data Collective)

Outputs stay strictly local under internal_audio_nc/ to honor HF gated & Mozilla ToS restrictions.
All WAV outputs are converted to 16kHz 16-bit mono PCM WITHOUT denoise and emitted with .json & .jsonl manifests.
"""
from __future__ import annotations
import argparse
import csv
import json
import os
import subprocess
import tarfile
from pathlib import Path


def _to_16k_wav(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(dst)],
        check=True,
    )


def ingest_common_voice_28(tar_path: Path, max_clips: int = 100) -> int:
    """Extract validated Indonesian clips from Common Voice 28.0 tarball locally (no voice cloning / no re-hosting)."""
    out_dir = Path("internal_audio_nc/common_voice_28_id")
    wav_dir = out_dir / "wav"
    tmp_dir = out_dir / "_tmp_mp3"
    wav_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    records = []
    with tarfile.open(tar_path, "r:gz") as tf:
        members = {m.name: m for m in tf.getmembers()}
        tsv_member = next((m for k, m in members.items() if k.endswith("/id/validated.tsv") or k.endswith("validated.tsv")), None)
        if not tsv_member:
            raise FileNotFoundError("validated.tsv not found in Common Voice 28.0 archive")
        tsv_text = tf.extractfile(tsv_member).read().decode("utf-8", "replace")
        reader = csv.DictReader(tsv_text.splitlines(), delimiter="\t")
        for row in reader:
            if len(records) >= max_clips:
                break
            clip_rel = row.get("path", "").strip()
            txt = (row.get("sentence") or "").strip()
            if not clip_rel or not txt:
                continue
            m = next((mm for k, mm in members.items() if k.endswith(f"/clips/{clip_rel}") or k.endswith(clip_rel)), None)
            if not m:
                continue
            tmp_mp3 = tmp_dir / Path(clip_rel).name
            tmp_mp3.write_bytes(tf.extractfile(m).read())
            dst_wav = wav_dir / f"{Path(clip_rel).stem}.wav"
            _to_16k_wav(tmp_mp3, dst_wav)
            tmp_mp3.unlink()
            records.append({
                "id": f"cv28_{Path(clip_rel).stem}",
                "text": txt,
                "language": "id",
                "speaker_id": f"cv28_{row.get('client_id', 'anon')[:12]}",
                "audio_filepath": str(dst_wav).replace("\\", "/"),
                "sample_rate": 16000,
                "channels": 1,
                "bit_depth": 16,
                "source": "recorded",
                "split": "train" if len(records) < int(max_clips * 0.7) else ("valid" if len(records) < int(max_clips * 0.85) else "test"),
                "denoise_applied": False,
                "license": "CC0-1.0 + Mozilla Data Collective ToS (Local Training Only; No Voice Cloning / Re-host)",
                "dataset_origin": "CommonVoice_28.0_Indonesian",
            })

    (out_dir / "cv28_id_manifest.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records), encoding="utf-8")
    (out_dir / "cv28_id_manifest.json").write_text(json.dumps({"total": len(records), "rows": records}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Common Voice 28.0 ingested locally: {len(records)} WAVs -> {out_dir}")
    return len(records)


def ingest_babelspeech_hf(max_clips: int = 100) -> int:
    """Ingest BabelSpeech Indonesian Colloquial once HF_TOKEN env var is set and terms accepted."""
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        raise RuntimeError("HF_TOKEN env var not set; accept terms on huggingface.co/datasets/BabelSpeech/40hours_Indonesian_Colloquial_ASR_Speech_Dataset first.")
    from datasets import load_dataset
    import soundfile as sf

    out_dir = Path("internal_audio_nc/babelspeech_id_colloquial")
    wav_dir = out_dir / "wav"
    wav_dir.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("BabelSpeech/40hours_Indonesian_Colloquial_ASR_Speech_Dataset", split="train", streaming=True, token=token)
    records = []
    for i, item in enumerate(ds):
        if i >= max_clips:
            break
        aud = item["audio"]
        raw_wav = wav_dir / f"raw_{i:04d}.wav"
        dst_wav = wav_dir / f"babelspeech_{i:04d}.wav"
        sf.write(str(raw_wav), aud["array"], aud["sampling_rate"])
        _to_16k_wav(raw_wav, dst_wav)
        raw_wav.unlink()
        records.append({
            "id": f"babelspeech_{i:04d}",
            "text": item.get("text") or item.get("transcription") or "",
            "language": "id",
            "speaker_id": str(item.get("speaker_id", f"babel_spk_{i:04d}")),
            "audio_filepath": str(dst_wav).replace("\\", "/"),
            "sample_rate": 16000,
            "channels": 1,
            "bit_depth": 16,
            "source": "recorded",
            "split": "train" if i < int(max_clips * 0.7) else ("valid" if i < int(max_clips * 0.85) else "test"),
            "denoise_applied": False,
            "license": "HF Gated Community Terms (Local Only)",
            "dataset_origin": "BabelSpeech_40h_Indonesian_Colloquial",
        })
    (out_dir / "babelspeech_manifest.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records), encoding="utf-8")
    (out_dir / "babelspeech_manifest.json").write_text(json.dumps({"total": len(records), "rows": records}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"BabelSpeech ingested locally: {len(records)} WAVs -> {out_dir}")
    return len(records)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv28-tar", type=Path, help="Path to user-downloaded cv-corpus-28.0-*-id.tar.gz from Mozilla Data Collective")
    ap.add_argument("--babelspeech", action="store_true", help="Ingest BabelSpeech if HF_TOKEN env var is set")
    ap.add_argument("--max-clips", type=int, default=100)
    args = ap.parse_args()
    if args.cv28_tar:
        ingest_common_voice_28(args.cv28_tar, args.max_clips)
    if args.babelspeech:
        ingest_babelspeech_hf(args.babelspeech and args.max_clips or 100)
    if not args.cv28_tar and not args.babelspeech:
        print("Ready: pass --cv28-tar <path> and/or --babelspeech (with HF_TOKEN env var).")
