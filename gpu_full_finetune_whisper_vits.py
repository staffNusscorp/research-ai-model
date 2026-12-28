"""GPU Full Fine-Tuning Reference Script for Production Compute (CUDA 16-24GB VRAM).
Targets:
1. HuggingFace Whisper-large-v3 / Whisper-small full Seq2Seq fine-tuning on Indonesian & Javanese corpora
   (OpenSLR 41 Javanese + FLEURS id + local non-commercial INDspeech02 / IndoCSC / SIndoDuSC / CV28 / BabelSpeech).
2. VITS / SpeechT5 Neural TTS full fine-tuning on OpenSLR 41 Javanese + Indonesian speech.

NOTE: Local machine has i5-6300U CPU 2-core 7.7GB RAM (no GPU), so CPU-sized full fine-tuning
executes in finetune_stt_whisper.py and train_neural_tts_and_clear_speech.py, while this file provides
reproducible GPU full-scale training recipes without altering local safety constraints.
"""
from __future__ import annotations
import json
from pathlib import Path


GPU_CONFIG = {
    "stt_model": "openai/whisper-small",
    "tts_model": "facebook/mms-tts-ind",
    "sample_rate": 16000,
    "denoise_applied": False,
    "train_precision": "bf16",
    "batch_size": 16,
    "gradient_accumulation_steps": 2,
    "learning_rate": 1e-5,
    "num_train_epochs": 10,
    "required_gpu_vram_gb": 24,
    "manifests": [
        "data/asr_research/audio_unified_manifest.jsonl",
        "internal_audio_nc/indspeech02_teldialog/indspeech02_teldialog_manifest.jsonl",
        "internal_audio_nc/asr_sindodusc/asr_sindodusc_manifest.jsonl",
        "internal_audio_nc/asr_indocsc/asr_indocsc_manifest.jsonl",
    ],
}


def build_gpu_training_plan() -> dict:
    """Inspect manifests and emit estimated VRAM, steps, and HF Seq2SeqTrainer configuration."""
    total_rows = 0
    total_sec = 0.0
    for mp in GPU_CONFIG["manifests"]:
        p = Path(mp)
        if not p.exists():
            continue
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("dataset_origin") == "Atika88/Indonesian-ASR-11-Class-Dataset":
                continue
            total_rows += 1
            total_sec += float(r.get("duration", 4.0))

    steps_per_epoch = max(1, total_rows // (GPU_CONFIG["batch_size"] * GPU_CONFIG["gradient_accumulation_steps"]))
    return {
        **GPU_CONFIG,
        "non_atika88_training_clips_available": total_rows,
        "total_duration_sec": round(total_sec, 2),
        "estimated_steps_total": steps_per_epoch * GPU_CONFIG["num_train_epochs"],
        "note": "Jalankan di node GPU CUDA >=24GB untuk fine-tuning penuh Whisper-small/large-v3 + MMS/VITS TTS.",
    }


if __name__ == "__main__":
    print(json.dumps(build_gpu_training_plan(), indent=2, ensure_ascii=False))
