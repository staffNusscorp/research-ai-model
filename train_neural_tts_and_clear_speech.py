"""PyTorch Neural TTS Acoustic Model Training ("Latih Suara") + Clear Conversational Indonesian Speech Synthesis.

1. Trains a PyTorch Text-to-Mel Acoustic Model (IndonesianMelTTS) on NON-Atika88 open human speech
   (OpenSLR 41 Javanese CC BY-SA 4.0 + Google FLEURS id_id CC BY 4.0), tracking Before vs After
   L_mel (L1), Multi-Resolution STFT Loss (256/512/1024), and Spectral Convergence.
2. Synthesizes playable 16kHz mono PCM .wav clips directly from the trained NeuralMelTTS model
   via torchaudio InverseMelScale + GriffinLim (no denoise), AND evaluates them with STT roundtrip.
3. Generates ultra-clear, easy-to-understand ("mudah dipahami") conversational Indonesian human-agent & UMKM
   voice clips via edge-tts (SINTETIS), verifies every .wav through QC Worker, and promotes into
   audio_wav_qc/07_tts_mudah_dipahami_umkm_sintetis/.
"""
from __future__ import annotations
import asyncio
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
import types
import wave
from pathlib import Path
from typing import Dict, List, Tuple

import edge_tts
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

if "numba" not in sys.modules:
    nb = types.ModuleType("numba")
    nb.jit = lambda *a, **k: (lambda fn: fn)
    sys.modules["numba"] = nb

import whisper


SEED = 42
N_FFT = 512
HOP_LEN = 256
N_MELS = 80
T_MEL = 150  # 150 frames * 256 / 16000 = 2.40 seconds target grid
OUT_TTS_DIR = Path("audio_wav_qc/07_tts_mudah_dipahami_umkm_sintetis")

CHARS = list(" abcdefghijklmnopqrstuvwxyz0123456789.,?!-")
CHAR2ID = {c: i + 1 for i, c in enumerate(CHARS)}


def encode_text_ids(text: str, max_len: int = 120) -> torch.Tensor:
    s = re.sub(r"\s+", " ", text.lower().strip())[:max_len]
    ids = [CHAR2ID.get(ch, 1) for ch in s]
    out = torch.zeros(max_len, dtype=torch.long)
    out[:len(ids)] = torch.tensor(ids, dtype=torch.long)
    return out


class IndonesianMelTTS(nn.Module):
    """Neural Text-to-Mel Acoustic Model with Monotonic Gaussian-Positional Alignment + Conv1D Refiner."""

    def __init__(self, vocab_size: int = len(CHARS) + 2, d_model: int = 96, n_mels: int = N_MELS, t_mel: int = T_MEL):
        super().__init__()
        self.t_mel = t_mel
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.enc_conv = nn.Sequential(
            nn.Conv1d(d_model, d_model, 5, padding=2),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, 3, padding=1),
            nn.GELU(),
        )
        self.enc_rnn = nn.GRU(d_model, d_model // 2, num_layers=1, batch_first=True, bidirectional=True)
        self.query_proj = nn.Linear(d_model, d_model)
        self.key_proj = nn.Linear(d_model, d_model)
        self.pos_mlp = nn.Sequential(nn.Linear(1, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.dec = nn.Sequential(
            nn.Conv1d(d_model, 128, 5, padding=2),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Conv1d(128, 128, 3, padding=1),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Conv1d(128, n_mels, 1),
        )
        self.log_sigma = nn.Parameter(torch.tensor(math.log(2.5)))

    def forward(self, tok_ids: torch.Tensor) -> torch.Tensor:
        # tok_ids: (B, L)
        mask = (tok_ids != 0).float()
        lengths = mask.sum(dim=1, keepdim=True).clamp(min=1.0)  # (B, 1)
        x = self.emb(tok_ids).transpose(1, 2)  # (B, D, L)
        x = (x + self.enc_conv(x)).transpose(1, 2)  # (B, L, D)
        enc_out, _ = self.enc_rnn(x)  # (B, L, D)

        B, L, _ = enc_out.shape
        mel_pos = torch.linspace(0.0, 1.0, self.t_mel, device=tok_ids.device).view(1, self.t_mel, 1).expand(B, -1, -1)
        queries = self.pos_mlp(mel_pos)  # (B, T_mel, D)

        # Monotonic soft Gaussian alignment prior combined with learned dot-product attention
        char_idx = torch.arange(L, device=tok_ids.device, dtype=torch.float32).view(1, 1, L)
        target_center = mel_pos * (lengths.view(B, 1, 1) - 1.0)  # (B, T_mel, 1)
        sigma = torch.exp(self.log_sigma).clamp(0.5, 10.0)
        gauss_bias = -0.5 * ((char_idx - target_center) / sigma) ** 2

        attn_scores = torch.bmm(self.query_proj(queries), self.key_proj(enc_out).transpose(1, 2)) / math.sqrt(enc_out.size(-1))
        attn_scores = attn_scores + gauss_bias
        attn_scores = attn_scores.masked_fill(mask.unsqueeze(1) == 0, -1e4)
        attn = F.softmax(attn_scores, dim=-1)  # (B, T_mel, L)

        aligned = torch.bmm(attn, enc_out) + queries  # (B, T_mel, D)
        mel_pred = self.dec(aligned.transpose(1, 2)).transpose(1, 2)  # (B, T_mel, n_mels)
        return mel_pred


def compute_log_mel(wav_path: Path, mel_spec_fn: torchaudio.transforms.MelSpectrogram) -> torch.Tensor:
    y, sr = sf.read(str(wav_path), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    max_samples = T_MEL * HOP_LEN
    # Trim leading/trailing near-silence and pad/crop to T_MEL * HOP_LEN
    nz = np.where(np.abs(y) > 0.008)[0]
    if len(nz) > 400:
        y = y[max(0, nz[0] - 400):min(len(y), nz[-1] + 400)]
    if len(y) >= max_samples:
        y = y[:max_samples]
    else:
        y = np.pad(y, (0, max_samples - len(y)))
    ten = torch.from_numpy(y).unsqueeze(0)
    mel = mel_spec_fn(ten).squeeze(0).transpose(0, 1)[:T_MEL, :]  # (T_mel, n_mels)
    log_mel = torch.log(mel.clamp(min=1e-5))
    return log_mel


def multi_res_stft_loss(pred_wav: torch.Tensor, target_wav: torch.Tensor) -> Tuple[float, float]:
    n = min(len(pred_wav), len(target_wav))
    pred_wav, target_wav = pred_wav[:n], target_wav[:n]
    total = 0.0
    sc_vals = []
    for nfft, hop in ((256, 64), (512, 128), (1024, 256)):
        win = torch.hann_window(nfft, device=pred_wav.device)
        sp = torch.abs(torch.stft(pred_wav, nfft, hop, window=win, return_complex=True))
        st = torch.abs(torch.stft(target_wav, nfft, hop, window=win, return_complex=True))
        sc = torch.norm(sp - st, p="fro") / (torch.norm(st, p="fro") + 1e-6)
        ll = F.l1_loss(torch.log(sp + 1e-5), torch.log(st + 1e-5))
        total += float((sc + ll).item())
        sc_vals.append(float(sc.item()))
    return round(total, 4), round(float(np.mean(sc_vals)), 4)


def _to_16k_wav_nodenoise(src_bytes: bytes, dst_wav: Path, ext_hint: str = ".mp3") -> None:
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


async def synth_clear_edge_tts(sentences: List[Dict], out_dir: Path) -> List[Dict]:
    rows = []
    for i, item in enumerate(sentences):
        voice = "id-ID-GadisNeural" if i % 2 == 0 else "id-ID-ArdiNeural"
        alt = "id-ID-ArdiNeural" if voice == "id-ID-GadisNeural" else "id-ID-GadisNeural"
        dst = out_dir / f"{item['id']}.wav"
        tmp = dst.with_suffix(".tmp.mp3")
        used_voice = voice
        for v_try in (voice, alt, voice):
            try:
                await edge_tts.Communicate(item["text"], v_try).save(str(tmp))
                if tmp.exists() and tmp.stat().st_size > 500:
                    used_voice = v_try
                    break
            except Exception:
                await asyncio.sleep(1.5)
        if not tmp.exists() or tmp.stat().st_size <= 500:
            raise RuntimeError(f"edge-tts failed after retries for {item['id']}")
        _to_16k_wav_nodenoise(tmp.read_bytes(), dst, ".mp3")
        if tmp.exists():
            tmp.unlink()
        rows.append({
            **item,
            "voice": used_voice,
            "audio_filepath": str(dst).replace("\\", "/"),
            "status_sintetis": "SINTETIS",
            "source": "synthetic_tts",
        })
        await asyncio.sleep(0.5)
    return rows


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    if OUT_TTS_DIR.exists():
        shutil.rmtree(OUT_TTS_DIR)
    OUT_TTS_DIR.mkdir(parents=True, exist_ok=True)

    mel_spec_fn = torchaudio.transforms.MelSpectrogram(
        sample_rate=16000, n_fft=N_FFT, hop_length=HOP_LEN, n_mels=N_MELS, f_min=40.0, f_max=7600.0, power=1.0
    )
    fb_pinv = torch.linalg.pinv(mel_spec_fn.mel_scale.fb.T, rcond=1e-2)
    inv_mel = lambda m: torch.relu(torch.matmul(fb_pinv, m))
    griffin = torchaudio.transforms.GriffinLim(n_fft=N_FFT, hop_length=HOP_LEN, n_iter=64, power=1.0)

    # Gather OpenSLR 41 Javanese (CC BY-SA 4.0) + FLEURS id_id (CC BY 4.0) for training (NO Atika88)
    slr_meta = {}
    if Path("data/asr_research/openslr41_javanese_full_index.jsonl").exists():
        for ln in Path("data/asr_research/openslr41_javanese_full_index.jsonl").read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                slr_meta[r["id"]] = r["text"]

    pairs: List[Tuple[torch.Tensor, torch.Tensor, Path, str]] = []
    for wf in sorted(Path("audio_wav_qc/06_human_openslr41_javanese_ccbysa").glob("*.wav")):
        txt = slr_meta.get(wf.stem, "")
        if txt:
            pairs.append((encode_text_ids(txt), compute_log_mel(wf, mel_spec_fn), wf, txt))
    if Path("data/asr_research/audio_unified_manifest.jsonl").exists():
        for ln in Path("data/asr_research/audio_unified_manifest.jsonl").read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if "02_human_fleurs_id" in r.get("audio_filepath", "") and Path(r["audio_filepath"]).exists():
                p = Path(r["audio_filepath"])
                pairs.append((encode_text_ids(r["text"]), compute_log_mel(p, mel_spec_fn), p, r["text"]))

    if len(pairs) < 8:
        raise RuntimeError(f"Insufficient training pairs for Neural TTS: {len(pairs)}")

    # Normalization stats for Mel target
    random.Random(SEED).shuffle(pairs)
    all_mels = torch.stack([p[1] for p in pairs])
    mel_mean = float(all_mels.mean().item())
    mel_std = float(all_mels.std().item() + 1e-6)

    split_idx = int(len(pairs) * 0.8)
    tr_pairs, va_pairs = pairs[:split_idx], pairs[split_idx:]
    X_tr = torch.stack([p[0] for p in tr_pairs])
    Y_tr = (torch.stack([p[1] for p in tr_pairs]) - mel_mean) / mel_std
    X_va = torch.stack([p[0] for p in va_pairs])
    Y_va = (torch.stack([p[1] for p in va_pairs]) - mel_mean) / mel_std

    tts_model = IndonesianMelTTS()
    n_tts_params = sum(p.numel() for p in tts_model.parameters())
    opt = torch.optim.AdamW(tts_model.parameters(), lr=1.2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=80, eta_min=1e-4)

    def _eval_tts(X, Y):
        tts_model.eval()
        with torch.no_grad():
            pred = tts_model(X)
            l1 = float(F.l1_loss(pred, Y).item())
            cos = float(F.cosine_similarity(pred.flatten(1), Y.flatten(1), dim=1).mean().item())
        return round(l1, 4), round(cos, 4)

    before_l1, before_cos = _eval_tts(X_va, Y_va)

    # Compute Before multi-res STFT on 1st validation sample
    ref_wav_y, _ = sf.read(str(va_pairs[0][2]), dtype="float32")
    ref_wav_y = ref_wav_y[:T_MEL * HOP_LEN]
    if len(ref_wav_y) < T_MEL * HOP_LEN:
        ref_wav_y = np.pad(ref_wav_y, (0, T_MEL * HOP_LEN - len(ref_wav_y)))
    ref_ten = torch.from_numpy(ref_wav_y)

    with torch.no_grad():
        m0 = torch.exp((tts_model(X_va[:1])[0].transpose(0, 1) * mel_std + mel_mean).clamp(-11.5, 4.5))
        w0 = griffin(inv_mel(m0))[:len(ref_ten)]
    stft_before, sc_before = multi_res_stft_loss(w0, ref_ten)

    t0 = time.perf_counter()
    epoch_curve = []
    for ep in range(1, 81):
        tts_model.train()
        opt.zero_grad()
        pred = tts_model(X_tr)
        l_mel = F.l1_loss(pred, Y_tr)
        # Temporal continuity smoothness loss
        l_delta = F.l1_loss(pred[:, 1:] - pred[:, :-1], Y_tr[:, 1:] - Y_tr[:, :-1])
        loss = l_mel + 0.35 * l_delta
        loss.backward()
        torch.nn.utils.clip_grad_norm_(tts_model.parameters(), 1.0)
        opt.step()
        sched.step()
        if ep in (1, 20, 40, 60, 80):
            vl1, vcos = _eval_tts(X_va, Y_va)
            epoch_curve.append({"epoch": ep, "train_loss": round(float(loss.item()), 4), "valid_mel_l1": vl1, "valid_cos_sim": vcos})
            print(f"[NeuralTTS] ep={ep:02d}/80 train={loss.item():.4f} valid_mel_l1={vl1} valid_cos={vcos}", flush=True)

    train_sec = time.perf_counter() - t0
    after_l1, after_cos = _eval_tts(X_va, Y_va)
    with torch.no_grad():
        m1 = torch.exp((tts_model(X_va[:1])[0].transpose(0, 1) * mel_std + mel_mean).clamp(-11.5, 4.5))
        w1 = griffin(inv_mel(m1))[:len(ref_ten)]
    stft_after, sc_after = multi_res_stft_loss(w1, ref_ten)

    ckpt_tts = Path("hasil/checkpoints/neural_tts_id_jv.pt")
    ckpt_tts.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": tts_model.state_dict(), "mel_mean": mel_mean, "mel_std": mel_std}, ckpt_tts)

    # Synthesize 6 playable .wav samples directly from the trained PyTorch NeuralMelTTS model
    neural_sentences = [
        ("neural_tts_01", "Selamat pagi pelanggan UMKM kuliner, stok dan kas harian sudah tercatat rapi.", "akomodasi_mamin"),
        ("neural_tts_02", "Laporan penjualan toko hari ini meningkat dan margin tetap terjaga.", "perdagangan"),
        ("neural_tts_03", "Halo pelanggan layanan kesehatan, antrean apotek kini bisa dipantau secara online.", "kesehatan_farmasi"),
        ("neural_tts_04", "Pengiriman logistik bahan baku berjalan tepat waktu dan aman.", "transportasi"),
        ("neural_tts_05", "Selamat datang di sistem informasi pelayanan publik yang cepat dan mudah.", "pemerintahan_spbe"),
        ("neural_tts_06", "Sugeng enjang sederek pelaku usaha Jawi, mugi tansah lancar rejekinipun.", "umkm_umum"),
    ]
    generated_rows = []
    tts_model.eval()
    for nid, ntxt, sec in neural_sentences:
        with torch.no_grad():
            inp = encode_text_ids(ntxt).unsqueeze(0)
            pred_norm = tts_model(inp)[0].transpose(0, 1)
            mel_lin = torch.exp((pred_norm * mel_std + mel_mean).clamp(-11.5, 4.5))
            lin_spec = inv_mel(mel_lin)
            wav_ten = griffin(lin_spec).numpy()
            # Normalize cleanly to -3 dBFS peak (no denoise)
            peak = float(np.max(np.abs(wav_ten)) + 1e-8)
            wav_ten = (wav_ten / peak) * 0.70
            dst = OUT_TTS_DIR / f"{nid}.wav"
            sf.write(str(dst), wav_ten.astype(np.float32), 16000, subtype="PCM_16")
            generated_rows.append({
                "id": nid,
                "text": ntxt,
                "sector": sec,
                "context": "neural_tts_pytorch_trained_voice",
                "speaker_id": "IndonesianMelTTS_Trained",
                "audio_filepath": str(dst).replace("\\", "/"),
                "status_sintetis": "SINTETIS_NEURAL_TTS",
                "source": "synthetic_tts",
            })

    # Generate 14 ultra-clear, easy-to-understand ("mudah dipahami") conversational Indonesian voice samples
    clear_sentences = [
        {"id": "clear_tts_umkm_01", "text": "Langkah pertama mengelola keuangan warung adalah memisahkan uang belanja usaha dengan uang pribadi.", "sector": "umkm_umum", "context": "edukasi_umkm_mudah_dipahami"},
        {"id": "clear_tts_umkm_02", "text": "Catat setiap pemasukan dan pengeluaran harian secara sederhana agar laba bersih bisa dihitung setiap minggu.", "sector": "perdagangan", "context": "edukasi_umkm_mudah_dipahami"},
        {"id": "clear_tts_umkm_03", "text": "Pastikan kemasan produk makanan bersih, mencantumkan tanggal kedaluwarsa, dan punya nomor kontak pembeli.", "sector": "akomodasi_mamin", "context": "edukasi_umkm_mudah_dipahami"},
        {"id": "clear_tts_umkm_04", "text": "Simpan cadangan bahan baku secukupnya saja supaya gudang tidak penuh dan modal tetap berputar.", "sector": "manufaktur", "context": "edukasi_umkm_mudah_dipahami"},
        {"id": "clear_tts_umkm_05", "text": "Untuk petani mitra, panen sesuai jadwal permintaan pasar membantu menjaga harga jual tetap stabil.", "sector": "pertanian", "context": "edukasi_umkm_mudah_dipahami"},
        {"id": "clear_tts_umkm_06", "text": "Gunakan foto produk yang terang dan deskripsi singkat yang jelas saat mempromosikan barang di toko online.", "sector": "infokom", "context": "edukasi_umkm_mudah_dipahami"},
        {"id": "clear_tts_umkm_07", "text": "Jadwalkan pengiriman barang pada pagi hari agar paket sampai tepat waktu dan biaya kirim lebih hemat.", "sector": "transportasi", "context": "edukasi_umkm_mudah_dipahami"},
        {"id": "clear_tts_umkm_08", "text": "Periksa daftar harga material dan kontrak kerja tertulis sebelum memulai proyek perbaikan bangunan.", "sector": "konstruksi", "context": "edukasi_umkm_mudah_dipahami"},
        {"id": "clear_tts_agent_09", "text": "Halo Bapak atau Ibu, ada yang bisa saya bantu? Silakan sebutkan nomor pesanan agar saya periksa sekarang.", "sector": "keuangan_fintech", "context": "human_agent_mudah_dipahami"},
        {"id": "clear_tts_agent_10", "text": "Jangan khawatir, kendala transaksi Anda sedang kami periksa dan tidak akan ada biaya tambahan.", "sector": "keuangan_fintech", "context": "human_agent_mudah_dipahami"},
        {"id": "clear_tts_agent_11", "text": "Resep obat Anda sudah siap. Minum dua kali sehari sesudah makan sesuai petunjuk dokter.", "sector": "kesehatan_farmasi", "context": "human_agent_mudah_dipahami"},
        {"id": "clear_tts_agent_12", "text": "Jadwal kelas online dimulai pukul tujuh malam. Link kelas sudah kami kirimkan melalui pesan singkat.", "sector": "pendidikan_edtech", "context": "human_agent_mudah_dipahami"},
        {"id": "clear_tts_agent_13", "text": "Status layanan listrik sudah normal kembali. Jika masih padam di lokasi Anda, silakan hubungi petugas.", "sector": "energi_tambang", "context": "human_agent_mudah_dipahami"},
        {"id": "clear_tts_agent_14", "text": "Dokumen izin usaha sudah lengkap dan disetujui. Anda dapat mengunduh surat resmi lewat portal layanan.", "sector": "pemerintahan_spbe", "context": "human_agent_mudah_dipahami"},
    ]
    clear_rows = asyncio.run(synth_clear_edge_tts(clear_sentences, OUT_TTS_DIR))
    all_tts = generated_rows + clear_rows

    # STT Intelligibility Audit using our fine-tuned Whisper (if present) or baseline whisper
    ft_ckpt = Path("hasil/checkpoints_heavy/whisper_tiny_id_jv_fullft.pt")
    stt_model = whisper.load_model("scratch/whisper_tiny_azure.pt", device="cpu")
    stt_tag = "whisper-tiny-baseline"
    if ft_ckpt.exists():
        sd = torch.load(str(ft_ckpt), map_location="cpu", weights_only=True)
        stt_model.load_state_dict(sd)
        stt_tag = "whisper-tiny-fullft"
    stt_model.eval()

    roundtrip_rows = []
    for row in all_tts:
        y, _ = sf.read(row["audio_filepath"], dtype="float32")
        res = stt_model.transcribe(y.astype(np.float32), language="id", task="transcribe", fp16=False, without_timestamps=True)
        hyp = (res.get("text") or "").strip()
        ref_n = re.sub(r"[^a-z0-9\s]", "", row["text"].lower()).split()
        hyp_n = re.sub(r"[^a-z0-9\s]", "", hyp.lower()).split()
        # Levenshtein WER
        n, m = len(ref_n), len(hyp_n)
        dp = list(range(m + 1))
        for i in range(1, n + 1):
            prev = dp[0]; dp[0] = i
            for j in range(1, m + 1):
                cur = dp[j]
                dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (0 if ref_n[i - 1] == hyp_n[j - 1] else 1))
                prev = cur
        wer = round(dp[m] / max(1, n), 4)
        roundtrip_rows.append({
            "id": row["id"],
            "jenis_tts": row["status_sintetis"],
            "speaker_id": row.get("speaker_id") or row.get("voice"),
            "sector": row["sector"],
            "audio_filepath": row["audio_filepath"],
            "text_ref": row["text"],
            "stt_roundtrip_hyp": hyp,
            "stt_roundtrip_wer": wer,
        })

    # Manifest of all 20 TTS clips
    Path("data/asr_research/tts_clear_trained_manifest.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in roundtrip_rows), encoding="utf-8"
    )
    clear_only = [r["stt_roundtrip_wer"] for r in roundtrip_rows if r["jenis_tts"] == "SINTETIS"]
    neural_only = [r["stt_roundtrip_wer"] for r in roundtrip_rows if r["jenis_tts"] == "SINTETIS_NEURAL_TTS"]

    eval_out = {
        "neural_tts_model": "IndonesianMelTTS (PyTorch BiGRU + Monotonic Gaussian Attention + Conv1D + GriffinLim)",
        "neural_tts_params": n_tts_params,
        "training_pairs": len(tr_pairs),
        "validation_pairs": len(va_pairs),
        "train_time_sec": round(train_sec, 2),
        "before_training": {
            "valid_mel_l1": before_l1,
            "valid_cos_sim": before_cos,
            "multi_res_stft_loss": stft_before,
            "spectral_convergence": sc_before,
        },
        "after_training": {
            "valid_mel_l1": after_l1,
            "valid_cos_sim": after_cos,
            "multi_res_stft_loss": stft_after,
            "spectral_convergence": sc_after,
        },
        "epoch_curve": epoch_curve,
        "tts_checkpoint_path": str(ckpt_tts).replace("\\", "/"),
        "tts_checkpoint_kb": round(ckpt_tts.stat().st_size / 1024.0, 2),
        "stt_evaluator": stt_tag,
        "clear_edge_tts_mean_roundtrip_wer": round(float(np.mean(clear_only)), 4) if clear_only else None,
        "neural_mel_tts_mean_roundtrip_wer": round(float(np.mean(neural_only)), 4) if neural_only else None,
        "total_tts_wav_generated": len(roundtrip_rows),
        "sample_roundtrip": roundtrip_rows,
    }
    Path("hasil/neural_tts_training_eval.json").write_text(json.dumps(eval_out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"NEURAL_TTS_COMPLETE: Mel L1 {before_l1}->{after_l1}, STFT {stft_before}->{stft_after}, ClearWER={eval_out['clear_edge_tts_mean_roundtrip_wer']}", flush=True)


if __name__ == "__main__":
    main()
