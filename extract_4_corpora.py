"""License-safe multi-corpus extractor & QC Gate for Indonesian/Javanese ASR/TTS (NON-Atika88).

Sources & Licenses handled strictly per governance rules:
1. OpenSLR 41 Javanese (CC BY-SA 4.0) -> PUBLIC: full JSON/JSONL index + 40 multi-speaker WAVs -> audio_wav_qc/06_human_openslr41_javanese_ccbysa/
2. INDspeech02 TELDIALOG (CC BY-NC-SA 4.0) -> LOCAL ONLY: internal_audio_nc/indspeech02_teldialog/
3. ASR-SIndoDuSC (MagicData Non-Commercial / No Redistribution) -> LOCAL ONLY: internal_audio_nc/asr_sindodusc/
4. ASR-IndoCSC (MagicData Non-Commercial / No Redistribution) -> LOCAL ONLY: internal_audio_nc/asr_indocsc/
5. BabelSpeech Indonesian Colloquial -> GATED HTTP 401 recorded honestly (handled via ingest_gated_corpora.py)
6. Common Voice Indonesian 28.0 -> MDC LOGIN/TOS HTTP 401 recorded honestly (handled via ingest_gated_corpora.py)

All WAVs strictly standardized to 16kHz, 16-bit, mono PCM WITHOUT denoise (denoise_applied=False).
"""
from __future__ import annotations
import csv
import hashlib
import io
import json
import math
import os
import re
import shutil
import struct
import subprocess
import urllib.error
import urllib.request
import wave
import zipfile
import zlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf


SLR41_FEMALE_URL = "https://openslr.elda.org/resources/41/jv_id_female.zip"
SLR41_MALE_URL = "https://openslr.elda.org/resources/41/jv_id_male.zip"
INDOCSC_URL = "https://freedata.oss-cn-beijing.aliyuncs.com/magichub/Indonesian_Conversational_Speech_Corpus.zip"
SINDODUSC_URL = "https://freedata.oss-cn-beijing.aliyuncs.com/magichub/Indonesian_Scripted_Speech_Corpus_Daily_Use_Sentence.zip"
TELDIALOG_GH_API = "https://api.github.com/repos/s-sakti/data_indsp_teldialog_svcsr/contents"
TELDIALOG_RAW = "https://raw.githubusercontent.com/s-sakti/data_indsp_teldialog_svcsr/main"

PUBLIC_SLR41_DIR = Path("audio_wav_qc/06_human_openslr41_javanese_ccbysa")
INTERNAL_ROOT = Path("internal_audio_nc")


class HttpRangeFile(io.RawIOBase):
    """Seekable HTTP Range stream for inspecting and slicing remote ZIP archives without full download."""

    def __init__(self, url: str):
        self.url = url
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "NussCorpResearch/1.0"})
        with urllib.request.urlopen(req, timeout=30) as r:
            self.length = int(r.headers["Content-Length"])
        self.pos = 0
        self.bytes_fetched = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.length + offset
        self.pos = max(0, min(self.pos, self.length))
        return self.pos

    def read(self, size: int = -1) -> bytes:
        if self.pos >= self.length:
            return b""
        end = self.length - 1 if (size is None or size < 0) else min(self.length - 1, self.pos + size - 1)
        if end < self.pos:
            return b""
        req = urllib.request.Request(
            self.url,
            headers={"User-Agent": "NussCorpResearch/1.0", "Range": f"bytes={self.pos}-{end}"},
        )
        with urllib.request.urlopen(req, timeout=45) as r:
            data = r.read()
        self.pos += len(data)
        self.bytes_fetched += len(data)
        return data

    def readinto(self, b) -> int:
        data = self.read(len(b))
        n = len(data)
        b[:n] = data
        return n


def open_range_zip(url: str) -> Tuple[zipfile.ZipFile, HttpRangeFile]:
    rf = HttpRangeFile(url)
    return zipfile.ZipFile(rf, "r"), rf


def _http_get_range(url: str, start: int, end_inclusive: int) -> bytes:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "NussCorpResearch/1.0", "Range": f"bytes={start}-{end_inclusive}"},
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def fast_zip_read(url: str, total_len: int, info: zipfile.ZipInfo) -> bytes:
    """Fetch a single ZIP member in 1 HTTP Range roundtrip without ZipFile seek overhead."""
    end_pos = min(total_len - 1, info.header_offset + 512 + info.compress_size)
    chunk = _http_get_range(url, info.header_offset, end_pos)
    if chunk[:4] != b"PK\x03\x04":
        raise ValueError(f"Bad local header signature for {info.filename}")
    fn_len, ex_len = struct.unpack("<HH", chunk[26:30])
    data_start = 30 + fn_len + ex_len
    comp = chunk[data_start:data_start + info.compress_size]
    if info.compress_type == zipfile.ZIP_STORED:
        return comp
    if info.compress_type == zipfile.ZIP_DEFLATED:
        return zlib.decompress(comp, -zlib.MAX_WBITS)
    raise ValueError(f"Unsupported compress_type {info.compress_type}")


def fast_zip_read_prefix(url: str, total_len: int, info: zipfile.ZipInfo, max_compressed_bytes: int = 3_500_000) -> bytes:
    """Fetch and inflate only the prefix of a large deflated ZIP member in 1 HTTP Range request."""
    end_pos = min(total_len - 1, info.header_offset + 512 + min(info.compress_size, max_compressed_bytes))
    chunk = _http_get_range(url, info.header_offset, end_pos)
    if chunk[:4] != b"PK\x03\x04":
        raise ValueError(f"Bad local header signature for {info.filename}")
    fn_len, ex_len = struct.unpack("<HH", chunk[26:30])
    data_start = 30 + fn_len + ex_len
    comp = chunk[data_start:]
    if info.compress_type == zipfile.ZIP_STORED:
        return comp
    decomp = zlib.decompressobj(-zlib.MAX_WBITS)
    return decomp.decompress(comp)


def _http_get_bytes(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "NussCorpResearch/1.0"})
    with urllib.request.urlopen(req, timeout=45) as r:
        return r.read()


def _to_16k_mono_pcm_nodenoise(src_bytes: bytes, dst_wav: Path, ext_hint: str = ".wav") -> None:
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


def _qc_audio(wav_path: Path, text: str, seen_sha: set, seen_txt: set) -> Tuple[bool, str, Dict]:
    if not wav_path.exists() or wav_path.stat().st_size < 1000:
        return False, "missing_or_tiny", {}
    if not text.strip():
        return False, "empty_text", {}
    txt_key = hashlib.md5(re.sub(r"\W+", "", text.lower()).encode()).hexdigest()
    if txt_key in seen_txt:
        return False, "duplicate_text_hash", {}

    raw = wav_path.read_bytes()
    fsha = hashlib.sha256(raw).hexdigest()
    if fsha in seen_sha:
        return False, "duplicate_audio_sha256", {}

    with wave.open(str(wav_path), "rb") as wf:
        ch = wf.getnchannels()
        sr = wf.getframerate()
        bits = wf.getsampwidth() * 8
    y, sr_sf = sf.read(str(wav_path), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    dur = len(y) / max(1, sr_sf)
    rms = float(np.sqrt(np.mean(y * y) + 1e-12))
    rms_dbfs = 20.0 * math.log10(max(1e-8, rms))
    dc_off = float(np.mean(y))
    clip_rate = float(np.mean(np.abs(y) >= 0.999))

    reasons = []
    if sr != 16000 or ch != 1 or bits != 16:
        reasons.append(f"invalid_header_{sr}_{ch}_{bits}")
    if dur < 0.4 or dur > 25.0:
        reasons.append(f"duration_out_of_range_{dur:.2f}")
    if rms_dbfs <= -55.0:
        reasons.append(f"too_quiet_{rms_dbfs:.1f}")
    if clip_rate >= 0.01:
        reasons.append(f"high_clipping_{clip_rate:.4f}")
    if abs(dc_off) >= 0.05:
        reasons.append(f"high_dc_{dc_off:.4f}")

    if reasons:
        return False, "|".join(reasons), {}

    seen_sha.add(fsha)
    seen_txt.add(txt_key)
    return True, "none", {
        "sample_rate": sr,
        "channels": ch,
        "bit_depth": bits,
        "duration": round(dur, 3),
        "rms_dbfs": round(rms_dbfs, 2),
        "dc_offset": round(dc_off, 6),
        "clipping_rate": round(clip_rate, 6),
        "sha256": fsha,
        "denoise_applied": False,
    }


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip())


def extract_openslr41(seen_sha: set, seen_txt: set, target_per_gender: int = 20) -> Dict:
    """OpenSLR 41 Javanese (CC BY-SA 4.0) - PUBLIC FULL INDEX + 40 multi-speaker WAVs."""
    PUBLIC_SLR41_DIR.mkdir(parents=True, exist_ok=True)
    full_index: List[Dict] = []
    audio_rows: List[Dict] = []

    for gender, url, prefix in [
        ("F", SLR41_FEMALE_URL, "jv_id_female"),
        ("M", SLR41_MALE_URL, "jv_id_male"),
    ]:
        zf, rf = open_range_zip(url)
        with zf:
            tsv_bytes = fast_zip_read(url, rf.length, zf.getinfo(f"{prefix}/line_index.tsv")).decode("utf-8", "replace")
            wav_set = {n for n in zf.namelist() if n.endswith(".wav")}
            by_spk: Dict[str, List[Tuple[str, str]]] = {}
            for ln in tsv_bytes.splitlines():
                parts = ln.split("\t")
                if len(parts) < 2:
                    continue
                utt_id, text = parts[0].strip(), _norm_text(parts[-1])
                spk = "_".join(utt_id.split("_")[:2])
                wpath = f"{prefix}/wavs/{utt_id}.wav"
                full_index.append({
                    "id": utt_id,
                    "speaker_id": spk,
                    "gender": gender,
                    "language": "jv",
                    "text": text,
                    "archive_wav_path": wpath,
                    "license": "CC BY-SA 4.0",
                    "dataset_origin": "OpenSLR_41_Javanese",
                })
                if wpath in wav_set and 15 <= len(text) <= 130:
                    by_spk.setdefault(spk, []).append((utt_id, text))

            # Pick diverse speakers round-robin for balanced coverage
            spks = sorted(by_spk.keys())
            picked = []
            idx = 0
            while len(picked) < target_per_gender + 8 and spks:
                spk = spks[idx % len(spks)]
                if by_spk[spk]:
                    picked.append((spk, by_spk[spk].pop(0)))
                else:
                    spks.remove(spk)
                    continue
                idx += 1

            ok_cnt = 0
            for utt_idx, (spk, (utt_id, text)) in enumerate(picked):
                if ok_cnt >= target_per_gender:
                    break
                dst = PUBLIC_SLR41_DIR / f"{utt_id}.wav"
                wbytes = fast_zip_read(url, rf.length, zf.getinfo(f"{prefix}/wavs/{utt_id}.wav"))
                _to_16k_mono_pcm_nodenoise(wbytes, dst, ".wav")
                passed, reason, qc = _qc_audio(dst, text, seen_sha, seen_txt)
                if not passed:
                    if dst.exists():
                        dst.unlink()
                    continue
                split = "train" if ok_cnt < 14 else ("valid" if ok_cnt < 17 else "test")
                audio_rows.append({
                    "id": utt_id,
                    "text": text,
                    "language": "jv",
                    "speaker_id": spk,
                    "gender": gender,
                    "audio_filepath": str(dst).replace("\\", "/"),
                    "source": "recorded",
                    "split": split,
                    "sector": "umkm_umum",
                    "context": f"javanese_human_{gender}",
                    "status_sintetis": "MANUSIA_ASLI",
                    "license": "CC BY-SA 4.0",
                    "dataset_origin": "OpenSLR_41_Javanese",
                    **qc,
                })
                ok_cnt += 1
                if ok_cnt % 10 == 0:
                    print(f"  [OpenSLR 41 {gender}] {ok_cnt}/{target_per_gender} WAVs extracted", flush=True)

    # Save full public index JSONL + JSON
    Path("data/asr_research").mkdir(parents=True, exist_ok=True)
    Path("data/asr_research/openslr41_javanese_full_index.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in full_index), encoding="utf-8"
    )
    Path("data/asr_research/openslr41_javanese_full_index.json").write_text(
        json.dumps({"dataset": "OpenSLR_41_Javanese", "license": "CC BY-SA 4.0", "total_rows": len(full_index), "rows": full_index}, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"[OpenSLR 41] full_index={len(full_index)} rows, qc_passed_wavs={len(audio_rows)}", flush=True)
    return {"full_index_rows": len(full_index), "wav_rows": audio_rows}


def extract_indspeech02(seen_sha: set, seen_txt: set, target_wavs: int = 36) -> Dict:
    """INDspeech02 TELDIALOG (CC BY-NC-SA 4.0) - STRICTLY LOCAL under internal_audio_nc/indspeech02_teldialog/."""
    base = INTERNAL_ROOT / "indspeech02_teldialog"
    wav_dir = base / "wav"
    wav_dir.mkdir(parents=True, exist_ok=True)

    # Read 100 transcript .ANS files from text/text.zip
    tzip_bytes = _http_get_bytes(f"{TELDIALOG_RAW}/text/text.zip")
    utt_texts: Dict[str, str] = {}
    with zipfile.ZipFile(io.BytesIO(tzip_bytes), "r") as zf:
        for name in sorted(zf.namelist()):
            if not name.endswith(".ANS"):
                continue
            uid = Path(name).stem  # e.g. U001
            lines = [ln.strip() for ln in zf.read(name).decode("utf-8", "replace").splitlines()]
            tokens = [ln for ln in lines if ln and ln not in ("|S|", "|E|")]
            txt = " ".join(tokens).lower()
            if txt:
                utt_texts[uid] = txt[0].upper() + txt[1:] if len(txt) > 1 else txt

    # Collect available speaker zip files across train & test from GitHub API
    train_zips = [x["name"] for x in json.loads(_http_get_bytes(f"{TELDIALOG_GH_API}/speech/train").decode()) if x["name"].endswith(".zip")]
    test_zips = [x["name"] for x in json.loads(_http_get_bytes(f"{TELDIALOG_GH_API}/speech/test").decode()) if x["name"].endswith(".zip")]

    # Interleave Female (F*) and Male (M*) speakers across train and test
    def _pick_zips(zlist, split_name, max_spks):
        f_list = [z for z in zlist if z.startswith("F")]
        m_list = [z for z in zlist if z.startswith("M")]
        sel = []
        for i in range(max(len(f_list), len(m_list))):
            if i < len(f_list): sel.append((split_name, f_list[i], "F"))
            if i < len(m_list): sel.append((split_name, m_list[i], "M"))
            if len(sel) >= max_spks:
                break
        return sel

    spk_plan = _pick_zips(train_zips, "train", 24) + _pick_zips(test_zips, "test", 18)
    utt_ids_sorted = sorted(utt_texts.keys())
    audio_rows: List[Dict] = []
    u_cursor = 0

    for idx_spk, (split_tag, zname, gender) in enumerate(spk_plan):
        if len(audio_rows) >= target_wavs:
            break
        spk = Path(zname).stem
        sz_bytes = _http_get_bytes(f"{TELDIALOG_RAW}/speech/{split_tag}/{zname}")
        with zipfile.ZipFile(io.BytesIO(sz_bytes), "r") as zf:
            # Pick unique utterance ID so zero text duplicates
            for _ in range(len(utt_ids_sorted)):
                uid = utt_ids_sorted[u_cursor % len(utt_ids_sorted)]
                u_cursor += 1
                wav_name = f"{spk}_{uid}.wav"
                if wav_name not in zf.namelist():
                    continue
                txt = utt_texts.get(uid, "")
                dst = wav_dir / wav_name
                _to_16k_mono_pcm_nodenoise(zf.read(wav_name), dst, ".wav")
                passed, _, qc = _qc_audio(dst, txt, seen_sha, seen_txt)
                if not passed:
                    if dst.exists():
                        dst.unlink()
                    continue
                actual_split = "valid" if (split_tag == "train" and len(audio_rows) % 6 == 5) else split_tag
                audio_rows.append({
                    "id": f"indspeech02_{spk}_{uid}",
                    "text": txt,
                    "language": "id",
                    "speaker_id": f"indspeech02_{spk}",
                    "gender": gender,
                    "audio_filepath": str(dst).replace("\\", "/"),
                    "source": "recorded",
                    "split": actual_split,
                    "sector": "telekomunikasi_callcenter",
                    "context": "indspeech02_teldialog_svcsr",
                    "status_sintetis": "MANUSIA_ASLI",
                    "license": "CC BY-NC-SA 4.0",
                    "dataset_origin": "INDspeech02_TELDIALOG_SVCSR",
                    **qc,
                })
                break

    full_transcripts = [{"utterance_id": k, "text": v, "license": "CC BY-NC-SA 4.0"} for k, v in sorted(utt_texts.items())]
    (base / "indspeech02_teldialog_manifest.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in audio_rows), encoding="utf-8"
    )
    (base / "indspeech02_teldialog_full.json").write_text(
        json.dumps({"dataset": "INDspeech02_TELDIALOG_SVCSR", "license": "CC BY-NC-SA 4.0 (Local Non-Commercial)", "utterances_100": full_transcripts, "extracted_wav_samples": audio_rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[INDspeech02 TELDIALOG] templates={len(full_transcripts)}, qc_passed_wavs={len(audio_rows)} (local-only)", flush=True)
    return {"full_index_rows": len(full_transcripts), "wav_rows": audio_rows}


def extract_asr_sindodusc(seen_sha: set, seen_txt: set, target_wavs: int = 36) -> Dict:
    """ASR-SIndoDuSC (MagicData No-Redistribution) - STRICTLY LOCAL under internal_audio_nc/asr_sindodusc/."""
    base = INTERNAL_ROOT / "asr_sindodusc"
    wav_dir = base / "wav"
    wav_dir.mkdir(parents=True, exist_ok=True)
    full_rows: List[Dict] = []
    audio_rows: List[Dict] = []

    zf, rf = open_range_zip(SINDODUSC_URL)
    with zf:
        spk_txt = fast_zip_read(SINDODUSC_URL, rf.length, zf.getinfo("SPKINFO.txt")).decode("utf-8", "replace")
        utt_txt = fast_zip_read(SINDODUSC_URL, rf.length, zf.getinfo("UTTRANSINFO.txt")).decode("utf-8", "replace")
        wav_names = {n for n in zf.namelist() if n.endswith(".wav")}

        spk_meta: Dict[str, Dict] = {}
        for ln in spk_txt.splitlines()[1:]:
            p = ln.split("\t")
            if len(p) >= 5:
                spk_meta[p[1].strip()] = {"gender": p[2].strip(), "age": p[3].strip(), "region": p[4].strip()}

        by_spk: Dict[str, List[Tuple[str, str]]] = {}
        for ln in utt_txt.splitlines()[1:]:
            p = ln.split("\t")
            if len(p) < 5:
                continue
            uid_wav, spk_id, trans = p[1].strip(), p[2].strip(), _norm_text(p[4])
            meta = spk_meta.get(spk_id, {})
            wmember = f"WAV/{spk_id}/{uid_wav}"
            full_rows.append({
                "id": Path(uid_wav).stem,
                "speaker_id": spk_id,
                "gender": meta.get("gender", ""),
                "region": meta.get("region", ""),
                "text": trans,
                "archive_wav_path": wmember,
                "license": "MagicData_Personal_NonCommercial_NoRedistribution",
                "dataset_origin": "ASR_SIndoDuSC",
            })
            if wmember in wav_names and 15 <= len(trans) <= 130 and "[" not in trans and "*" not in trans:
                by_spk.setdefault(spk_id, []).append((uid_wav, trans, wmember))

        spks = sorted(by_spk.keys())
        picks = []
        i = 0
        while len(picks) < target_wavs + 10 and spks:
            s = spks[i % len(spks)]
            if by_spk[s]:
                picks.append((s, by_spk[s].pop(0)))
            else:
                spks.remove(s)
                continue
            i += 1

        for spk_id, (uid_wav, trans, wmember) in picks:
            if len(audio_rows) >= target_wavs:
                break
            dst = wav_dir / uid_wav
            _to_16k_mono_pcm_nodenoise(fast_zip_read(SINDODUSC_URL, rf.length, zf.getinfo(wmember)), dst, ".wav")
            passed, _, qc = _qc_audio(dst, trans, seen_sha, seen_txt)
            if not passed:
                if dst.exists():
                    dst.unlink()
                continue
            n = len(audio_rows)
            split = "train" if n < int(target_wavs * 0.7) else ("valid" if n < int(target_wavs * 0.85) else "test")
            meta = spk_meta.get(spk_id, {})
            audio_rows.append({
                "id": f"sindodusc_{Path(uid_wav).stem}",
                "text": trans,
                "language": "id",
                "speaker_id": f"sindodusc_{spk_id}",
                "gender": meta.get("gender", ""),
                "region": meta.get("region", ""),
                "audio_filepath": str(dst).replace("\\", "/"),
                "source": "recorded",
                "split": split,
                "sector": "umkm_umum",
                "context": "asr_sindodusc_scripted",
                "status_sintetis": "MANUSIA_ASLI",
                "license": "MagicData_Personal_NonCommercial_NoRedistribution",
                "dataset_origin": "ASR_SIndoDuSC",
                **qc,
            })

    (base / "asr_sindodusc_manifest.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in audio_rows), encoding="utf-8"
    )
    (base / "asr_sindodusc_full.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in full_rows), encoding="utf-8"
    )
    (base / "asr_sindodusc_full.json").write_text(
        json.dumps({"dataset": "ASR_SIndoDuSC", "license": "MagicData Non-Commercial (Local Only, No Redistribution)", "total_rows": len(full_rows), "speakers": spk_meta, "rows": full_rows}, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"[ASR-SIndoDuSC] full_index={len(full_rows)} rows, qc_passed_wavs={len(audio_rows)} (local-only)", flush=True)
    return {"full_index_rows": len(full_rows), "wav_rows": audio_rows}


def _parse_wav_header_from_prefix(buf: bytes) -> Tuple[int, int, int, int]:
    """Locate 'data' subchunk offset + audio format parameters from streamed WAV header."""
    if buf[:4] != b"RIFF" or buf[8:12] != b"WAVE":
        raise ValueError("Invalid RIFF/WAVE prefix")
    pos = 12
    sr, ch, bits = 16000, 1, 16
    while pos + 8 <= len(buf):
        cid = buf[pos:pos + 4]
        csz = struct.unpack("<I", buf[pos + 4:pos + 8])[0]
        if cid == b"fmt " and pos + 24 <= len(buf):
            _, ch, sr, _, _, bits = struct.unpack("<HHIIHH", buf[pos + 8:pos + 24])
        elif cid == b"data":
            return pos + 8, sr, ch, bits
        pos += 8 + csz + (csz % 2)
    raise ValueError("No data chunk found in WAV prefix")


def extract_asr_indocsc(seen_sha: set, seen_txt: set, target_wavs: int = 24) -> Dict:
    """ASR-IndoCSC (MagicData No-Redistribution) - STRICTLY LOCAL under internal_audio_nc/asr_indocsc/."""
    base = INTERNAL_ROOT / "asr_indocsc"
    wav_dir = base / "wav"
    wav_dir.mkdir(parents=True, exist_ok=True)
    full_turns: List[Dict] = []
    audio_rows: List[Dict] = []

    zf, rf = open_range_zip(INDOCSC_URL)
    with zf:
        spk_txt = fast_zip_read(INDOCSC_URL, rf.length, zf.getinfo("SPKINFO.txt")).decode("utf-8", "replace")
        aud_txt = fast_zip_read(INDOCSC_URL, rf.length, zf.getinfo("AUDIOINFO.txt")).decode("utf-8", "replace")
        spk_meta: Dict[str, Dict] = {}
        for ln in spk_txt.splitlines()[1:]:
            p = ln.split("\t")
            if len(p) >= 5:
                spk_meta[p[1].strip()] = {"gender": p[2].strip(), "age": p[3].strip(), "region": p[4].strip()}

        topics: Dict[str, str] = {}
        for ln in aud_txt.splitlines()[1:]:
            p = ln.split("\t")
            if len(p) >= 4:
                topics[Path(p[1].strip()).stem] = p[3].strip()

        txt_files = sorted(n for n in zf.namelist() if n.startswith("TXT/") and n.endswith(".txt"))
        turns_by_session: Dict[str, List[Dict]] = {}
        for tf in txt_files:
            sess = Path(tf).stem
            topic = topics.get(sess, "General")
            raw_t = fast_zip_read(INDOCSC_URL, rf.length, zf.getinfo(tf)).decode("utf-8", "replace")
            for ln in raw_t.splitlines():
                m = re.match(r"^\[([0-9.]+),([0-9.]+)\]\s+(\S+)\s+(\S+)\s+(.+)$", ln.strip())
                if not m:
                    continue
                st_s, en_s, spk_id, gender, trans = float(m.group(1)), float(m.group(2)), m.group(3), m.group(4), _norm_text(m.group(5))
                turn_rec = {
                    "session": sess,
                    "start_sec": st_s,
                    "end_sec": en_s,
                    "duration_sec": round(en_s - st_s, 3),
                    "speaker_id": spk_id,
                    "gender": gender,
                    "topic": topic,
                    "text": trans,
                    "license": "MagicData_Personal_NonCommercial_NoRedistribution",
                }
                full_turns.append(turn_rec)
                if 1.1 <= (en_s - st_s) <= 10.0 and len(trans) >= 10 and not any(tok in trans for tok in ("[", "]", "+", "*")):
                    turns_by_session.setdefault(sess, []).append(turn_rec)

        # Lazily stream the first ~140 seconds from 4 diverse sessions via HttpRangeFile -> extract 24 turns
        chosen_sessions = [
            "A0102_S0001_0_G1357",
            "A0102_S0001_0_G1703",
            "A0103_S0002_0_G1238",
            "A0103_S0002_0_G1301",
        ]
        for sess in chosen_sessions:
            if len(audio_rows) >= target_wavs:
                break
            cands = [t for t in turns_by_session.get(sess, []) if t["end_sec"] <= 140.0]
            if not cands:
                continue
            max_end = max(t["end_sec"] for t in cands[:12]) + 1.0
            pcm_buf = fast_zip_read_prefix(INDOCSC_URL, rf.length, zf.getinfo(f"WAV/{sess}.wav"), max_compressed_bytes=3_800_000)
            data_off, sr, ch, bits = _parse_wav_header_from_prefix(pcm_buf[:512])
            bytes_per_sec = sr * ch * (bits // 8)
            needed_total = data_off + int(max_end * bytes_per_sec)
            if len(pcm_buf) < needed_total:
                pcm_buf = fast_zip_read_prefix(INDOCSC_URL, rf.length, zf.getinfo(f"WAV/{sess}.wav"), max_compressed_bytes=7_000_000)

            picked_here = 0
            for idx_t, t in enumerate(cands):
                if picked_here >= 6 or len(audio_rows) >= target_wavs:
                    break
                s_idx = data_off + int(t["start_sec"] * bytes_per_sec)
                e_idx = data_off + int(t["end_sec"] * bytes_per_sec)
                # Align to sample frame
                frame_sz = ch * (bits // 8)
                s_idx -= s_idx % frame_sz
                e_idx -= e_idx % frame_sz
                seg = pcm_buf[s_idx:e_idx]
                if len(seg) < bytes_per_sec:
                    continue
                seg_id = f"indocsc_{sess}_{idx_t:03d}"
                dst = wav_dir / f"{seg_id}.wav"
                # Write uncompressed WAV buffer -> standardize to 16kHz mono PCM without denoise
                buf_io = io.BytesIO()
                with wave.open(buf_io, "wb") as wo:
                    wo.setnchannels(ch)
                    wo.setsampwidth(bits // 8)
                    wo.setframerate(sr)
                    wo.writeframes(seg)
                _to_16k_mono_pcm_nodenoise(buf_io.getvalue(), dst, ".wav")
                passed, _, qc = _qc_audio(dst, t["text"], seen_sha, seen_txt)
                if not passed:
                    if dst.exists():
                        dst.unlink()
                    continue
                n = len(audio_rows)
                split = "train" if n < int(target_wavs * 0.67) else ("valid" if n < int(target_wavs * 0.83) else "test")
                audio_rows.append({
                    "id": seg_id,
                    "text": t["text"],
                    "language": "id",
                    "speaker_id": f"indocsc_{t['speaker_id']}",
                    "gender": t["gender"],
                    "topic": t["topic"],
                    "audio_filepath": str(dst).replace("\\", "/"),
                    "source": "recorded",
                    "split": split,
                    "sector": "umkm_umum",
                    "context": f"asr_indocsc_colloquial_{t['topic']}",
                    "status_sintetis": "MANUSIA_ASLI",
                    "license": "MagicData_Personal_NonCommercial_NoRedistribution",
                    "dataset_origin": "ASR_IndoCSC",
                    **qc,
                })
                picked_here += 1

    (base / "asr_indocsc_manifest.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in audio_rows), encoding="utf-8"
    )
    (base / "asr_indocsc_full.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in full_turns), encoding="utf-8"
    )
    (base / "asr_indocsc_full.json").write_text(
        json.dumps({"dataset": "ASR_IndoCSC", "license": "MagicData Non-Commercial (Local Only, No Redistribution)", "total_turns": len(full_turns), "speakers": spk_meta, "turns": full_turns}, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"[ASR-IndoCSC] full_turns={len(full_turns)}, qc_passed_wavs={len(audio_rows)} (local-only)", flush=True)
    return {"full_index_rows": len(full_turns), "wav_rows": audio_rows}


def main():
    seen_sha = set()
    seen_txt = set()
    # Seed seen sets with existing canonical WAVs in audio_wav_qc (excluding 06_human_openslr41_javanese_ccbysa)
    for wf in sorted(Path("audio_wav_qc").rglob("*.wav")):
        if wf.parent.name in ("06_human_openslr41_javanese_ccbysa", "07_tts_mudah_dipahami_umkm_sintetis"):
            continue
        seen_sha.add(hashlib.sha256(wf.read_bytes()).hexdigest())
    mf = Path("data/asr_research/audio_unified_manifest.jsonl")
    if mf.exists():
        for ln in mf.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("dataset_origin") != "OpenSLR_41_Javanese":
                seen_txt.add(hashlib.md5(re.sub(r"\W+", "", r["text"].lower()).encode()).hexdigest())

    if PUBLIC_SLR41_DIR.exists():
        shutil.rmtree(PUBLIC_SLR41_DIR)

    slr = extract_openslr41(seen_sha, seen_txt, target_per_gender=20)
    tel = extract_indspeech02(seen_sha, seen_txt, target_wavs=36)
    sindo = extract_asr_sindodusc(seen_sha, seen_txt, target_wavs=36)
    indocsc = extract_asr_indocsc(seen_sha, seen_txt, target_wavs=24)

    # Save license-safe public summary of all 6 requested sources
    summary_rows = [
        {"sumber": "OpenSLR 41 Javanese (SLR41)", "status_akses": "OPEN_HTTP_206", "lisensi": "CC BY-SA 4.0", "distribusi_publik": "YA (GitHub + Vercel + Drive)", "total_indeks_transkrip": slr["full_index_rows"], "wav_ekstraksi_qc": len(slr["wav_rows"]), "mengandung_atika88": False},
        {"sumber": "INDspeech02 TELDIALOG (SVCSR)", "status_akses": "OPEN_GITHUB", "lisensi": "CC BY-NC-SA 4.0", "distribusi_publik": "LOKAL_TERISOLASI_NC", "total_indeks_transkrip": tel["full_index_rows"], "wav_ekstraksi_qc": len(tel["wav_rows"]), "mengandung_atika88": False},
        {"sumber": "ASR-SIndoDuSC (MagicHub)", "status_akses": "OPEN_HTTP_206", "lisensi": "MagicData Personal Non-Commercial (No Redistribution)", "distribusi_publik": "LOKAL_TERISOLASI_NO_REDIST", "total_indeks_transkrip": sindo["full_index_rows"], "wav_ekstraksi_qc": len(sindo["wav_rows"]), "mengandung_atika88": False},
        {"sumber": "ASR-IndoCSC (MagicHub)", "status_akses": "OPEN_HTTP_206", "lisensi": "MagicData Personal Non-Commercial (No Redistribution)", "distribusi_publik": "LOKAL_TERISOLASI_NO_REDIST", "total_indeks_transkrip": indocsc["full_index_rows"], "wav_ekstraksi_qc": len(indocsc["wav_rows"]), "mengandung_atika88": False},
        {"sumber": "BabelSpeech Indonesian Colloquial", "status_akses": "GATED_HTTP_401_HF", "lisensi": "HF Community Gated Terms", "distribusi_publik": "DROP_IN_INGEST_SIAP_PAKAI", "total_indeks_transkrip": 0, "wav_ekstraksi_qc": 0, "mengandung_atika88": False},
        {"sumber": "Common Voice Indonesian 28.0", "status_akses": "GATED_HTTP_401_MDC", "lisensi": "CC0-1.0 + Mozilla Data Collective ToS (No Voice Cloning / Re-host)", "distribusi_publik": "DROP_IN_INGEST_SIAP_PAKAI", "total_indeks_transkrip": 0, "wav_ekstraksi_qc": 0, "mengandung_atika88": False},
    ]
    Path("data/asr_research/corpora_ekstraksi_non_atika88.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in summary_rows), encoding="utf-8"
    )
    Path("data/asr_research/corpora_ekstraksi_non_atika88.json").write_text(
        json.dumps({"summary": summary_rows, "total_new_human_wav_extracted": sum(r["wav_ekstraksi_qc"] for r in summary_rows)}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("EXTRACTION_SUMMARY:", json.dumps(summary_rows, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
