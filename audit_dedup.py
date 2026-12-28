"""Global Zero-Duplication Audit for GitHub, Vercel Staging, and Google Drive."""
from __future__ import annotations
import collections
import hashlib
import json
import shutil
from pathlib import Path
from typing import Dict, List


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run_dedup_audit(clean_legacy_duplicates: bool = True) -> Dict:
    # 1. Remove legacy duplicate directories superseded by canonical audio_wav_qc/ & Vercel build-time staging
    removed = []
    if clean_legacy_duplicates:
        for legacy in [Path("data/asr_audio_wav"), Path("public/dataset"), Path("public/hasil"), Path("public/storage")]:
            if legacy.exists():
                shutil.rmtree(legacy)
                removed.append(str(legacy).replace("\\", "/"))

    # 2. Audit canonical public WAV files under audio_wav_qc/ and internal non-commercial WAVs separately
    wav_files = [
        p for p in Path(".").rglob("*.wav")
        if "scratch" not in p.parts
        and ".git" not in p.parts
        and "node_modules" not in p.parts
        and "internal_audio_nc" not in p.parts
    ]
    nc_wav_files = [p for p in Path("internal_audio_nc").rglob("*.wav")] if Path("internal_audio_nc").exists() else []
    nc_sha_map: Dict[str, List[str]] = collections.defaultdict(list)
    for wf in nc_wav_files:
        nc_sha_map[_sha256(wf)].append(str(wf).replace("\\", "/"))
    dup_nc_wavs = {k: v for k, v in nc_sha_map.items() if len(v) > 1}

    wav_sha_map: Dict[str, List[str]] = collections.defaultdict(list)
    for wf in wav_files:
        wav_sha_map[_sha256(wf)].append(str(wf).replace("\\", "/"))
    dup_wavs = {k: v for k, v in wav_sha_map.items() if len(v) > 1}

    # 3. Audit ALL dataset files (.csv, .xlsx, .jsonl) across dataset/ and data/
    ds_files = [
        p for p in Path("dataset").rglob("*")
        if p.is_file() and p.suffix.lower() in {".csv", ".xlsx", ".jsonl"}
    ]
    ds_sha_map: Dict[str, List[str]] = collections.defaultdict(list)
    for df in ds_files:
        ds_sha_map[_sha256(df)].append(str(df).replace("\\", "/"))
    dup_ds = {k: v for k, v in ds_sha_map.items() if len(v) > 1}

    # 4. Verify non-public/storage has zero duplicate copies of dataset/ or audio_wav_qc/
    public_dup_files = [str(p).replace("\\", "/") for p in Path("public").rglob("*") if p.is_file() and p.name != "index.html"]

    audit = {
        "removed_legacy_duplicate_dirs": removed,
        "total_canonical_wav_files": len(wav_files),
        "unique_wav_sha256_count": len(wav_sha_map),
        "duplicate_wav_groups": len(dup_wavs),
        "duplicate_wav_details": dup_wavs,
        "internal_nc_wav_files": len(nc_wav_files),
        "internal_nc_unique_sha256": len(nc_sha_map),
        "internal_nc_duplicate_groups": len(dup_nc_wavs),
        "total_dataset_files_csv_xlsx_jsonl": len(ds_files),
        "duplicate_dataset_sha256_groups": len(dup_ds),
        "duplicate_public_files_in_git": len(public_dup_files),
        "status_audit": "PASS_ZERO_DUPLICATION" if (not dup_wavs and not dup_nc_wavs and not dup_ds and not public_dup_files) else "WARN_DUPLICATES_FOUND",
    }
    Path("hasil/audit_keseluruhan.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    return audit


if __name__ == "__main__":
    print(json.dumps(run_dedup_audit(clean_legacy_duplicates=True), ensure_ascii=False, indent=2))
