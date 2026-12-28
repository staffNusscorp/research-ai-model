# Workspace Rules — Research AI Model (UMKM & Multi-Sektor)

## Optimasi Token & Limit 5 Jam (Wajib Setiap Sesi)
- Mulai sesi dengan membaca `SESSION_CONTEXT.md` dan `hasil/metrik.json` saja; JANGAN memindai seluruh folder atau membuka file dataset penuh (`csv`/`json`/`jsonl`/`xlsx`) dengan `read_file`.
- Untuk memeriksa data besar, gunakan `python -c` ringkas (jumlah baris, skema, sampel 3 baris) atau `rg -n` sebelum mengedit.
- Gabungkan pembacaan file dan pemeriksaan independen dalam satu giliran paralel; hindari eksplorasi berulang.
- Mulai percakapan baru per fitur/tugas agar konteks tidak membengkak; gunakan `/compact` jika thread panjang, `/effort` sesuai kompleksitas, dan `/usage` untuk memantau kuota 5 jam.

## Batasan Perangkat Keras & Keamanan
- Mesin lokal: CPU 2-core 7,7 GB RAM tanpa GPU. Jangan jalankan pelatihan audio berat atau model parameter besar di lokal; jalankan versi CPU ringan atau panggil NVIDIA Build API.
- API key (`NVIDIA_BUILD_API_KEY`, `NVIDIA_DECISION_API_KEY`) hanya di `.env` (tercantum di `.gitignore` & `.vercelignore`). Dilarang keras menaruh key di kode, commit Git, Vercel static/public, Google Drive, atau output chat.
- Hanya kirim teks berlisensi terbuka / sintetis ke NVIDIA Build API.

## Konvensi Output & Sinkronisasi
- GitHub (`staffNusscorp/research-ai-model`): simpan kode, dokumentasi, web/API Vercel, dan dataset terstruktur (tanpa `.env`).
- Vercel (`swandaru-6420`): auto-deploy portal data & API endpoint dari repo.
- Google Drive (`14Wp8npR4bcBuFYkpWVfNJivKg0XJa6hR`): HANYA unggah dataset, hasil metrik, ASR/chatbot corpora, dan laporan dalam subfolder terstruktur — DILARANG mengunggah file `.py` atau source code.
