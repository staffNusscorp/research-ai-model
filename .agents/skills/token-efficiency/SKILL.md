---
name: token-efficiency
description: >-
  Panduan operasional untuk mengurangi degradasi token, menjaga kualitas reasoning,
  dan menghemat kuota 5 jam Antigravity pada setiap sesi baru proyek Research AI Model.
---

# Efisiensi Token & Limit 5 Jam Antigravity

## 1. Aturan Sesi Baru
1. Baca `SESSION_CONTEXT.md` (1 file ringkas) alih-alih menjalankan listing rekursif atau membaca banyak file sekaligus.
2. Jangan pernah membaca `dataset/*` atau `data/*` secara utuh; inspeksi skema & statistik via Python satu baris (`python -c "..."`).
3. Batasi baca kode dengan `StartLine` dan `EndLine` (<150 baris per panggilan).

## 2. Kontrol Kuota CLI & App Antigravity
- `/usage` — cek sisa kuota 5 jam & mingguan.
- `/context` — cek komponen penyedot token terbesar di sesi aktif.
- `/compact` — ringkas thread panjang menjadi keputusan kunci & path file.
- `/effort low|medium|high|extra` — turunkan level reasoning untuk edit mekanis; pakai tinggi hanya untuk arsitektur/matematika rumit.
- `/btw <tanya>` — pertanyaan singkat tanpa mencemari riwayat konteks utama.
- Buka sesi baru untuk setiap tugas terpisah daripada menumpuk topik di satu thread.
