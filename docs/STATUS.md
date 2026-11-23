# Status proyek brset-fusion

Terakhir diperbarui: 2026-11-23. Arti kode K1–K4, Q0–Q3, F0–F3 dan lainnya: README, bagian "Legenda kode dan istilah". File ini adalah satu-satunya ringkasan progres. Perbarui setiap ada langkah baru.

## Tujuan

Klasifikasi referable DR (`DR_ICDR >= 2`) dari foto fundus BRSET v1.0.2, dengan split per pasien (70/15/15, seed 42). Arahan dosen pembimbing (Pak Rifki, 2026-11-18): pakai foundation model (DINOv2 atau RETFound), mulai dengan data sedikit dulu supaya bug cepat ketahuan, lalu lanjut ke data penuh. Target dari Pak Rifki: **AUROC minimal 0,99** (dikonfirmasi 2026-11-19: metriknya AUC). Pak Rifki juga meminta sampel foto fundus ditampilkan di repo.

## Lokasi

| Apa | Di mana |
|---|---|
| Kode dan dokumen (satu-satunya tempat kerja) | `C:\brset-fusion`, branch `main` |
| Data BRSET asli (hanya pemilik yang memakai) | `C:\data\brset\` |
| Config lokal (path data, tidak di-commit) | `C:\brset-fusion\config.local.yaml` |
| Hasil run (lokal, tidak di-commit) | `C:\brset-fusion\runs\` (per gambar) dan `reports\` (agregat) |
| PDF paper (lokal, tidak di-commit) | `C:\brset-fusion\literature-pdf\` (82 dari 90 studi) |
| Penyajian hasil (untuk Pak Rifki) | `notebooks/fm_results.ipynb` (hanya membaca `reports/<run>/fm_cv.json` dan `stage4_cv.json`) dan `notebooks/preprocessing.ipynb` (pra-pemrosesan; hanya membaca `preproc_cv.json`, `preproc_ablation.json` dan gambar skematis di `figures/diagrams/`); keduanya dijaga oleh `tests/test_notebook_aggregate_only.py` |
| Literature review | `docs/literature/` (laporan, tabel bahasa Indonesia, CSV 90 studi + 85 dikeluarkan, search log) |
| Arsip sebelum restart 2026-11-17 (SAP fase 2, literature review lama, reports lama, simulasi) | branch/tag `arsip-2026-11-17` di GitHub |

Dokumen di `docs/literature/` menyebut beberapa file lama (`docs/literature-review.md`, `docs/analysis-plan-phase2.md`, `reports/diabetes_icdr2/...`). File-file itu ada di arsip `arsip-2026-11-17`, tidak di `main`.

## Progres

| Bagian | Status |
|---|---|
| Literature review BRSET 2023–2026 | Selesai: 90 studi, tabel bahasa Indonesia dengan link, ide perbaikan, tabel paper pembanding. Sudah dikirim ke Pak Rifki (versi 92 studi; revisi 90 studi belum dikirim) |
| Pipeline foundation model beku (DINOv2-S, DINOv2-B, RETFound-Green + regresi logistik) | Selesai di kode, sudah di `main`. Direview (Reviewer: approve) dan diuji ulang (QA: semua cek lulus, 90 test lulus). Belum diuji pada data asli dengan versi kode terbaru |
| Smoke test pada data asli (kode terbaru) | Lulus 2026-11-19: 16.266 gambar / 8.524 pasien terbaca, 0 rusak; data uji tidak disentuh; ketiga backbone jalan di GPU |
| Pilot (600 pasien diabetes, 5-fold CV, data uji tidak dipakai) | Lulus 2026-11-19. AUROC CV: DINOv2-S 0,936 ± 0,030; RETFound-Green 0,940 ± 0,024; DINOv2-B 0,948 ± 0,024. Semua CI selisih berpasangan melewati 0, jadi terpilih RETFound-Green (aturan: yang lebih ringan). Ekstraksi sekitar 32-42 s per 970 gambar per backbone. Hasil pilot, belum untuk klaim. Laporan: `reports/diabetes_icdr2_fm_pilot/fm_cv.md` |
| Data penuh pasien diabetes (1.144 pasien pengembangan, 2.189 gambar, 5-fold CV) | Selesai 2026-11-19. AUROC CV: DINOv2-S 0,949 ± 0,013; RETFound-Green 0,958 ± 0,008; DINOv2-B 0,959 ± 0,013. DINOv2-S lebih rendah secara bermakna dari keduanya; RETFound-Green vs DINOv2-B: belum ada bukti beda (CI mencakup 0; ΔAUROC −0,000 [−0,008; +0,008]). Terpilih RETFound-Green (lebih ringan). Laporan: `reports/diabetes_icdr2_fm_full/fm_cv.md` |
| Data penuh semua pasien (7.245 pasien pengembangan, 13.830 gambar, 788 positif, 5-fold CV) | Selesai 2026-11-19. AUROC CV: DINOv2-S 0,964 ± 0,007; RETFound-Green 0,968 ± 0,011; DINOv2-B 0,971 ± 0,010 (AUPRC 0,795 / 0,817 / 0,826). Hanya DINOv2-S − DINOv2-B bermakna (−0,006 [−0,012; −0,001]); RETFound-Green vs DINOv2-B: belum ada bukti beda (CI mencakup 0). Terpilih RETFound-Green. Tahap 3 selesai: RETFound-Green terpilih di kedua kelompok pasien. Laporan: `reports/all_icdr2_fm_full/fm_cv.md` |
| Sampel foto fundus (permintaan Pak Rifki) | Kode ekspor selesai dan di `main` (2026-11-19). Lulus Reviewer dan QA dengan 107 tes, setelah 2 putaran perbaikan. 5 foto (satu per grade ICDR 0–4) sudah diekspor dan diperiksa pemilik, lalu di-commit ke `figures/samples/` (2026-11-19) |
| Replikasi Araújo & Navaux 2026 (MobileNet, pasien diabetes; arahan Pak Rifki 2026-11-20: hasil paper yang ditantang direproduksi dulu) | **Dilewati, disetujui Pak Rifki 2026-11-21** ("boleh2 sok coba dulu aja"). Pembandingnya memakai AUC yang dilaporkan paper (0,923; `experiment_2/results.csv` penulis). Alasannya komputasi, dan sudah terukur di laptop: label `icdr2` (585 positif vs 550 di paper; 1.346 pasien vs 1.252; 2.579 gambar sama persis); smoke (200 pasien, batch 32) lulus dengan 21–36 detik per epoch; run penuh (batch 576, CPU) butuh 44 dan 75 menit untuk epoch 1 dan 2, RAM tidak cukup, laptop tidak merespons, lalu dihentikan (100 epoch ≈ 4–5 hari). Kode replikasi dihapus dari `main` pada 2026-11-21 atas permintaan pemilik; bisa dipulihkan dari riwayat git (commit `6db8a09`) kalau nanti ada server.<br>Catatan sebelum keputusan: Keputusan pemilik: tahap pertama 1 run, satu split tetap 70/30 (seed 42), berhenti setelah epoch 100 dengan jadwal learning rate tetap untuk 200 epoch. Target: `val_AUC` penulis pada epoch yang sama dari 10 log publiknya, 0,9226 ± 0,0083, jadi batas lulus 0,9226 ± 0,02 (0,9026–0,9426). Skrip penulis dipakai tanpa perubahan (`third_party/sbac-pad2025/`). Temuan: di TF 2.21/Keras 3 skrip itu diam-diam hanya melatih lapisan terakhir, jadi `araujo_shim.py` mengembalikan perilaku TF 2.13. (README bagian replikasi ikut dihapus) |
| Backbone untuk tahap 4 dan evaluasi akhir | **DINOv2-B** (arahan Pak Rifki 2026-11-21: "yg dino ya"; varian dipilih pemilik). Aturan seleksi yang ditulis sebelumnya memilih RETFound-Green (belum ada bukti beda dari DINOv2-B, CI mencakup 0, dan lebih ringan). DINOv2-B punya AUROC CV rata-rata tertinggi di kedua kelompok pasien (0,959 / 0,971) dan belum ada bukti beda dari RETFound-Green (CI mencakup 0). Pergantian ini dicatat sebagai keputusan pembimbing, dibuat sebelum data uji dipakai |
| Tahap 4 (label kualitas K1, fusi kedua mata K2, tuning hyperparameter; di atas embedding DINOv2-B) | Selesai 2026-11-21 (kode di `main` `2c5e037`; Reviewer approve, QA pass, 124 tes). Run data asli: pasien diabetes 88 s, semua pasien sekitar 11 menit; 0 embedding diekstrak. Reproduksi tahap 3: S3 = 0,959 / 0,971 (cocok).<br>**K1 (label kualitas): tidak ada kenaikan.** Pasien diabetes: Q1 +0,0001 [−0,0004; +0,0005], Q2 −0,0000, Q3 −0,0004. Semua pasien: Q1 −0,0006, Q2 −0,0002, Q3 −0,0012 [−0,0023; −0,0001] (menyaring gambar justru sedikit menurunkan). AUROC pada gambar berkualitas buruk tidak lebih rendah dari gambar baik (0,950 vs 0,960; 0,975 vs 0,971), jadi embedding DINOv2-B sudah tahan terhadap kualitas.<br>**K2 (fusi kedua mata): F1 (rata-rata skor per pasien) lebih baik dari F0 (maksimum)** di kedua kelompok: AUROC pasien 0,959 vs 0,955, Δ +0,0043 [+0,0012; +0,0078] (diabetes); 0,969 vs 0,967, Δ +0,0026 [+0,0013; +0,0039] (semua pasien). F2 (gabungan embedding mata) lebih buruk di pasien diabetes (−0,0185) dan belum ada bukti beda di semua pasien (CI mencakup 0); F3 (attention) lebih buruk.<br>Tuning: Q0 − S3 ≈ 0 (C = 0,01 di semua fold). QF eksploratori, tidak ikut aturan.<br>**Daftar model final (untuk holdout): K1 = Q0, K2 = F1**, di kedua kelompok. Laporan: `reports/<run>/stage4_cv.md`, `stage4_selection.json`; notebook bagian 6 |
| Uji pra-pemrosesan DINOv2-B: potong tengah (crop) vs squash vs padding (keputusan pemilik 2026-11-22: "lakukan pengujian ulang") | Selesai 2026-11-22 (kode di `main` `543220c`; Reviewer approve, QA pass, 153 tes). Run data asli: ekstraksi squash/pad 69–85 s (pasien diabetes) dan 452–513 s (semua pasien). Crop mereproduksi tahap 3 (0,958512 / 0,970580).<br>**Hasil: crop tetap (belum ada bukti beda, CI mencakup 0).** Pasien diabetes (penentu): squash 0,959, Δ +0,0000 [−0,0055; +0,0055]; pad 0,958, Δ −0,0008 [−0,0065; +0,0049]. Semua pasien (pendukung): squash −0,0018 [−0,0052; +0,0012]; pad −0,0024 [−0,0067; +0,0019]. Belum ada bukti bahwa memasukkan seluruh retina mengubah AUROC (semua CI mencakup 0); ini bukan bukti bahwa ketiga cara sama baik. Crop tetap dipakai karena aturannya hanya mengganti crop kalau ada varian yang beda nyata lebih tinggi. Tahap 4 dan daftar model final (Q0 + F1) tidak berubah; hasil ini dilaporkan sebagai analisis sensitivitas. Laporan: `reports/<run>/preproc_cv.md`, `preproc_selection.json` |
| K3 versi murah: efek pilihan evaluasi pada AUROC (keputusan pemilik 2026-11-22) | Selesai 2026-11-22 (kode di `main` `2b3c75e`; Reviewer approve, QA pass, 164 tes). Run data asli: pasien diabetes 25 s, semua pasien sekitar 4 menit. Probe tahap 3 tereproduksi (0,958512 / 0,970580).<br>**K3a (split per gambar, tipe Ribeiro):** AUROC naik sedikit tetapi konsisten. Pasien diabetes: Δ +0,0018 [−0,0008; +0,0046] di seed 42, rentang +0,0011 sampai +0,0046 di 5 seed, semuanya positif. Semua pasien: +0,0007 [−0,0008; +0,0024], rentang +0,0007 sampai +0,0027. Sekitar 72–75% pasien punya gambar di kedua sisi fold.<br>**K3b (input status diabetes, tipe Rispoli, semua pasien):** AUROC naik dari 0,971 (M1) ke 0,981 (M2), Δ +0,0094 [+0,0068; +0,0124]; AUPRC 0,825 → 0,856. Pembanding tanpa penanda kosong sama (+0,0094 [+0,0067; +0,0123]). Status diabetes saja: AUROC 0,732. Penanda usia kosong saja: 0,475 (tidak informatif). Usia + jenis kelamin hanya +0,0009.<br>K3c (InSight) ditunda. Deskriptif untuk pipeline ini, tidak mengubah model final. Laporan: `reports/<run>/k3_cv.md` |
| Baseline CNN fine-tuned (EfficientNet-B0 ImageNet, 512 px) pada 5-fold CV yang sama dengan tahap 3, pasien diabetes (keputusan pemilik 2026-11-23) | Selesai 2026-11-23 (kode di `main` `9373cb9`; Reviewer approve, QA pass, 172 tes). Run data asli: sekitar 56 menit di RTX 3060, puncak memori GPU 3,7 GB; Q0 tereproduksi (0,958512).<br>**Hasil: CNN sedikit lebih tinggi, tetapi tidak bermakna.** Per gambar: CNN 0,964 vs Q0 0,958 (pooled), mean antar-fold 0,970 vs 0,959; Δ +0,0063 [−0,0037; +0,0168]. Per pasien (F1): 0,966 vs 0,958; Δ +0,0081 [−0,0024; +0,0199]. AUPRC CNN 0,911 vs 0,892. Learning rate 1e-4 terpilih di 4 dari 5 fold.<br>Biaya: CNN butuh sekitar 56 menit training (10 jaringan); Q0 hanya regresi logistik di atas embedding yang sudah di-cache (detik). Deskriptif; model final tetap Q0 + F1. Laporan: `reports/diabetes_icdr2_fm_full/cnn_cv.md` |
| Holdout | **Selesai 2026-11-22, attempt 1 di kedua kelompok pasien (status completed, tanpa ulangan).** Kode di `main` `b25dcc5`.<br>**Pasien diabetes (utama; uji: 390 gambar, 202 pasien, 52 pasien referable):** Q0 per gambar AUROC **0,953 [0,922; 0,979]**, sensitivitas 0,830, spesifisitas 0,922. **F1 per pasien AUROC 0,953 [0,920; 0,979]**, sensitivitas 0,788, spesifisitas 0,947. Sekunder: F0 0,946; RETFound-Green 0,953; EfficientNet-B0 fine-tuned 0,970 per gambar dan F1-CNN 0,978 per pasien. F1 − F0 +0,0067 [−0,0011; +0,0163]. CNN − Q0 +0,0162 [−0,0013; +0,0368]. **F1-CNN − F1 +0,0256 [+0,0025; +0,0553], beda nyata.**<br>**Semua pasien (uji: 2.436 gambar, 1.279 pasien, 83 pasien referable):** Q0 0,952 [0,927; 0,974]; **F1 0,960 [0,928; 0,983]**; F0 0,959; RETFound-Green 0,946. F1 − F0 +0,0008 [−0,0019; +0,0038].<br>Laporan: `reports/<run>/final_holdout.md`, `roc.png`, `calibration.png`, `holdout_lock.json` |
| Ablation pra-pemrosesan DINOv2-B setelah holdout: crop392 (pembanding) vs retina392, clahe392, graham392, crop518 (saran konsultasi 2026-11-23; keputusan pemilik: pilihan A, CV saja) | Kode selesai di branch `Hazjel/preproc-ablation` (2026-11-23); **run data asli belum dijalankan** (pemilik, GPU; perintah di README bagian "Preprocessing ablation (CV only, after the holdout)"). Analisis sensitivitas berbasis CV di data pengembangan: data uji tidak dibaca, hasil holdout (crop392) tetap angka utama, dan tidak ada model final yang diganti. Aturan pelaporan ditulis sebelum hasil: sebuah varian disebut "lebih baik" hanya kalau CI 95% ΔAUROC-nya terhadap crop392 di pasien diabetes seluruhnya di atas 0. Memakai varian terbaik di data uji akan menjadi analisis post-hoc dan butuh keputusan pemilik terpisah. Laporan: `reports/<run>/preproc_ablation.md`; gambar contoh: `figures/diagrams/preproc_examples.png`; notebook: `notebooks/preprocessing.ipynb` (bagian 4 terisi setelah run) |

## Status kontribusi penelitian (per 2026-11-22; angka CV, dan hasil holdout di bawah tabel)

| # | Kontribusi | Status | Hasil |
|---|---|---|---|
| K1 | Label kualitas gambar di dalam model | Diuji, hasil nol | Q1–Q3 tidak menaikkan AUROC (pasien diabetes Q1 Δ +0,0001 [−0,0004; +0,0005]). AUROC gambar kualitas buruk hampir sama dengan gambar baik (0,950 vs 0,960). Menyaring gambar buruk (Q3, praktik umum di literatur) sedikit menurunkan AUROC di semua pasien (−0,0012 [−0,0023; −0,0001]). Dibingkai sebagai temuan robustnes: embedding DINOv2-B tahan terhadap kualitas gambar |
| K2 | Fusi kedua mata per pasien | Diuji, positif | F1 (rata-rata) > F0 (maksimum): +0,0043 [+0,0012; +0,0078] (pasien diabetes), +0,0026 [+0,0013; +0,0039] (semua pasien). F2 dan F3 lebih buruk. Pembeda dari Raghu 2026: referable DR, semua kasus dinilai, fusi sederhana |
| K3 | Evaluasi ulang paper ber-AUC tinggi (Ribeiro, InSight, Rispoli) dengan cara yang adil | Versi murah selesai (K3a, K3b); K3c ditunda | Split per gambar menaikkan AUROC sedikit tetapi konsisten (+0,001 sampai +0,005; CI di seed utama memuat 0). Input status diabetes di semua pasien menaikkan AUROC +0,009 (0,971 → 0,981; CI di atas 0). Status diabetes sendiri sudah memberi AUROC 0,73 karena pasien non-diabetes hampir tidak punya DR. Kesimpulan: sebagian angka ≥ 0,99 di literatur bisa berasal dari pilihan kelompok pasien dan input, bukan dari deteksi lesi. Ini mendukung kelompok pasien diabetes sebagai analisis utama. Efek pada model yang di-fine-tune tidak diukur |
| K4 | Foundation model beku sudah cukup untuk skrining | Bukti CV ada, holdout belum | DINOv2-B beku + regresi logistik: 0,959 / 0,971, tanpa fine-tuning, GPU laptop 6 GB. Antara RETFound-Green (22 jt parameter) dan DINOv2-B (86 jt) belum ada bukti beda (CI mencakup 0). Dibanding EfficientNet-B0 fine-tuned penuh (pasien diabetes, CV): CNN unggul +0,006 per gambar dan +0,008 per pasien, tetapi CI memuat 0; jadi beda keduanya tidak terbukti, sementara biaya training CNN jauh lebih besar |
| — | Analisis sensitivitas pra-pemrosesan | Selesai | Crop, squash dan pad: belum ada bukti beda (\|Δ\| ≤ 0,0024; semua CI 95% mencakup 0) |

**Hasil holdout terhadap kontribusi:**
- **K4:** foundation model beku mencapai AUROC 0,953 per pasien di data uji pasien diabetes (0,960 di semua pasien), sesuai CV (0,958–0,959).
- **K2:** keunggulan F1 atas F0 tidak terkonfirmasi secara nyata di data uji (+0,007 dan +0,001, CI memuat 0), walaupun arahnya sama dengan CV.
- **CNN:** EfficientNet-B0 yang di-fine-tune lebih tinggi di data uji; per pasien beda nyata (+0,026). Ini baris sekunder, tidak mengubah model final, tetapi harus dilaporkan jujur.

Target AUROC 0,99 dari Pak Rifki belum tercapai. Tertinggi di data uji: F1-CNN 0,978 (pasien diabetes); model final 0,953 / 0,960. Langkah berikutnya: Grad-CAM/peta atensi dan checklist TRIPOD+AI.

## Langkah berikutnya (urut)

Semua dijalankan dari `C:\brset-fusion` setelah `pip install -r requirements.txt` (ada tambahan `timm==1.0.15`):

1. Smoke (sekitar 200 pasien, hanya cek error):
   ```sh
   python -m brset_fusion.run   --config config.local.yaml --preset configs/fm_smoke.yaml --stage schema
   python -m brset_fusion.run   --config config.local.yaml --preset configs/fm_smoke.yaml --stage split
   python -m brset_fusion.probe --config config.local.yaml --preset configs/fm_smoke.yaml
   ```
2. Pilot (sekitar 600 pasien diabetes): tiga perintah yang sama dengan `configs/fm_pilot.yaml`.
3. Data penuh, pasien diabetes: `configs/fm_diabetes_full.yaml` (seleksi model dengan 5-fold CV per pasien).
4. Data penuh, semua pasien: `configs/fm_all_full.yaml`.
5. Data uji, sekali saja di akhir, untuk daftar model final: `python -m brset_fusion.holdout --config config.local.yaml --preset configs/fm_diabetes_full.yaml`, lalu `configs/fm_all_full.yaml` (README bagian "Final holdout (once)"). Jangan jalankan `probe --stage holdout` untuk kedua preset penuh.

Sampel foto fundus (satu per grade ICDR, dari data latih saja):
```sh
python -m brset_fusion.samples --config config.local.yaml --preset configs/fm_all_full.yaml
```
Buka setiap foto di `figures\samples\`. Commit hanya bila tidak ada teks tercetak (nama, tanggal, id) atau ciri lain yang bisa mengenali orang. Kalau ada yang tidak lolos, jalankan ulang dengan `--overwrite --seed <angka lain>`. Peta sampel → image_id ada di `runs/<run>/samples_map.txt` (lokal saja, jangan di-commit).

Detail ada di README, bagian "Frozen foundation-model probes". Yang dikirim balik untuk dibahas hanya folder `reports/<run>/` (agregat).

## Catatan

- **Data sintetis** (`tests/synth.py`) hanya untuk menguji kode, karena agen tidak boleh membuka data BRSET (lisensi PhysioNet). Data sintetis bukan bagian dari penelitian dan tidak pernah masuk hasil.
- Data uji (15%) tidak dipakai untuk memilih model. Holdout menolak jalan sebelum seleksi CV selesai.
- Pertanyaan terbuka ke Pak Rifki: perlu tidak baseline CNN biasa (EfficientNet) pada split yang sama; rumusan pertanyaan penelitian yang baru.
