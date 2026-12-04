# mBRSET sebagai data validasi eksternal: akses, lisensi, isi, label

Ditulis 2026-12-04 dari halaman publik saja. Tidak ada file mBRSET yang diunduh atau dibuka. Yang tidak tertulis di halaman publik ditandai **belum diketahui** dan baru terlihat saat pemilik menjalankan `--dry-run`.

Protokol analisisnya ada di [`mbrset-protocol.md`](mbrset-protocol.md).

## Ringkasan untuk pemilik

- mBRSET v1.0 ada di PhysioNet dengan akses **credentialed**, lisensi dan DUA yang sama jenisnya dengan BRSET (PhysioNet Credentialed Health Data License 1.5.0 dan Data Use Agreement 1.5.0).
- **Perlu tanda tangan DUA baru.** DUA PhysioNet ditandatangani per proyek, jadi DUA BRSET tidak berlaku untuk mBRSET. Status credentialed dan pelatihan CITI "Data or Specimens Only Research" yang sudah dipakai untuk BRSET tetap berlaku selama belum kedaluwarsa. Langkahnya: login, buka halaman mBRSET, bagian Files, tanda tangani DUA.
- Labelnya memakai skala **ICDR 0–4**, sama dengan `DR_ICDR` di BRSET. Target referable = `final_icdr` ≥ 2 bisa dipakai langsung, tanpa konversi skala.
- Sekitar **281 dari 5.164 gambar tidak punya `final_icdr`** (kosong). Ini kasus yang tidak bisa dipetakan; perlakuannya diatur di protokol.

## Identitas dataset

| Hal | Isi | Sumber |
|---|---|---|
| Nama | mBRSET, a Mobile Brazilian Retinal Dataset | [PhysioNet](https://physionet.org/content/mbrset/1.0/) |
| Versi | 1.0, terbit 26 Juni 2024 (satu-satunya versi) | PhysioNet |
| DOI versi 1.0 | [10.13026/qxpd-1y65](https://doi.org/10.13026/qxpd-1y65) | PhysioNet |
| DOI versi terbaru | 10.13026/m10j-dj56 | PhysioNet |
| Sitasi dataset | Nakayama LF, Zago Ribeiro L, Restrepo D, Santos Barboza N, Dias Fiterman R, Vieira Sousa ML, Pereira ADA, Regatieri C, Malerbi FK, Andrade R. mBRSET, a Mobile Brazilian Retinal Dataset (version 1.0). PhysioNet; 2024. RRID:SCR_007345 | PhysioNet |
| Paper data | Wu C, Restrepo D, Nakayama LF, dkk. A portable retina fundus photos dataset for clinical, demographic, and diabetic retinopathy prediction. Sci Data. 2025;12:323. [doi:10.1038/s41597-025-04627-3](https://doi.org/10.1038/s41597-025-04627-3) | [PMC11846882](https://pmc.ncbi.nlm.nih.gov/articles/PMC11846882/) |
| Kode penulis | [github.com/luisnakayama/mBRSET](https://github.com/luisnakayama/mBRSET) (lisensi MIT untuk kode; README tidak memuat skema label) | GitHub |
| Proyek induk | BRSET v1.0.0; halaman mBRSET meminta BRSET ikut disitasi | PhysioNet |

## Akses dan lisensi

| Hal | Isi |
|---|---|
| Kebijakan akses | "Only credentialed users who sign the DUA can access the files." |
| Lisensi | PhysioNet Credentialed Health Data License 1.5.0 |
| DUA | PhysioNet Credentialed Health Data Use Agreement 1.5.0, ditandatangani untuk proyek mBRSET sendiri |
| Pelatihan | CITI Data or Specimens Only Research |
| Etik | IRB IPTAN, CAAE 64219922.3.0000.9667; persetujuan tertulis dari semua peserta |

Akibatnya untuk proyek ini, aturan data yang berlaku untuk BRSET berlaku juga untuk mBRSET: hanya pemilik yang mengunduh dan menjalankan, data di luar repo, hanya agregat yang keluar, dan baris label mBRSET tidak boleh masuk ke brief, log, atau commit.

## Ukuran dan isi

| Hal | Isi | Catatan |
|---|---|---|
| Gambar | 5.164 | PhysioNet dan paper |
| Pasien | 1.291, semuanya penyandang diabetes | Sekitar 4 gambar per pasien (5.164 / 1.291); angka per pasien tidak ditulis |
| Mata | kiri 2.584, kanan 2.580 | Tabel paper |
| Bidang pandang | "macula-centered or optic disc-centered"; tidak ada kolom yang membedakannya | PhysioNet |
| Kamera | Phelcom Eyer (genggam, berbasis ponsel Samsung Galaxy S10), 45°, dengan midriasis farmakologis | Dioperasikan tenaga non-medis terlatih |
| Tempat dan waktu | Itabuna Diabetes Campaign, Itabuna, Bahia, Brasil, November 2022 | |
| Format | JPEG dari Eyer cloud, tanpa preprocessing | PhysioNet menyebut 1600 × 1600 px; paper menyebut ukuran tersimpan bervariasi (tinggi 874–2.304, lebar 951–2.984 px) |
| Ukuran unduhan | **belum diketahui**: bagian Files hanya terlihat setelah login dan tanda tangan DUA | Perkiraan kasar dari jumlah dan resolusi gambar: beberapa GB |
| File label | `labels_mbrset.csv` (dipisah koma) | Nama folder gambar dan pola nama file **belum diketahui**; CLI menerima `--image-dir` |

## Kolom label

Dari daftar kolom di halaman PhysioNet dan Tabel 2 paper. CLI hanya membaca kolom bertanda "dibaca": empat untuk analisis primer, dan tiga lagi (`final_edema`, `sex`, `age`) untuk analisis sekunder kalau kolomnya ada.

| Kolom | Isi menurut dokumentasi | Dipakai |
|---|---|---|
| `patient` | id pasien (integer) | dibaca: unit pasien, bootstrap |
| `file` | id gambar / nama file (string) | dibaca: mencari file gambar |
| `final_icdr` | skor ICDR: 0 tanpa retinopati, 1 NPDR ringan, 2 NPDR sedang, 3 NPDR berat, 4 DR proliferatif **dan status pasca-laser** | dibaca: label acuan |
| `final_quality` | penilaian kualitas akhir, `yes` atau `no` (`yes` = cukup untuk penilaian klinis; 94,3% `yes`) | dibaca: kebijakan "ungradable → refer" |
| `final_artifacts` | ada artefak (fokus, iluminasi, debu), `yes` atau `no` (82,7% `yes`) | tidak dibaca |
| `final_edema` | edema makula, `yes` atau `no` (266 kosong) | dibaca: analisis sekunder, label referable termasuk edema makula |
| `sex` | 0 perempuan, 1 laki-laki (65,1% perempuan) | dibaca: subgrup deskriptif |
| `age` | usia dalam tahun (rata-rata 61,4) | dibaca: subgrup deskriptif, rentang < 50, 50–64, ≥ 65 |
| `laterality` | `Left` / `Right` | tidak dibaca |
| `dm_time`, `insulin`, `insulin_time`, `oraltreatment_dm`, `systemic_hypertension`, `insurance`, `educational_level`, `alcohol_consumption`, `smoking`, `obesity`, `vascular_disease`, `acute_myocardial_infarction`, `nephropathy`, `neuropathy`, `diabetic_foot` | data klinis dan demografis pasien | tidak dibaca |

Sebaran yang dilaporkan penulis (per gambar, dari 5.164):

| `final_icdr` | 0 | 1 | 2 | 3 | 4 | kosong |
|---|---|---|---|---|---|---|
| Gambar | 3.750 | 272 | 568 | 82 | 212 | 281 |

- Referable menurut target kita (`final_icdr` ≥ 2): 568 + 82 + 212 = 862 gambar, 17,6% dari 4.884 gambar yang bergrade.
- `final_quality`: `yes` 4.872, `no` 292, tidak ada yang kosong (tabel paper). Teks halaman PhysioNet menulis 4.833 gambar (94,3%) berkualitas baik; kedua sumber menyebut 94,3%, jadi salah satu hitungannya keliru. `final_edema`: `no` 4.472, `yes` 427, kosong 266.
- Angka di teks dan di tabel paper tidak sama persis (teks: 3.759 tanpa DR, 570 sedang, 4.885 bergrade; tabel: 3.750, 568, jumlah 4.884). Angka sebenarnya baru diketahui dari `--dry-run`.

## Siapa yang menilai label

- Dua oftalmolog spesialis retina dan vitreus menilai semua gambar dengan kriteria yang ditetapkan sebelumnya.
- Kalau grade DR keduanya berbeda, spesialis senior ketiga memutuskan (adjudikasi).
- Kesepakatan antar-penilai: weighted kappa 0,863 untuk ICDR dan 0,618 untuk edema makula.
- Definisi edema makula: eksudat atau penebalan dalam satu diameter diskus dari fovea.
- Protokol pelabelan yang dirujuk sama dengan BRSET (Nakayama dkk., [doi:10.31219/osf.io/puznm](https://doi.org/10.31219/osf.io/puznm)).

Perbedaan dengan BRSET yang penting untuk tafsir hasil: BRSET dinilai satu penilai; mBRSET dua penilai dengan adjudikasi. Kelompok penelitinya sama, jadi mBRSET bukan validasi oleh pihak yang sepenuhnya independen.

## Risiko yang perlu diketahui sebelum run

1. **Gambar tanpa grade (sekitar 281).** Halaman publik tidak menjelaskan sebabnya. Dugaan yang masuk akal: gambar tidak bisa dinilai. Kalau dugaan itu benar, metrik pada gambar bergrade lebih optimistis daripada pemakaian nyata. Karena itu protokol juga melaporkan kebijakan "ungradable → refer".
2. **Kolom `referable_dr`.** Tabel paper memuat `referable_dr` (ya 997, tidak 4.167), yang tidak ada di daftar kolom dan tidak didefinisikan. Jumlahnya tidak sama dengan `final_icdr` ≥ 2 (862), jadi definisinya lain, mungkin memasukkan edema makula. Kita **tidak memakai** kolom itu. Angka kita tidak bisa dibandingkan langsung dengan baseline penulis. Analisis sekunder memakai definisi kita sendiri yang tertulis: `final_icdr` ≥ 2 atau `final_edema` = yes.
3. **Grade 4 memuat status pasca-laser.** Mata yang sudah dilaser tanpa neovaskular aktif tetap grade 4. Di BRSET definisi grade 4 serupa (protokol yang sama), tetapi proporsinya bisa berbeda.
4. **Pergeseran domain yang disengaja.** Kamera genggam, gambar lebih sering berartefak (82,7%), dua bidang pandang per mata, dan gambar hampir persegi. Crop tengah yang di BRSET memotong tepi kiri-kanan foto hampir tidak memotong apa pun di mBRSET, jadi retina tampak lebih kecil di input model.
5. **Kode nilai belum pasti.** Dokumentasi menulis `yes`/`no` dan `Yes`/`No`; tabel menulis grade sebagai `0.0`…`4.0`. CLI menormalkan huruf besar-kecil dan `2.0` → `2`, dan berhenti sebelum lock kalau ada nilai lain.
6. **Dokumentasi PhysioNet menulis "labels_mbrset.csv"; repo GitHub memuat `dataframe_brsetmobile.csv`.** Kalau nama file di unduhan berbeda, pakai `--labels`.

## Cadangan: Messidor-2 dan IDRiD

Hanya ringkasan. Belum ada protokol atau kode untuk keduanya.

| | Messidor-2 | IDRiD (bagian Disease Grading) |
|---|---|---|
| Halaman | [adcis.net/en/third-party/messidor2](https://www.adcis.net/en/third-party/messidor2/) | [IEEE DataPort](https://ieee-dataport.org/open-access/indian-diabetic-retinopathy-image-dataset-idrid), doi:10.21227/H25W98 |
| Akses | Isi formulir (tujuan, institusi, negara); tautan unduh pribadi berlaku 7 hari | Open access; perlu akun IEEE gratis |
| Lisensi | Gratis untuk riset dan pendidikan; **dilarang menyalin, menyebarkan ulang, dan pemakaian komersial tanpa izin**; wajib menyebut "Kindly provided by the Messidor program partners" dan mengabari penulis tentang publikasi | Creative Commons Attribution 4.0 |
| Ukuran | 874 pemeriksaan, 1.748 gambar (satu gambar makula per mata); ada tabel pasangan gambar | 516 gambar (413 latih, 103 uji), unduhan 203 MB |
| Kamera | Topcon TRC NW6 non-midriatik, 45° (bagian Extension) | Kowa VX-10α, 50° (dari paper data, tidak dibuka ulang di sesi ini) |
| Label DR | **Tidak ada di rilis resmi.** Grade pihak ketiga: (a) grade adjudikasi ICDR 0–4 + DME + gradability dari Krause dkk. 2018 di [Kaggle](https://www.kaggle.com/datasets/google-brain/messidor2-dr-grades); (b) standar acuan referable DR dari Abràmoff dkk. Lisensi dan kolom keduanya **belum diverifikasi** (halaman Kaggle tidak terbaca di sesi ini) | Grade DR 0–4 dan risiko DME 0–2 per gambar; halaman tidak menulis standar skalanya (paper tantangan menyebut skala internasional; **belum diverifikasi** di sesi ini) |
| Pemetaan ke ICDR ≥ 2 | Langsung kalau memakai grade Krause dkk. (ICDR); gambar tidak gradable perlu aturan seperti di mBRSET | Langsung kalau grade 0–4 memang ICDR |
| Unit pasien | Ada lewat pasangan gambar per pemeriksaan (2 gambar) | **Tidak ada id pasien**: analisis per pasien dan fusi F1 tidak bisa dinilai |
| Catatan | Populasi Prancis, kamera meja: pergeseran domain berbeda dari mBRSET. Dipakai luas, jadi ada pembanding di literatur | Kecil (103 gambar uji; kalau 516 dipakai semua tetap kecil), India, satu kamera |

Urutan yang disarankan kalau mBRSET tidak cukup: Messidor-2 dulu (ada unit pasien, ada pembanding), IDRiD terakhir.
