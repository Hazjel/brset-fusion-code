# EDA: karakteristik data, kelompok pasien `diabetes`, target `DR_ICDR >= 2`

Dibuat oleh `python -m brset_fusion.eda`; jangan diedit manual. Agregat saja: tidak ada id, nama file, tanggal atau usia per orang.

## Aturan sel kecil

Tidak ada angka yang disembunyikan di laporan ini. Sebagai gantinya ada dua langkah:

1. **Kategori digabung** sampai setiap sel mewakili minimal 10 pasien: jumlah di data pengembangan, tiap kelasnya (referable dan tidak referable), jumlah di split test (kolom "Semua" dikurangi kolom "Total") dan kolom "Semua" sendiri.
2. **Semua angka hitungan dibulatkan ke kelipatan 5 terdekat**, supaya tidak ada angka kecil yang bisa dihitung balik dari selisih atau jumlah angka lain. Tiap angka dibulatkan sendiri, jadi jumlah baris bisa berbeda sedikit dari totalnya. Persentase dihitung dari angka yang sudah dibulatkan.

Rincian langkah 1:

- Rentang usia, derajat ICDR dan jumlah gambar per pasien digabung dengan tetangganya (misalnya `< 50` dan `50–64` menjadi `< 65`). Kategori lain digabung dengan kategori kecil lain atau dengan kategori terkecil.
- Label gabungan menyebut isinya, misalnya `laki-laki atau tidak konsisten` atau `kurang (0 atau 2)`. Gabungan lebih dari 3 kategori dipendekkan (`A atau 3 kategori lain`). Isi lengkap tiap gabungan ada di "Isi kategori gabungan".
- Tabel per gambar memakai kategori gabungan yang sama dengan tabel per pasien, dan tiap selnya berasal dari minimal 10 pasien.
- Kolom "Semua" memakai kategori kolom "Total", digabung lebih jauh kalau jumlah test-nya kecil.
- Split `val_a` dan `val_b` ditulis sebagai satu baris `validasi` kalau salah satunya punya sel kecil.
- **Versi total saja.** Kalau sebuah tabel tidak bisa diterbitkan dengan kolom per kelas (satu kelas terlalu kecil, sehingga semua kategorinya harus digabung), tabel itu dicoba sekali lagi tanpa kolom per kelas: penggabungan hanya memakai kolom "Total", jumlah test dan kolom "Semua". Kolom kelasnya ditulis "–", dengan catatan "tidak dibagi per kelas karena satu kelas terlalu kecil".
- Kalau versi itu pun gagal (dengan semua kategori digabung masih ada sel di bawah 10 pasien, atau setelah penggabungan tinggal satu kategori), tabel itu tidak diterbitkan dan diganti satu kalimat.
- Kategori teratas jumlah gambar per pasien selalu ditulis terbuka (misalnya `≥ 2`), jadi laporan tidak menyebut jumlah gambar terbanyak per pasien.

Sebelum laporan ini ditulis, perintahnya memeriksa dengan aritmetika interval apakah angka-angka yang terbit, sendiri atau bersama laporan kelompok pasien satunya, hanya cocok dengan satu hitungan dari 1 sampai 9 (dari baris dan totalnya, selisih test, atau selisih antar-kelompok); kalau ada, laporan tidak ditulis.

Keterbatasan: penggabungan kategori dan pembulatan mengurangi kemungkinan angka kecil dihitung balik, tetapi tidak menjamin mutlak terhadap semua kombinasi angka yang terbit.

## Catatan

- Angka split test dibaca setelah holdout selesai (holdout_lock.json: attempt terakhir `completed`, 2026-11-22T14:21:07+00:00). Angka itu deskriptif saja dan tidak dipakai untuk memilih model, threshold atau pengaturan apa pun.
- Tiap tabel menulis unitnya (`unit`: pasien atau gambar) dan punya dua bagian: `dev` = data pengembangan (train + val_a + val_b) dan `all` ("semua") = data pengembangan + split test. Bagian `dev` dihitung dari baris pengembangan saja: kategori dan jumlahnya tidak bergantung pada baris split test. Hanya baris `test` di tabel per split dan bagian `all` yang memakai baris split test.
- Aturan sel kecil, langkah 1: tidak ada angka yang disembunyikan. Kategori digabung sampai setiap sel mewakili minimal 10 pasien: sel pengembangan, tiap kelasnya (referable dan tidak referable), sel test ("semua" dikurangi pengembangan) dan sel "semua". Rentang usia, derajat ICDR dan jumlah gambar digabung dengan tetangganya; kategori lain digabung dengan kategori kecil lain atau dengan kategori terkecil. Label gabungan menyebut isinya (`laki-laki atau tidak konsisten`, `kurang (0 atau 2)`); gabungan lebih dari 3 kategori dipendekkan. `merged` menulis isi tiap gabungan.
- Aturan sel kecil, langkah 2: semua angka hitungan dibulatkan ke kelipatan 5 terdekat, masing-masing sendiri (sel, total kolom, jumlah pasien, jumlah gambar, baris per split), supaya tidak ada angka kecil yang bisa dihitung balik dari selisih atau jumlah angka lain. Karena itu jumlah baris bisa berbeda sedikit dari totalnya. Persentase dihitung dari angka yang sudah dibulatkan.
- Usia, jenis kelamin, ICDR dan referable dihitung per pasien dan per gambar dengan kategori gabungan yang sama. Pada tabel per gambar, sel dihitung dalam pasien: minimal 10 pasien pemilik gambar di sel itu. `tidak konsisten` adalah nilai per pasien: di tabel per gambar, gabungan yang menyebutnya tidak berisi gambar dari kategori itu.
- Versi total saja: kalau sebuah tabel tidak bisa diterbitkan dengan kolom per kelas (satu kelas terlalu kecil, sehingga semua kategorinya harus digabung), tabel itu dicoba sekali lagi tanpa kolom per kelas. Penggabungan lalu hanya memakai sel total, sel test dan sel "semua" (masing-masing minimal 10 pasien). Selnya hanya berisi `n`, dan `note.classes` menulis "tidak dibagi per kelas karena satu kelas terlalu kecil".
- Bagian `all` memakai kategori bagian `dev`, digabung lebih jauh kalau sel test-nya kecil, jadi kategorinya bisa lebih sedikit.
- Kalau versi total saja pun gagal (dengan semua kategori digabung masih ada sel di bawah 10 pasien, atau setelah penggabungan tinggal satu kategori), tabel (atau bagian) itu tidak diterbitkan dan `note` menulis alasannya. Kategori teratas jumlah gambar per pasien selalu ditulis terbuka (`≥ 2`), jadi laporan tidak menyebut jumlah gambar terbanyak. `class_columns` = false berarti salah satu kelas pasien di data pengembangan di bawah 10, sehingga tidak ada kolom per kelas.
- Pasien referable = pasien dengan minimal satu gambar referable. ICDR per pasien = derajat tertinggi di antara gambar pasien itu. Nilai usia dan jenis kelamin pasien = nilai yang tercatat pada gambarnya; gambar tanpa nilai diabaikan, `kosong` = tidak ada gambar yang mencatatnya, `tidak konsisten` = gambar pasien itu mencatat nilai berbeda (untuk usia: rentang berbeda). Kategori tanpa anggota tidak ditampilkan.
- Label kualitas "memadai" = nilai di schema.quality_adequate (definisi tahap 4, stage4.quality_flags); nilai lain, termasuk kosong, dihitung "kurang".

## Tabel 1. Karakteristik data pengembangan (train + val_a + val_b)

Isi sel: jumlah, dibulatkan ke kelipatan 5 (persen dari jumlah di kolom itu). Kolom "Tidak referable" dan "Referable" membagi kolom "Total". Kolom "Semua" = data pengembangan + split test. "–" = tabel itu tidak dibagi per kelas, atau kategori itu digabung dengan kategori lain di kolom tersebut.

### Per pasien (kelas pasien: referable kalau ada satu gambar referable)

| Karakteristik | Total | Tidak referable | Referable | Semua (dengan test) |
|---|---|---|---|---|
| **Jumlah pasien** | 1145 | 845 | 295 | 1345 |
| **Usia (tahun)** (per pasien) | | | | |
| < 50 atau tidak konsisten | 250 (21.8%) | 210 (24.9%) | 40 (13.6%) | 295 (21.9%) |
| 50–64 | 330 (28.8%) | 215 (25.4%) | 115 (39.0%) | 380 (28.3%) |
| ≥ 65 | 565 (49.3%) | 425 (50.3%) | 145 (49.2%) | 670 (49.8%) |
| **Jenis kelamin** (per pasien) | | | | |
| perempuan | 685 (59.8%) | 535 (63.3%) | 155 (52.5%) | 815 (60.6%) |
| laki-laki atau tidak konsisten | 460 (40.2%) | 315 (37.3%) | 145 (49.2%) | 530 (39.4%) |
| **Gambar per pasien** (per pasien) | | | | |
| 1 | 100 (8.7%) | 60 (7.1%) | 40 (13.6%) | 115 (8.6%) |
| ≥ 2 | 1045 (91.3%) | 785 (92.9%) | 260 (88.1%) | 1230 (91.4%) |
| **Kedua mata difoto** (per pasien) | | | | |
| ya | 1045 (91.3%) | 785 (92.9%) | 260 (88.1%) | 1230 (91.4%) |
| tidak | 100 (8.7%) | 60 (7.1%) | 40 (13.6%) | 115 (8.6%) |
| **Derajat ICDR tertinggi** (per pasien) | | | | |
| 0 | 805 (70.3%) | – | – | – |
| 1 | 45 (3.9%) | – | – | – |
| 2 | 140 (12.2%) | – | – | 160 (11.9%) |
| 3 | 30 (2.6%) | – | – | – |
| 4 | 130 (11.4%) | – | – | – |
| 0–1 | – | – | – | 995 (74.0%) |
| 3–4 | – | – | – | 185 (13.8%) |

### Per gambar (kelas gambar: derajat ICDR gambar itu)

| Karakteristik | Total | Tidak referable | Referable | Semua (dengan test) |
|---|---|---|---|---|
| **Jumlah gambar** | 2190 | 1700 | 490 | 2580 |
| **Derajat ICDR** (per gambar) | | | | |
| 0 | 1610 (73.5%) | – | – | – |
| 1 | 85 (3.9%) | – | – | – |
| 2 | 245 (11.2%) | – | – | 290 (11.2%) |
| 3 | 45 (2.1%) | – | – | – |
| 4 | 200 (9.1%) | – | – | – |
| 0–1 | – | – | – | 1995 (77.3%) |
| 3–4 | – | – | – | 295 (11.4%) |
| **Usia (tahun)** (per gambar) | | | | |
| < 50 atau tidak konsisten | 490 (22.4%) | 425 (25.0%) | 65 (13.3%) | 575 (22.3%) |
| 50–64 | 625 (28.5%) | 430 (25.3%) | 195 (39.8%) | 725 (28.1%) |
| ≥ 65 | 1075 (49.1%) | 845 (49.7%) | 230 (46.9%) | 1275 (49.4%) |
| **Jenis kelamin** (per gambar) | | | | |
| perempuan | 1320 (60.3%) | 1070 (62.9%) | 250 (51.0%) | 1570 (60.9%) |
| laki-laki atau tidak konsisten | 870 (39.7%) | 630 (37.1%) | 240 (49.0%) | 1010 (39.1%) |
| **Kamera** (per gambar) | | | | |
| *kolom kelas: tidak dibagi per kelas karena satu kelas terlalu kecil* | | | | |
| *semua (dengan test): tidak diterbitkan: setelah penggabungan tinggal satu kategori* | | | | |
| Canon CR | 2145 (97.9%) | – | – | – |
| NIKON NF5050 | 40 (1.8%) | – | – | – |
| **Mata** (per gambar) | | | | |
| kanan | 1095 (50.0%) | 845 (49.7%) | 245 (50.0%) | 1290 (50.0%) |
| kiri | 1095 (50.0%) | 850 (50.0%) | 245 (50.0%) | 1290 (50.0%) |
| **Kualitas: focus** (per gambar) | | | | |
| *kolom kelas: tidak dibagi per kelas karena satu kelas terlalu kecil* | | | | |
| 1 (memadai) | 2115 (96.6%) | – | – | 2490 (96.5%) |
| 2 (kurang) | 75 (3.4%) | – | – | – |
| kurang (0 atau 2) | – | – | – | 90 (3.5%) |
| **Kualitas: illumination** (per gambar) | | | | |
| *data pengembangan: tidak diterbitkan: setelah penggabungan tinggal satu kategori* | | | | |
| *semua (dengan test): tidak diterbitkan: setelah penggabungan tinggal satu kategori* | | | | |
| **Kualitas: image_field** (per gambar) | | | | |
| *semua (dengan test): tidak diterbitkan: setelah penggabungan tinggal satu kategori* | | | | |
| 1 (memadai) | 2095 (95.7%) | 1620 (95.3%) | 475 (96.9%) | – |
| 2 (kurang) | 95 (4.3%) | 80 (4.7%) | 15 (3.1%) | – |
| **Kualitas: artifacts** (per gambar) | | | | |
| *data pengembangan: tidak diterbitkan: setelah penggabungan tinggal satu kategori* | | | | |
| *semua (dengan test): tidak diterbitkan: setelah penggabungan tinggal satu kategori* | | | | |
| **Kualitas: minimal satu label kurang** (per gambar) | | | | |
| ya | 170 (7.8%) | 150 (8.8%) | 25 (5.1%) | 200 (7.8%) |
| tidak | 2015 (92.0%) | 1550 (91.2%) | 465 (94.9%) | 2380 (92.2%) |
| **Data kosong: diabetes_time** (per gambar) | | | | |
| kosong | 590 (26.9%) | 460 (27.1%) | 130 (26.5%) | 670 (26.0%) |
| terisi | 1600 (73.1%) | 1235 (72.6%) | 360 (73.5%) | 1905 (73.8%) |
| **Data kosong: insulin_use** (per gambar) | | | | |
| kosong | 750 (34.2%) | 600 (35.3%) | 150 (30.6%) | 865 (33.5%) |
| terisi | 1435 (65.5%) | 1095 (64.4%) | 340 (69.4%) | 1710 (66.3%) |

### Isi kategori gabungan

- usia (per pasien, pengembangan): `< 50 atau tidak konsisten` = < 50, tidak konsisten
- usia (per pasien, semua): `< 50 atau tidak konsisten` = < 50, tidak konsisten
- jenis kelamin (per pasien, pengembangan): `laki-laki atau tidak konsisten` = laki-laki, tidak konsisten
- jenis kelamin (per pasien, semua): `laki-laki atau tidak konsisten` = laki-laki, tidak konsisten
- gambar per pasien (per pasien, pengembangan): `≥ 2` = 2, 3 atau lebih
- gambar per pasien (per pasien, semua): `≥ 2` = 2, 3 atau lebih
- ICDR tertinggi (per pasien, semua): `0–1` = 0, 1
- ICDR tertinggi (per pasien, semua): `3–4` = 3, 4
- ICDR (per gambar, semua): `0–1` = 0, 1
- ICDR (per gambar, semua): `3–4` = 3, 4
- usia (per gambar, pengembangan): `< 50 atau tidak konsisten` = < 50, tidak konsisten
- usia (per gambar, semua): `< 50 atau tidak konsisten` = < 50, tidak konsisten
- jenis kelamin (per gambar, pengembangan): `laki-laki atau tidak konsisten` = laki-laki, tidak konsisten
- jenis kelamin (per gambar, semua): `laki-laki atau tidak konsisten` = laki-laki, tidak konsisten
- kualitas: focus (per gambar, semua): `kurang (0 atau 2)` = 0 (kurang), 2 (kurang)

Data kosong untuk usia: baris "kosong" pada Usia (atau gabungannya). Median usia pasien di data pengembangan (dari usia yang tercatat pada gambar pasien itu): 64 tahun (dibulatkan ke tahun). Usia terkecil dan terbesar tidak ditulis, karena masing-masing adalah usia satu orang.

## Per split

Split dibuat per pasien dan distratifikasi menurut status referable pasien, jadi proporsi referable seharusnya hampir sama di semua split. Angka split test dibaca setelah holdout selesai (holdout_lock.json: attempt terakhir `completed`, 2026-11-22T14:21:07+00:00). Angka itu deskriptif saja dan tidak dipakai untuk memilih model, threshold atau pengaturan apa pun.

| Split | Gambar | Pasien | Gambar referable | Pasien referable |
|---|---|---|---|---|
| train | 1795 | 940 | 400 (22.3%) | 245 (26.1%) |
| val_a | 200 | 100 | 50 (25.0%) | 25 (25.0%) |
| val_b | 195 | 100 | 40 (20.5%) | 25 (25.0%) |
| test | 390 | 200 | 95 (24.4%) | 50 (25.0%) |
