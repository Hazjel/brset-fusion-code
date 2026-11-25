# EDA: karakteristik data, kelompok pasien `all`, target `DR_ICDR >= 2`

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

- Angka split test dibaca setelah holdout selesai (holdout_lock.json: attempt terakhir `completed`, 2026-11-22T14:29:53+00:00). Angka itu deskriptif saja dan tidak dipakai untuk memilih model, threshold atau pengaturan apa pun.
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
| **Jumlah pasien** | 7245 | 6775 | 470 | 8525 |
| **Usia (tahun)** (per pasien) | | | | |
| < 50 | 1395 (19.3%) | 1350 (19.9%) | 45 (9.6%) | 1610 (18.9%) |
| 50–64 | 1440 (19.9%) | 1320 (19.5%) | 120 (25.5%) | 1700 (19.9%) |
| ≥ 65 | 1975 (27.3%) | 1820 (26.9%) | 160 (34.0%) | 2335 (27.4%) |
| kosong atau tidak konsisten | 2430 (33.5%) | 2285 (33.7%) | 150 (31.9%) | 2880 (33.8%) |
| **Jenis kelamin** (per pasien) | | | | |
| perempuan | 4425 (61.1%) | 4205 (62.1%) | 215 (45.7%) | 5225 (61.3%) |
| laki-laki atau tidak konsisten | 2820 (38.9%) | 2565 (37.9%) | 255 (54.3%) | 3300 (38.7%) |
| **Gambar per pasien** (per pasien) | | | | |
| 1 | 680 (9.4%) | 615 (9.1%) | 65 (13.8%) | 805 (9.4%) |
| ≥ 2 | 6565 (90.6%) | 6160 (90.9%) | 405 (86.2%) | 7720 (90.6%) |
| **Kedua mata difoto** (per pasien) | | | | |
| ya | 6555 (90.5%) | 6150 (90.8%) | 405 (86.2%) | 7710 (90.4%) |
| tidak | 690 (9.5%) | 625 (9.2%) | 65 (13.8%) | 815 (9.6%) |
| **Derajat ICDR tertinggi** (per pasien) | | | | |
| 0 | 6705 (92.5%) | – | – | 7890 (92.6%) |
| 1 | 70 (1.0%) | – | – | 80 (0.9%) |
| 2 | 220 (3.0%) | – | – | 255 (3.0%) |
| 3 | 35 (0.5%) | – | – | 50 (0.6%) |
| 4 | 215 (3.0%) | – | – | 250 (2.9%) |

### Per gambar (kelas gambar: derajat ICDR gambar itu)

| Karakteristik | Total | Tidak referable | Referable | Semua (dengan test) |
|---|---|---|---|---|
| **Jumlah gambar** | 13830 | 13040 | 790 | 16265 |
| **Derajat ICDR** (per gambar) | | | | |
| 0 | 12905 (93.3%) | – | – | 15185 (93.4%) |
| 1 | 140 (1.0%) | – | – | 160 (1.0%) |
| 2 | 380 (2.7%) | – | – | 450 (2.8%) |
| 3 | 60 (0.4%) | – | – | 80 (0.5%) |
| 4 | 345 (2.5%) | – | – | 395 (2.4%) |
| **Usia (tahun)** (per gambar) | | | | |
| < 50 | 2700 (19.5%) | 2625 (20.1%) | 70 (8.9%) | 3115 (19.2%) |
| 50–64 | 2780 (20.1%) | 2570 (19.7%) | 205 (25.9%) | 3280 (20.2%) |
| ≥ 65 | 3745 (27.1%) | 3490 (26.8%) | 255 (32.3%) | 4425 (27.2%) |
| kosong atau tidak konsisten | 4610 (33.3%) | 4355 (33.4%) | 255 (32.3%) | 5445 (33.5%) |
| **Jenis kelamin** (per gambar) | | | | |
| perempuan | 8510 (61.5%) | 8160 (62.6%) | 350 (44.3%) | 10050 (61.8%) |
| laki-laki atau tidak konsisten | 5320 (38.5%) | 4880 (37.4%) | 440 (55.7%) | 6215 (38.2%) |
| **Kamera** (per gambar) | | | | |
| Canon CR | 8985 (65.0%) | 8490 (65.1%) | 495 (62.7%) | 10590 (65.1%) |
| NIKON NF5050 | 4845 (35.0%) | 4550 (34.9%) | 295 (37.3%) | 5675 (34.9%) |
| **Mata** (per gambar) | | | | |
| kanan | 6900 (49.9%) | 6500 (49.8%) | 395 (50.0%) | 8105 (49.8%) |
| kiri | 6930 (50.1%) | 6540 (50.2%) | 390 (49.4%) | 8165 (50.2%) |
| **Kualitas: focus** (per gambar) | | | | |
| kurang (0 atau 2) | 455 (3.3%) | 440 (3.4%) | 15 (1.9%) | 545 (3.4%) |
| 1 (memadai) | 13375 (96.7%) | 12605 (96.7%) | 770 (97.5%) | 15725 (96.7%) |
| **Kualitas: illumination** (per gambar) | | | | |
| *kolom kelas: tidak dibagi per kelas karena satu kelas terlalu kecil* | | | | |
| 1 (memadai) | 13760 (99.5%) | – | – | 16180 (99.5%) |
| 2 (kurang) | 70 (0.5%) | – | – | 85 (0.5%) |
| **Kualitas: image_field** (per gambar) | | | | |
| 1 (memadai) | 12635 (91.4%) | 11900 (91.3%) | 735 (93.0%) | 14865 (91.4%) |
| 2 (kurang) | 1195 (8.6%) | 1145 (8.8%) | 55 (7.0%) | 1400 (8.6%) |
| **Kualitas: artifacts** (per gambar) | | | | |
| *kolom kelas: tidak dibagi per kelas karena satu kelas terlalu kecil* | | | | |
| 1 (memadai) | 13785 (99.7%) | – | – | 16210 (99.7%) |
| 2 (kurang) | 45 (0.3%) | – | – | 55 (0.3%) |
| **Kualitas: minimal satu label kurang** (per gambar) | | | | |
| ya | 1685 (12.2%) | 1610 (12.3%) | 70 (8.9%) | 1990 (12.2%) |
| tidak | 12145 (87.8%) | 11430 (87.7%) | 715 (90.5%) | 14280 (87.8%) |
| **Data kosong: diabetes_time** (per gambar) | | | | |
| kosong | 12180 (88.1%) | 11755 (90.1%) | 425 (53.8%) | 14360 (88.3%) |
| terisi | 1650 (11.9%) | 1290 (9.9%) | 365 (46.2%) | 1905 (11.7%) |
| **Data kosong: insulin_use** (per gambar) | | | | |
| kosong | 12365 (89.4%) | 11920 (91.4%) | 445 (56.3%) | 14550 (89.5%) |
| terisi | 1465 (10.6%) | 1120 (8.6%) | 345 (43.7%) | 1715 (10.5%) |

### Isi kategori gabungan

- usia (per pasien, pengembangan): `kosong atau tidak konsisten` = kosong, tidak konsisten
- usia (per pasien, semua): `kosong atau tidak konsisten` = kosong, tidak konsisten
- jenis kelamin (per pasien, pengembangan): `laki-laki atau tidak konsisten` = laki-laki, tidak konsisten
- jenis kelamin (per pasien, semua): `laki-laki atau tidak konsisten` = laki-laki, tidak konsisten
- gambar per pasien (per pasien, pengembangan): `≥ 2` = 2, 3 atau lebih
- gambar per pasien (per pasien, semua): `≥ 2` = 2, 3 atau lebih
- usia (per gambar, pengembangan): `kosong atau tidak konsisten` = kosong, tidak konsisten
- usia (per gambar, semua): `kosong atau tidak konsisten` = kosong, tidak konsisten
- jenis kelamin (per gambar, pengembangan): `laki-laki atau tidak konsisten` = laki-laki, tidak konsisten
- jenis kelamin (per gambar, semua): `laki-laki atau tidak konsisten` = laki-laki, tidak konsisten
- kualitas: focus (per gambar, pengembangan): `kurang (0 atau 2)` = 0 (kurang), 2 (kurang)
- kualitas: focus (per gambar, semua): `kurang (0 atau 2)` = 0 (kurang), 2 (kurang)

Data kosong untuk usia: baris "kosong" pada Usia (atau gabungannya). Median usia pasien di data pengembangan (dari usia yang tercatat pada gambar pasien itu): 61 tahun (dibulatkan ke tahun). Usia terkecil dan terbesar tidak ditulis, karena masing-masing adalah usia satu orang.

## Per split

Split dibuat per pasien dan distratifikasi menurut status referable pasien, jadi proporsi referable seharusnya hampir sama di semua split. Angka split test dibaca setelah holdout selesai (holdout_lock.json: attempt terakhir `completed`, 2026-11-22T14:29:53+00:00). Angka itu deskriptif saja dan tidak dipakai untuk memilih model, threshold atau pengaturan apa pun.

| Split | Gambar | Pasien | Gambar referable | Pasien referable |
|---|---|---|---|---|
| train | 11395 | 5965 | 645 (5.7%) | 390 (6.5%) |
| val_a | 1215 | 640 | 65 (5.3%) | 40 (6.2%) |
| val_b | 1225 | 640 | 75 (6.1%) | 40 (6.2%) |
| test | 2435 | 1280 | 135 (5.5%) | 85 (6.6%) |
