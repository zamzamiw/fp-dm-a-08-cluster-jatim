# Dashboard Cluster Kesejahteraan Kabupaten/Kota Jawa Timur

Final Project Data Mining, Kelas B, Kelompok 01.
Analisis Cluster Kesejahteraan Kabupaten/Kota di Provinsi Jawa Timur Menggunakan K-Means sebagai Dasar Penentuan Prioritas Pembangunan Daerah.

## Isi repositori

| File/folder | Isi |
|---|---|
| `app.py` | Aplikasi Streamlit. Menjalankan ulang proses notebook dari dataset mentah: data preparation, seleksi variabel, K-Means k = 3, Ward, stabilitas bootstrap, validasi IPM, dan peta. |
| `dataset/` | 7 file CSV mentah dari BPS tahun 2025 (tanpa diolah). |
| `peta_jatim_kabkota.geojson` | Batas wilayah 38 kabupaten/kota Jawa Timur (GADM v4.0, dari repositori mahendrayudha/indonesia-geojson). Jika file ini tidak ada, aplikasi mengunduhnya otomatis. |
| `requirements.txt` | Library Python yang dibutuhkan. |

## Halaman aplikasi

1. Beranda: ringkasan hasil dan alur CRISP-DM
2. Data & Preparation: data mentah, masalah kualitas data, langkah persiapan
3. EDA: statistik deskriptif, distribusi, peringkat, korelasi, kabupaten vs kota
4. Seleksi Variabel (TPT): alasan TPT dikeluarkan dan analisis sensitivitas
5. Penentuan Jumlah Cluster: Elbow, Silhouette, DBI, CHI
6. Hasil Cluster: profil, heatmap Z-score, PCA, anggota cluster
7. Peta Sebaran: peta choropleth cluster dan indikator
8. Validasi & Stabilitas: konsistensi K-Means vs Ward, silhouette, bootstrap, validasi IPM
9. Wilayah Transisi: wilayah di perbatasan antar cluster

## Menjalankan di komputer sendiri

```
pip install -r requirements.txt
streamlit run app.py
```

Peta dibaca dari file `peta_jatim_kabkota.geojson` dan digambar langsung sebagai poligon, sehingga tidak membutuhkan basemap dari internet.

## Sumber data

- BPS Provinsi Jawa Timur: Persentase Penduduk Miskin, TPT, dan IPM menurut kabupaten/kota, 2025.
- BPS RI: [Metode Baru] UHH, HLS, RLS, dan Pengeluaran per Kapita Disesuaikan, 2025.
