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
| `.streamlit/config.toml` | Tema warna dan pengaturan server (mengaktifkan folder `static/`). |
| `static/fonts/` | Huruf Plus Jakarta Sans (lisensi SIL Open Font License, dari paket @fontsource). |
| `static/bg.jpg` | Latar belakang orisinal (siluet peta Jawa Timur yang diburamkan) untuk efek glassmorphism. |

## Halaman aplikasi

| Kelompok | Halaman | Isi |
|---|---|---|
| Dashboard | Dashboard | Interaktif: sorot cluster (KPI, peta, donat, dan posisi indikator ikut berubah), profil per kabupaten/kota, daftar wilayah transisi |
| Data | Data dan persiapan | Data mentah, masalah kualitas data, langkah persiapan |
| Data | Eksplorasi data | Statistik, sebaran, peringkat, korelasi, kabupaten vs kota |
| Data | Seleksi variabel | Alasan TPT dikeluarkan dan analisis sensitivitas |
| Model | Jumlah cluster | Elbow, Silhouette, DBI, CHI |
| Model | Hasil cluster | Profil, Z-score, PCA, anggota cluster |
| Model | Validasi | K-Means vs Ward, silhouette per wilayah, bootstrap, validasi IPM |
| Wilayah | Peta sebaran | Peta cluster dan peta tiap indikator |
| Wilayah | Wilayah transisi | Wilayah di perbatasan antar cluster |

## Menjalankan di komputer sendiri

```
pip install -r requirements.txt
streamlit run app.py
```

Peta dibaca dari file `peta_jatim_kabkota.geojson` dan digambar langsung sebagai poligon, sehingga tidak membutuhkan basemap dari internet.

## Sumber data

- BPS Provinsi Jawa Timur: Persentase Penduduk Miskin, TPT, dan IPM menurut kabupaten/kota, 2025.
- BPS RI: [Metode Baru] UHH, HLS, RLS, dan Pengeluaran per Kapita Disesuaikan, 2025.
