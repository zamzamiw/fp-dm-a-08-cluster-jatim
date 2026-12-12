"""
Dashboard Streamlit - FP Data Mining Kelas B Kelompok 01
Analisis Cluster Kesejahteraan Kabupaten/Kota di Provinsi Jawa Timur Menggunakan K-Means
sebagai Dasar Penentuan Prioritas Pembangunan Daerah.

Aplikasi ini menjalankan ulang proses yang sama dengan notebook (FP-DM-B-01-KODEPROGRAM-1.ipynb)
langsung dari dataset mentah BPS di folder dataset/, sehingga angka yang tampil konsisten dengan laporan.
"""
import json
import os
import urllib.request

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from scipy.cluster.hierarchy import linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score,
                             silhouette_samples, silhouette_score)
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title='Atlas Kesejahteraan Jawa Timur', page_icon=':material/map:', layout='wide', initial_sidebar_state='expanded')

# ----------------------------------------------------------------------------- konstanta
BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, 'dataset')
PREFIX = 'FP-DM-B-01-DATASET'
FILES = {
    'P0': f'{PREFIX}-1-P0.csv', 'TPT': f'{PREFIX}-2-TPT.csv', 'UHH': f'{PREFIX}-3-UHH.csv',
    'HLS': f'{PREFIX}-4-HLS.csv', 'RLS': f'{PREFIX}-5-RLS.csv',
    'PENGELUARAN': f'{PREFIX}-6-PENGELUARAN.csv', 'IPM': f'{PREFIX}-7-IPM.csv',
}
INDIKATOR_6 = ['P0', 'TPT', 'UHH', 'HLS', 'RLS', 'PENGELUARAN']
FITUR = ['P0', 'UHH', 'HLS', 'RLS', 'PENGELUARAN']
KET = {
    'P0': 'Persentase penduduk miskin (%)', 'TPT': 'Tingkat pengangguran terbuka (%)',
    'UHH': 'Umur harapan hidup (tahun)', 'HLS': 'Harapan lama sekolah (tahun)',
    'RLS': 'Rata-rata lama sekolah (tahun)', 'PENGELUARAN': 'Pengeluaran per kapita (ribu Rp/tahun)',
    'IPM': 'Indeks Pembangunan Manusia',
}
RANDOM_STATE, K = 42, 3
NAMA_CLUSTER = {1: 'Prioritas Pembangunan', 2: 'Menengah', 3: 'Sejahtera Tinggi'}
WARNA = {'Prioritas Pembangunan': '#d1495b', 'Menengah': '#edae49', 'Sejahtera Tinggi': '#2e8b57'}
URUTAN = list(WARNA)
URUTAN_KAB = ['Pacitan', 'Ponorogo', 'Trenggalek', 'Tulungagung', 'Blitar', 'Kediri', 'Malang', 'Lumajang', 'Jember',
              'Banyuwangi', 'Bondowoso', 'Situbondo', 'Probolinggo', 'Pasuruan', 'Sidoarjo', 'Mojokerto', 'Jombang',
              'Nganjuk', 'Madiun', 'Magetan', 'Ngawi', 'Bojonegoro', 'Tuban', 'Lamongan', 'Gresik', 'Bangkalan',
              'Sampang', 'Pamekasan', 'Sumenep']
URUTAN_KOTA = ['Kediri', 'Blitar', 'Malang', 'Probolinggo', 'Pasuruan', 'Mojokerto', 'Madiun', 'Surabaya', 'Batu']
KODE_BPS = {f'Kabupaten {n}': str(3501 + i) for i, n in enumerate(URUTAN_KAB)}
KODE_BPS.update({f'Kota {n}': str(3571 + i) for i, n in enumerate(URUTAN_KOTA)})
GEOJSON_URL = ('https://raw.githubusercontent.com/mahendrayudha/indonesia-geojson/main/Jawa%20Timur/'
               'Kabupaten-Kota%20(Provinsi%20Jawa%20Timur)/Kabupaten-Kota%20(Provinsi%20Jawa%20Timur).geojson')


# ----------------------------------------------------------------------------- pipeline (sama dengan notebook)
def baca_bps(nama_file):
    path = os.path.join(DATA_DIR, nama_file)
    with open(path, encoding='utf-8-sig') as f:
        header = [next(f) for _ in range(3)]
    df = pd.read_csv(path, header=None, skiprows=3, names=['wilayah', 'nilai'], dtype=str, encoding='utf-8-sig')
    df['wilayah'] = df['wilayah'].str.strip()
    df['nilai'] = df['nilai'].str.strip()
    return df, header[2].strip().strip(',')


def ambil_blok_provinsi(df, nama_provinsi='JAWA TIMUR'):
    posisi = df.index[df['wilayah'].str.upper() == nama_provinsi]
    awal = posisi[0] + 1
    sisa = df.loc[awal:]
    berikut = sisa.index[sisa['wilayah'].str.isupper()]
    akhir = berikut[0] if len(berikut) else df.index[-1] + 1
    return df.loc[awal:akhir - 1].copy()


def nama_baku(nama):
    nama = ' '.join(nama.split())
    return nama if nama.startswith(('Kabupaten ', 'Kota ')) else 'Kabupaten ' + nama


@st.cache_data
def muat_data():
    raw, info = {}, []
    for kode, nama_file in FILES.items():
        df, tahun = baca_bps(nama_file)
        raw[kode] = df
        info.append({'indikator': kode, 'file': nama_file, 'tahun_data': tahun, 'jumlah_baris': len(df),
                     'nilai_kosong_(-)': int((df['nilai'] == '-').sum())})
    jatim = {}
    for kode in FILES:
        if kode in ['UHH', 'HLS', 'RLS', 'PENGELUARAN']:
            jatim[kode] = ambil_blok_provinsi(raw[kode])
        else:
            jatim[kode] = raw[kode][raw[kode]['wilayah'].str.lower() != 'jawa timur'].copy()
        jatim[kode]['nama_wilayah'] = jatim[kode]['wilayah'].apply(nama_baku)
        jatim[kode]['nilai'] = pd.to_numeric(jatim[kode]['nilai'].replace('-', np.nan), errors='coerce')
    data = None
    for kode in FILES:
        bagian = jatim[kode][['nama_wilayah', 'nilai']].rename(columns={'nilai': kode})
        data = bagian if data is None else data.merge(bagian, on='nama_wilayah', how='inner', validate='one_to_one')
    data.insert(1, 'kode_bps', data['nama_wilayah'].map(KODE_BPS))
    data.insert(2, 'tipe', np.where(data['nama_wilayah'].str.startswith('Kota '), 'Kota', 'Kabupaten'))
    langkah = pd.DataFrame([
        {'Langkah': '1. Pisahkan blok Jawa Timur dari 4 tabel nasional', 'Sebelum': f"{len(raw['UHH'])} baris", 'Sesudah': f"{len(jatim['UHH'])} baris"},
        {'Langkah': '2. Buang baris agregat "Jawa Timur" (P0, TPT, IPM)', 'Sebelum': f"{len(raw['P0'])} baris", 'Sesudah': f"{len(jatim['P0'])} baris"},
        {'Langkah': '3. Seragamkan nama ("Kabupaten X"/"Kota X")', 'Sebelum': 'format berbeda', 'Sesudah': '38 nama identik'},
        {'Langkah': '4. Konversi teks ke angka, "-" ke NaN', 'Sebelum': 'teks', 'Sesudah': f"{int(data[list(FILES)].isna().sum().sum())} nilai kosong"},
        {'Langkah': '5. Gabungkan 7 tabel (inner join, satu-ke-satu)', 'Sebelum': '7 tabel', 'Sesudah': f'{data.shape[0]} baris × {len(FILES)} indikator'},
    ])
    return data, pd.DataFrame(info), raw, langkah


def evaluasi_k(X, k_range=range(2, 9)):
    hasil = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=50, random_state=RANDOM_STATE)
        lab = km.fit_predict(X)
        hasil.append({'k': k, 'inertia': km.inertia_, 'silhouette': silhouette_score(X, lab),
                      'DBI': davies_bouldin_score(X, lab), 'CHI': calinski_harabasz_score(X, lab),
                      'ukuran_cluster': str(sorted(np.bincount(lab).tolist(), reverse=True))})
    return pd.DataFrame(hasil)


def urut_label(lab, p0):
    rata = pd.Series(p0).groupby(lab).mean().sort_values(ascending=False)
    peta = {c: i + 1 for i, c in enumerate(rata.index)}
    return np.array([peta[x] for x in lab])


@st.cache_data
def jalankan_model():
    data, _, _, _ = muat_data()
    data = data.copy()
    p0 = data['P0'].values

    # Sensitivitas TPT
    X6 = StandardScaler().fit_transform(data[INDIKATOR_6])
    scaler = StandardScaler()
    X = scaler.fit_transform(data[FITUR])
    ev6, ev5 = evaluasi_k(X6), evaluasi_k(X)
    lab6 = KMeans(K, n_init=50, random_state=RANDOM_STATE).fit_predict(X6)
    ward6 = AgglomerativeClustering(K, linkage='ward').fit_predict(X6)

    # Model final
    kmeans = KMeans(n_clusters=K, n_init=50, random_state=RANDOM_STATE).fit(X)
    label = urut_label(kmeans.labels_, p0)
    ward = urut_label(AgglomerativeClustering(n_clusters=K, linkage='ward').fit_predict(X), p0)
    r6 = urut_label(lab6, p0)
    data['cluster'] = label
    data['label'] = data['cluster'].map(NAMA_CLUSTER)
    data['silhouette'] = silhouette_samples(X, label)
    data['berpindah_tanpa_TPT'] = r6 != label
    data['kategori_IPM'] = pd.cut(data['IPM'], [0, 60, 70, 80, 101], right=False,
                                  labels=['Rendah', 'Sedang', 'Tinggi', 'Sangat tinggi']).astype(str)
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    PC = pca.fit_transform(X)
    data['PC1'], data['PC2'] = PC[:, 0], PC[:, 1]

    sens = pd.DataFrame({
        'Ukuran (k = 3)': ['Silhouette', 'DBI', 'CHI', 'ARI K-Means vs Ward', 'Ukuran cluster (prioritas, menengah, sejahtera)'],
        'Dengan TPT (6 indikator)': [round(silhouette_score(X6, lab6), 3), round(davies_bouldin_score(X6, lab6), 3),
                                     round(calinski_harabasz_score(X6, lab6), 1), round(adjusted_rand_score(lab6, ward6), 3),
                                     str([int((r6 == c).sum()) for c in (1, 2, 3)])],
        'Tanpa TPT (5 indikator)': [round(silhouette_score(X, label), 3), round(davies_bouldin_score(X, label), 3),
                                    round(calinski_harabasz_score(X, label), 1), round(adjusted_rand_score(label, ward), 3),
                                    str([int((label == c).sum()) for c in (1, 2, 3)])],
    }).astype(str)
    pindah = data.loc[data['berpindah_tanpa_TPT'], ['nama_wilayah', 'P0', 'TPT', 'RLS', 'PENGELUARAN']].copy()
    pindah['cluster dengan TPT'] = [NAMA_CLUSTER[c] for c in r6[data['berpindah_tanpa_TPT'].values]]
    pindah['cluster tanpa TPT'] = data.loc[data['berpindah_tanpa_TPT'], 'label'].values

    metrik = {'Silhouette': silhouette_score(X, label), 'DBI': davies_bouldin_score(X, label),
              'CHI': calinski_harabasz_score(X, label), 'ARI K-Means vs Ward': adjusted_rand_score(label, ward)}
    Z = linkage(X, method='ward')
    loading = pd.DataFrame(pca.components_.T, index=FITUR, columns=['PC1', 'PC2'])
    return dict(data=data, X=X, ev5=ev5, ev6=ev6, sens=sens, pindah=pindah, metrik=metrik,
                ward=ward, Z_last=Z[-4:, 2][::-1], pca_var=pca.explained_variance_ratio_, loading=loading,
                centroid_z=pd.DataFrame(kmeans.cluster_centers_, columns=FITUR), urut_asli=kmeans.labels_)


@st.cache_data
def stabilitas_bootstrap(B=500):
    hasil = jalankan_model()
    X, label_ref = hasil['X'], hasil['data']['cluster'].values
    rng = np.random.default_rng(RANDOM_STATE)
    n = len(X)
    jacc = {c: [] for c in (1, 2, 3)}
    ari = []
    for b in range(B):
        idx = rng.choice(n, n, replace=True)
        unik = np.unique(idx)
        lab_b = KMeans(n_clusters=K, n_init=10, random_state=b).fit(X[idx]).predict(X[unik])
        ref_u = label_ref[unik]
        ari.append(adjusted_rand_score(ref_u, lab_b))
        for c in jacc:
            A = set(unik[ref_u == c])
            if A:
                jacc[c].append(max(len(A & set(unik[lab_b == j])) / len(A | set(unik[lab_b == j])) for j in range(K)))
    tabel = pd.DataFrame({'Cluster': [NAMA_CLUSTER[c] for c in jacc], 'Jaccard rata-rata': [round(np.mean(v), 3) for v in jacc.values()]})
    tabel['Interpretasi (Hennig, 2007)'] = pd.cut(tabel['Jaccard rata-rata'], [0, 0.5, 0.6, 0.75, 0.85, 1.01],
                                                  labels=['tidak stabil', 'lemah', 'pola ada, kurang pasti', 'stabil', 'sangat stabil']).astype(str)
    return tabel, np.array(ari)


def _sederhanakan(ring, langkah=4):
    ring = [pt[:2] for pt in ring]
    if len(ring) <= 12:
        return [[round(x, 4), round(y, 4)] for x, y in ring]
    hasil = ring[::langkah]
    if hasil[-1] != ring[-1]:
        hasil.append(ring[-1])
    return [[round(x, 4), round(y, 4)] for x, y in hasil]


@st.cache_data(show_spinner='Memuat peta batas wilayah...')
def muat_geojson():
    lokal = os.path.join(BASE, 'peta_jatim_kabkota.geojson')
    if os.path.exists(lokal):
        with open(lokal, encoding='utf-8') as f:
            geo = json.load(f)
    else:
        with urllib.request.urlopen(GEOJSON_URL, timeout=60) as r:
            geo = json.loads(r.read().decode('utf-8'))
    kode_valid = set(KODE_BPS.values())
    fitur_baru = []
    for fitur in geo['features']:
        props = fitur['properties']
        kode = str(props.get('CC_2') or '')
        if kode not in kode_valid:
            tipe, nama = str(props.get('TYPE_2') or '').strip(), str(props.get('NAME_2') or '').strip()
            kode = next((KODE_BPS[c.strip()] for c in (f'{tipe} {nama}', nama) if c.strip() in KODE_BPS), None)
        g = fitur['geometry']
        polys = g['coordinates'] if g['type'] == 'MultiPolygon' else [g['coordinates']]
        polys = [[_sederhanakan(ring) for ring in poly] for poly in polys]
        fitur_baru.append({'type': 'Feature', 'properties': {'kode_bps': kode},
                           'geometry': {'type': 'MultiPolygon', 'coordinates': polys}})
    return {'type': 'FeatureCollection', 'features': fitur_baru}




# ----------------------------------------------------------------------------- gaya tampilan (glassmorphism)
import plotly.io as pio

TEKS, REDUP, AKSEN = '#F2EDE8', 'rgba(242,237,232,0.66)', '#F28C38'
GRID = 'rgba(255,255,255,0.08)'
WARNA_TIPE = {'Kabupaten': '#9AA7B2', 'Kota': AKSEN}
REDUP_PETA = 'rgba(255,255,255,0.10)'

pio.templates['kaca'] = go.layout.Template(layout=dict(
    font=dict(family='Plus Jakarta Sans, system-ui, sans-serif', color=TEKS, size=13),
    paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
    colorway=[AKSEN, '#9AA7B2', '#d1495b', '#edae49', '#2e8b57'],
    title=dict(font=dict(size=15, color=TEKS), x=0, xanchor='left', y=0.985, yanchor='top'),
    xaxis=dict(gridcolor=GRID, zerolinecolor='rgba(255,255,255,0.2)', linecolor='rgba(255,255,255,0.2)'),
    yaxis=dict(gridcolor=GRID, zerolinecolor='rgba(255,255,255,0.2)', linecolor='rgba(255,255,255,0.2)'),
    legend=dict(title_text='', orientation='h', yanchor='bottom', y=1.02, xanchor='left', x=0, bgcolor='rgba(0,0,0,0)'),
    hoverlabel=dict(font_family='Plus Jakarta Sans, sans-serif', bgcolor='rgba(34,31,29,0.96)', font_color=TEKS,
                    bordercolor='rgba(255,255,255,0.2)'),
    coloraxis=dict(colorbar=dict(outlinewidth=0, tickfont=dict(color=REDUP))),
    margin=dict(l=10, r=10, t=78, b=10)))
pio.templates.default = 'plotly_dark+kaca'

from pathlib import Path
import base64

BASIS = Path(__file__).parent


@st.cache_resource
def css_font():
    # Font disematkan langsung (base64) agar tetap tampil walau folder static tidak disajikan
    aturan = []
    for berat, file in [('400', '400'), ('500 600', '500'), ('700', '700'), ('800 900', '800')]:
        p = BASIS / 'static' / 'fonts' / f'plus-jakarta-sans-latin-{file}-normal.woff2'
        if p.exists():
            src = 'data:font/woff2;base64,' + base64.b64encode(p.read_bytes()).decode()
            aturan.append(f"@font-face {{ font-family: 'Plus Jakarta Sans'; font-weight: {berat}; font-display: swap; "
                          f"src: url('{src}') format('woff2'); }}")
    return '\n'.join(aturan)


CSS = """
:root { --teks: #F2EDE8; --redup: rgba(242,237,232,0.66); --aksen: #F28C38;
  --kaca: rgba(30,28,27,0.58); --garis: rgba(255,255,255,0.09); }
.stApp :is(p, li, label, h1, h2, h3, h4, h5, h6, td, th, a, button, input, textarea, div, span):not([data-testid="stIconMaterial"]):not([class*="material"]) {
  font-family: 'Plus Jakarta Sans', system-ui, -apple-system, 'Segoe UI', sans-serif; }

/* latar: abu-abu arang bergradasi dengan bidang diagonal lembut dan cahaya oranye (tanpa file gambar) */
.stApp { color: var(--teks);
  background:
    radial-gradient(900px 520px at 88% -8%, rgba(242,140,56,0.22), transparent 62%),
    radial-gradient(700px 520px at 8% 108%, rgba(242,140,56,0.10), transparent 60%),
    linear-gradient(118deg, transparent 0 46%, rgba(255,255,255,0.045) 46% 63%, transparent 63% 100%),
    linear-gradient(152deg, rgba(255,255,255,0.07) 0 22%, transparent 22% 100%),
    linear-gradient(28deg, transparent 0 74%, rgba(0,0,0,0.16) 74% 100%),
    linear-gradient(135deg, #4B4643 0%, #3A3633 42%, #2B2826 100%) fixed !important; }
[data-testid="stHeader"] { background: transparent !important; }
[data-testid="stMainBlockContainer"] { padding-top: 2.2rem; max-width: 1380px; }

/* warna teks dipaksa agar terbaca di tema apa pun */
.stApp [data-testid="stMarkdownContainer"] :is(p, li, span, strong, b, td, th),
.stApp [data-testid="stWidgetLabel"] p, .stApp h1, .stApp h2, .stApp h3 { color: var(--teks) !important; }
.stApp [data-testid="stCaptionContainer"], .stApp [data-testid="stCaptionContainer"] p { color: var(--redup) !important; }
h1 { font-weight: 800 !important; letter-spacing: -0.025em; }

/* sidebar kiri */
[data-testid="stSidebar"] { background: rgba(26,24,23,0.82) !important; backdrop-filter: blur(20px); -webkit-backdrop-filter: blur(20px);
  border-right: 1px solid var(--garis); }
[data-testid="stSidebar"] * { color: var(--teks); }
[data-testid="stSidebarNav"] { padding-top: 0.4rem; }
[data-testid="stNavSectionHeader"], [data-testid="stNavSectionHeader"] * { color: rgba(242,237,232,0.5) !important; font-size: 0.78rem !important; font-weight: 600 !important; }
[data-testid="stSidebarNavLink"] { border-radius: 12px; padding: 8px 12px; margin: 2px 0; transition: background 120ms ease; }
[data-testid="stSidebarNavLink"]:hover { background: rgba(255,255,255,0.07) !important; }
[data-testid="stSidebarNavLink"] span { color: rgba(242,237,232,0.86) !important; font-size: 0.93rem; }
[data-testid="stSidebarNavLink"][aria-current="page"] { background: rgba(255,255,255,0.10) !important; box-shadow: inset 3px 0 0 var(--aksen); }
[data-testid="stSidebarNavLink"][aria-current="page"] span { color: #FFFFFF !important; font-weight: 700; }
[data-testid="stSidebarNavLink"][aria-current="page"] [data-testid="stIconMaterial"] { color: var(--aksen) !important; }
[data-testid="stSidebarNavLink"] [data-testid="stIconMaterial"] { color: rgba(242,237,232,0.7) !important; }
.info-sidebar { margin-top: 10px; padding: 12px 14px; border-radius: 14px; background: rgba(255,255,255,0.06); border: 1px solid var(--garis);
  font-size: 0.82rem; line-height: 1.5; color: var(--redup); }
.info-sidebar b { color: var(--teks); }

/* panel kaca */
[class*="st-key-kaca"] { background: var(--kaca) !important; backdrop-filter: blur(20px) saturate(140%);
  -webkit-backdrop-filter: blur(20px) saturate(140%); border: 1px solid var(--garis) !important;
  border-radius: 18px !important; box-shadow: 0 10px 30px rgba(0,0,0,0.22), inset 0 1px 0 rgba(255,255,255,0.06);
  padding: 18px 20px !important; }
[data-testid="stMetric"] { background: var(--kaca); border: 1px solid var(--garis) !important; border-radius: 16px; padding: 14px 16px; backdrop-filter: blur(16px); }
[data-testid="stMetric"] * { color: var(--teks) !important; }
[data-testid="stMetricLabel"] p { color: var(--redup) !important; }
[data-testid="stMetricValue"] { font-weight: 800; font-variant-numeric: tabular-nums; }

/* tab, pilihan, dan input */
[data-testid="stTabs"] [role="tablist"] { gap: 6px; border-bottom: none; }
[data-testid="stTabs"] [role="tab"] { background: rgba(255,255,255,0.06); border-radius: 999px; padding: 6px 16px; }
[data-testid="stTabs"] [role="tab"] p { color: var(--redup) !important; }
[data-testid="stTabs"] [role="tab"][aria-selected="true"] { background: var(--aksen); }
[data-testid="stTabs"] [role="tab"][aria-selected="true"] p { color: #1F150D !important; font-weight: 700; }
[data-testid="stTabs"] [data-baseweb="tab-highlight"], [data-testid="stTabs"] [data-baseweb="tab-border"] { display: none; }
[data-testid="stButtonGroup"] button { background: rgba(255,255,255,0.06) !important; border: 1px solid var(--garis) !important; }
[data-testid="stButtonGroup"] button p { color: var(--teks) !important; }
[data-testid="stButtonGroup"] button[kind*="Active"], [data-testid="stButtonGroup"] button[aria-checked="true"] { background: var(--aksen) !important; border-color: var(--aksen) !important; }
[data-testid="stButtonGroup"] button[kind*="Active"] p, [data-testid="stButtonGroup"] button[aria-checked="true"] p { color: #1F150D !important; font-weight: 700; }
[data-baseweb="select"] > div { background: rgba(255,255,255,0.07) !important; border-color: var(--garis) !important; color: var(--teks) !important; }
[data-baseweb="select"] * { color: var(--teks) !important; }
[data-testid="stRadio"] label p { color: var(--teks) !important; }
[data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; border: 1px solid var(--garis); }
[data-testid="stExpander"] details { background: rgba(255,255,255,0.05); border-radius: 14px; border-color: var(--garis); }
[data-testid="stExpander"] summary p { color: var(--teks) !important; }
[data-testid="stPageLink"] a { background: rgba(255,255,255,0.06); border-radius: 12px; }
[data-testid="stPageLink"] a p { color: var(--aksen) !important; font-weight: 700; }

/* elemen buatan sendiri */
.jalur-hal { color: var(--redup) !important; font-size: 0.8rem !important; margin: 0 !important; }
.judul-hal { font-size: clamp(1.7rem, 2.6vw, 2.2rem) !important; font-weight: 800 !important; letter-spacing: -0.03em;
  line-height: 1.15 !important; color: var(--teks) !important; margin: 0 0 0.3rem 0 !important; }
.sub-hal { color: var(--redup) !important; font-size: 0.98rem !important; max-width: 72ch; margin: 0 0 1rem 0 !important; }
.judul-panel { font-weight: 700 !important; font-size: 1.02rem !important; color: var(--teks) !important; margin: 0 0 2px 0 !important; }
.ket-panel { color: var(--redup) !important; font-size: 0.85rem !important; margin: 0 0 10px 0 !important; }
.kpi-baris { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 14px; margin-bottom: 2px; }
.kpi { display: flex; gap: 12px; align-items: center; padding: 14px 16px; border-radius: 16px; background: var(--kaca);
  border: 1px solid var(--garis); backdrop-filter: blur(18px); -webkit-backdrop-filter: blur(18px); box-shadow: 0 8px 24px rgba(0,0,0,0.18); }
.kpi .bulat { flex: none; width: 42px; height: 42px; border-radius: 12px; display: grid; place-items: center; background: rgba(255,255,255,0.08); }
.kpi .bulat svg { width: 20px; height: 20px; stroke: var(--aksen); fill: none; stroke-width: 1.9; }
.kpi .label { font-size: 0.78rem; color: var(--redup); }
.kpi .nilai { font-size: 1.3rem; font-weight: 800; color: var(--teks); font-variant-numeric: tabular-nums; line-height: 1.2; }
.batang { margin: 9px 0 13px; }
.batang .atas { display: flex; justify-content: space-between; font-size: 0.85rem; color: rgba(242,237,232,0.78); }
.batang .atas b { color: var(--teks); font-variant-numeric: tabular-nums; }
.batang .jalur { position: relative; height: 8px; border-radius: 99px; background: rgba(255,255,255,0.10); margin-top: 6px; }
.batang .isi { position: absolute; left: 0; top: 0; bottom: 0; border-radius: 99px; background: linear-gradient(90deg, rgba(242,140,56,0.6), #F28C38); }
.batang .rata { position: absolute; top: -4px; width: 2px; height: 16px; background: #FFFFFF; border-radius: 2px; opacity: 0.85; }
.kartu-wilayah { border-radius: 18px; padding: 18px 20px; color: #fff; position: relative; overflow: hidden;
  background: linear-gradient(135deg, var(--a) 0%, var(--b) 100%); box-shadow: 0 14px 30px rgba(0,0,0,0.28); margin: 6px 0 14px; }
.kartu-wilayah::after { content: ''; position: absolute; right: -40px; top: -40px; width: 170px; height: 170px; border-radius: 50%;
  background: radial-gradient(circle, rgba(255,255,255,0.35), rgba(255,255,255,0)); }
.kartu-wilayah div, .kartu-wilayah b, .kartu-wilayah span { color: #fff !important; }
.kartu-wilayah .nm { font-weight: 800; font-size: 1.18rem; }
.kartu-wilayah .lb { font-size: 0.78rem; opacity: 0.85; }
.kartu-wilayah .bawah { display: flex; justify-content: space-between; align-items: flex-end; margin-top: 24px; }
.kartu-wilayah .besar { font-size: 1.9rem; font-weight: 800; line-height: 1; font-variant-numeric: tabular-nums; }
.lencana { display: inline-block; font-size: 0.74rem; font-weight: 700; padding: 3px 10px; border-radius: 99px; background: rgba(255,255,255,0.22); margin-top: 6px; }
.statistik { width: 100%; border-collapse: collapse; font-size: 0.86rem; font-variant-numeric: tabular-nums; }
.statistik td { padding: 6px 0; border: none !important; border-top: 1px solid rgba(255,255,255,0.08) !important; color: var(--redup) !important; background: transparent !important; }
.statistik td:last-child { text-align: right; color: var(--teks) !important; font-weight: 700; }
.baris-transisi { display: flex; align-items: center; gap: 12px; padding: 10px 12px; border-radius: 14px;
  background: rgba(255,255,255,0.05); border: 1px solid rgba(255,255,255,0.07); margin-bottom: 8px; }
.baris-transisi .av { flex: none; width: 36px; height: 36px; border-radius: 50%; display: grid; place-items: center; font-weight: 800; font-size: 0.85rem; color: #fff; }
.baris-transisi .tx { flex: 1; min-width: 0; }
.baris-transisi .tx b { display: block; font-size: 0.9rem; color: var(--teks); }
.baris-transisi .tx span { font-size: 0.76rem; color: var(--redup); }
.baris-transisi .pil { flex: none; background: var(--aksen); color: #1F150D; font-weight: 800; font-size: 0.78rem; padding: 4px 10px; border-radius: 99px; }
.kaki { color: rgba(242,237,232,0.5) !important; font-size: 0.8rem !important; margin-top: 1.2rem; }
@media (max-width: 1000px) { .kpi-baris { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
"""
st.markdown(f'<style>\n{css_font()}\n{CSS}\n</style>', unsafe_allow_html=True)

IKON = {  # ikon garis sederhana (SVG) untuk KPI
    'wilayah': '<svg viewBox="0 0 24 24"><path d="M12 21s-7-6.2-7-11.5A7 7 0 0 1 19 9.5C19 14.8 12 21 12 21z"/><circle cx="12" cy="9.5" r="2.5"/></svg>',
    'miskin': '<svg viewBox="0 0 24 24"><path d="M3 10.5 12 4l9 6.5"/><path d="M5.5 9v10.5h13V9"/><path d="M10 19.5v-5h4v5"/></svg>',
    'sekolah': '<svg viewBox="0 0 24 24"><path d="M2.5 9 12 4.5 21.5 9 12 13.5z"/><path d="M6.5 11v5c0 1.5 2.5 3 5.5 3s5.5-1.5 5.5-3v-5"/></svg>',
    'ipm': '<svg viewBox="0 0 24 24"><path d="M4 19.5h16"/><path d="M7 16v-4"/><path d="M12 16V8"/><path d="M17 16V5"/></svg>',
}


def koma(x, d=2):
    return f'{x:,.{d}f}'.replace(',', '_').replace('.', ',').replace('_', '.')


def html(teks):
    st.markdown(teks, unsafe_allow_html=True)


def panel(nama):
    return st.container(border=True, key=f'kaca_{nama}')


def judul_halaman(judul, sub):
    html(f'<p class="judul-hal">{judul}</p><p class="sub-hal">{sub}</p>')


def judul_panel(judul, ket=None):
    html(f'<p class="judul-panel">{judul}</p>' + (f'<p class="ket-panel">{ket}</p>' if ket else ''))


def tampil(fig, tinggi=None):
    if fig.layout.title.text is None and fig.layout.margin.t is None:
        fig.update_layout(margin=dict(t=40))
    fig.update_layout(legend_title_text='')
    if tinggi:
        fig.update_layout(height=tinggi)
    st.plotly_chart(fig, theme=None, width='stretch', config={'displaylogo': False})


def gambar_peta(geo, data, kolom, tinggi=600, potong=True, sorot=None):
    # Peta digambar sebagai poligon (tanpa basemap/CDN eksternal) agar selalu tampil
    from plotly.colors import sample_colorscale
    info = data.set_index('kode_bps')
    fig = go.Figure()
    if kolom != 'label':
        vmin, vmax = data[kolom].min(), data[kolom].max()
        skala = 'OrRd' if kolom in ('P0', 'TPT') else 'Tealgrn'
    sudah = set()
    for fitur in geo['features']:
        kode = fitur['properties']['kode_bps']
        if kode not in info.index:
            continue
        r = info.loc[kode]
        xs, ys = [], []
        for poly in fitur['geometry']['coordinates']:
            xs += [pt[0] for pt in poly[0]] + [None]
            ys += [pt[1] for pt in poly[0]] + [None]
        if kolom == 'label':
            grup = r['label']
            warna = WARNA[grup] if (sorot is None or sorot == grup) else REDUP_PETA
        else:
            warna = sample_colorscale(skala, [(r[kolom] - vmin) / (vmax - vmin) if vmax > vmin else 0.5])[0]
            grup = None
        teks = (f"<b>{r['nama_wilayah']}</b><br>{r['label']}<br>Kemiskinan {koma(r['P0'])}%<br>"
                f"Lama sekolah {koma(r['RLS'])} th<br>Pengeluaran Rp{koma(r['PENGELUARAN'] / 1000, 1)} jt/th<br>IPM {koma(r['IPM'])}")
        tampil_legenda = grup is not None and grup not in sudah and (sorot is None or sorot == grup)
        if tampil_legenda:
            sudah.add(grup)
        fig.add_trace(go.Scatter(x=xs, y=ys, fill='toself', mode='lines', fillcolor=warna,
                                 line=dict(color='rgba(40,36,34,0.9)', width=0.7), hoveron='fills', hoverinfo='text',
                                 text=teks, name=grup or r['nama_wilayah'], legendgroup=grup, showlegend=tampil_legenda,
                                 legendrank=URUTAN.index(grup) + 1 if grup else 1000))
    if kolom != 'label':
        fig.add_trace(go.Scatter(x=[None], y=[None], mode='markers', showlegend=False, hoverinfo='skip',
                                 marker=dict(colorscale=skala, cmin=vmin, cmax=vmax, color=[vmin], showscale=True,
                                             colorbar=dict(title=dict(text=kolom), thickness=12, len=0.6, outlinewidth=0))))
    fig.update_xaxes(visible=False, range=[110.85, 116.3] if potong else None, constrain='domain')
    fig.update_yaxes(visible=False, scaleanchor='x', scaleratio=1, range=[-8.85, -6.65] if potong else None, constrain='domain')
    fig.update_layout(height=tinggi, margin=dict(l=0, r=0, t=0, b=0), dragmode='pan',
                      legend=dict(orientation='h', yanchor='bottom', y=0.0, xanchor='left', x=0.0))
    return fig


# ----------------------------------------------------------------------------- data
data_mentah, info_mentah, raw, langkah_dp = muat_data()
hasil = jalankan_model()
data = hasil['data']
RATA = data[FITUR + ['IPM']].mean()


# ----------------------------------------------------------------------------- beranda (dashboard)
def kpi_html(sub):
    item = [('wilayah', 'Jumlah wilayah', f'{len(sub)} dari {len(data)}'),
            ('miskin', 'Penduduk miskin', f'{koma(sub.P0.mean())}%'),
            ('sekolah', 'Lama sekolah', f'{koma(sub.RLS.mean())} th'),
            ('ipm', 'IPM rata-rata', koma(sub.IPM.mean()))]
    isi = ''.join(f'<div class="kpi"><div class="bulat">{IKON[k]}</div><div><div class="label">{lbl}</div>'
                  f'<div class="nilai">{v}</div></div></div>' for k, lbl, v in item)
    return f'<div class="kpi-baris">{isi}</div>'


def batang_html(sub):
    # Posisi rata-rata kelompok terpilih pada rentang min–maks 38 wilayah; garis putih = rata-rata Jawa Timur
    baris = []
    for f, nama, sat, d in [('P0', 'Penduduk miskin', '%', 2), ('RLS', 'Rata-rata lama sekolah', ' th', 2),
                            ('HLS', 'Harapan lama sekolah', ' th', 2), ('UHH', 'Umur harapan hidup', ' th', 2),
                            ('PENGELUARAN', 'Pengeluaran per kapita', ' rb', 0)]:
        lo, hi = data[f].min(), data[f].max()
        pos = (sub[f].mean() - lo) / (hi - lo) * 100
        rata = (RATA[f] - lo) / (hi - lo) * 100
        baris.append(f'<div class="batang"><div class="atas"><span>{nama}</span><b>{koma(sub[f].mean(), d)}{sat}</b></div>'
                     f'<div class="jalur"><div class="isi" style="width:{pos:.1f}%"></div>'
                     f'<div class="rata" style="left:{rata:.1f}%"></div></div></div>')
    return ''.join(baris)


def donat(sorot):
    jumlah = data['label'].value_counts().reindex(URUTAN)
    warna = [WARNA[l] if (sorot is None or sorot == l) else 'rgba(255,255,255,0.14)' for l in URUTAN]
    fig = go.Figure(go.Pie(labels=URUTAN, values=jumlah.values, hole=0.72, sort=False, direction='clockwise',
                           marker=dict(colors=warna, line=dict(color='rgba(0,0,0,0)', width=0)),
                           textinfo='none', hovertemplate='%{label}: %{value} wilayah<extra></extra>'))
    n = len(data) if sorot is None else int(jumlah[sorot])
    fig.add_annotation(text=f'<b>{n}</b><br><span style="font-size:12px;color:{REDUP}">dari {len(data)} wilayah</span>',
                       showarrow=False, font=dict(size=30, color=TEKS))
    fig.update_layout(showlegend=False, margin=dict(l=0, r=0, t=0, b=0), height=250)
    return fig


def kartu_wilayah_html(r):
    warna = WARNA[r['label']]
    rank_p0 = int(data['P0'].rank(ascending=False, method='min')[data.nama_wilayah == r['nama_wilayah']].iat[0])
    rank_ipm = int(data['IPM'].rank(ascending=False, method='min')[data.nama_wilayah == r['nama_wilayah']].iat[0])
    kartu = (f'<div class="kartu-wilayah" style="--a:{warna};--b:rgba(34,30,28,0.92)">'
             f'<div class="lb">Kode wilayah BPS {r["kode_bps"]}</div><div class="nm">{r["nama_wilayah"]}</div>'
             f'<span class="lencana">{r["label"]}</span>'
             f'<div class="bawah"><div><div class="lb">Kategori IPM</div><b>{r["kategori_IPM"]}</b></div>'
             f'<div style="text-align:right"><div class="lb">IPM</div><div class="besar">{koma(r["IPM"])}</div></div></div></div>')
    tabel = ('<table class="statistik">'
             f'<tr><td>Penduduk miskin</td><td>{koma(r["P0"])}%</td></tr>'
             f'<tr><td>Peringkat kemiskinan</td><td>{rank_p0} dari 38</td></tr>'
             f'<tr><td>Lama sekolah</td><td>{koma(r["RLS"])} th</td></tr>'
             f'<tr><td>Harapan lama sekolah</td><td>{koma(r["HLS"])} th</td></tr>'
             f'<tr><td>Umur harapan hidup</td><td>{koma(r["UHH"])} th</td></tr>'
             f'<tr><td>Pengeluaran/kapita</td><td>Rp{koma(r["PENGELUARAN"] / 1000, 1)} jt/th</td></tr>'
             f'<tr><td>Peringkat IPM</td><td>{rank_ipm} dari 38</td></tr></table>')
    return kartu + tabel


def transisi_html():
    tr = data.loc[(data.silhouette < 0.2) | data.berpindah_tanpa_TPT].sort_values('silhouette').head(4)
    baris = []
    for _, r in tr.iterrows():
        nama = r['nama_wilayah'].replace('Kabupaten ', '')
        inisial = ''.join(w[0] for w in nama.split()[:2]).upper()
        baris.append(f'<div class="baris-transisi"><div class="av" style="background:{WARNA[r["label"]]}">{inisial}</div>'
                     f'<div class="tx"><b>{r["nama_wilayah"]}</b><span>{r["label"]}, kemiskinan {koma(r["P0"])}%</span></div>'
                     f'<div class="pil">{koma(r["silhouette"], 2)}</div></div>')
    return ''.join(baris)


def beranda():
    kiri, kanan = st.columns([1.6, 1], vertical_alignment='bottom')
    with kiri:
        judul_halaman('Atlas Kesejahteraan Jawa Timur',
                      'Pengelompokan 38 kabupaten/kota dengan K-Means berdasarkan kemiskinan, pendidikan, kesehatan, '
                      'dan pengeluaran per kapita (BPS 2025).')
    with kanan:
        pendek = {'Semua': 'Semua', 'Prioritas Pembangunan': 'Prioritas', 'Menengah': 'Menengah', 'Sejahtera Tinggi': 'Sejahtera'}
        pilih = st.pills('Sorot cluster', ['Semua'] + URUTAN, default='Semua', key='sorot', format_func=pendek.get)
    sorot = None if pilih in (None, 'Semua') else pilih
    sub = data if sorot is None else data[data.label == sorot]

    html(kpi_html(sub))
    st.write('')
    utama, samping = st.columns([2, 1], gap='medium')
    with utama:
        with panel('peta'):
            judul_panel('Peta cluster', 'Arahkan kursor ke wilayah untuk melihat angkanya.')
            try:
                tampil(gambar_peta(muat_geojson(), data, 'label', tinggi=380, sorot=sorot))
            except Exception as e:
                st.error(f'Peta belum dapat dimuat: {e}. Pastikan file peta_jatim_kabkota.geojson ada di repositori.')
    with samping:
        with panel('profil'):
            judul_panel('Profil wilayah')
            opsi = sub.sort_values('P0', ascending=False)['nama_wilayah'].tolist()
            if st.session_state.get('wilayah') not in opsi:
                st.session_state['wilayah'] = opsi[0]
            nama = st.selectbox('Pilih wilayah', opsi, key='wilayah', label_visibility='collapsed')
            html(kartu_wilayah_html(data.loc[data.nama_wilayah == nama].iloc[0]))
    a, b, c = st.columns([1.25, 0.9, 1.25], gap='medium')
    with a:
        with panel('indikator'):
            judul_panel('Posisi terhadap seluruh wilayah',
                        'Batang = rata-rata kelompok terpilih pada rentang terendah–tertinggi; garis putih = rata-rata Jawa Timur.')
            html(batang_html(sub))
    with b:
        with panel('donat'):
            judul_panel('Porsi wilayah', sorot or 'Semua cluster')
            tampil(donat(sorot))
    with c:
        with panel('transisi'):
            judul_panel('Wilayah transisi', 'Silhouette terendah: paling dekat ke cluster lain.')
            html(transisi_html())
            st.page_link(HALAMAN['transisi'], label='Lihat semua wilayah transisi', icon=':material/arrow_forward:')
    html('<p class="kaki">Final Project Data Mining, Kelas B, Kelompok 01. Data: BPS RI dan BPS Provinsi Jawa Timur, 2025. '
         'Batas wilayah: GADM v4.0.</p>')


# ----------------------------------------------------------------------------- halaman lain
def halaman_data():
    judul_halaman('Data dan persiapan', 'Tujuh tabel mentah BPS 2025 dibersihkan dan digabung menjadi satu tabel berisi 38 kabupaten/kota.')
    with panel('mentah'):
        judul_panel('Dataset mentah')
        st.dataframe(info_mentah, width='stretch', hide_index=True)
        pilih = st.selectbox('Lihat isi file mentah', list(FILES), format_func=lambda k: f'{k}: {FILES[k]}')
        st.dataframe(raw[pilih].head(15), width='stretch', hide_index=True)
    kiri, kanan = st.columns(2, gap='medium')
    with kiri:
        with panel('masalah'):
            judul_panel('Masalah yang ditemukan')
            st.markdown("""
- Tabel UHH, HLS, RLS, dan pengeluaran berisi **seluruh Indonesia** (579 baris).
- Tabel P0, TPT, dan IPM memuat **baris total "Jawa Timur"**.
- **Format nama berbeda**: "Kabupaten Pacitan" dan "Pacitan".
- Nilai kosong ditulis **"-"** (wilayah Papua di tabel nasional).
- Ada **nama wilayah ganda** antar provinsi, sehingga blok Jawa Timur diambil berdasarkan posisi.
""")
    with kanan:
        with panel('langkah'):
            judul_panel('Langkah persiapan')
            st.dataframe(langkah_dp, width='stretch', hide_index=True)
    with panel('bersih'):
        judul_panel('Data bersih')
        st.dataframe(data_mentah, width='stretch', hide_index=True)


def eda():
    judul_halaman('Eksplorasi data', 'Kemiskinan paling timpang antar wilayah (koefisien variasi 44%), sedangkan umur harapan hidup paling merata.')
    with panel('eda'):
        t1, t2, t3, t4 = st.tabs(['Statistik', 'Sebaran dan peringkat', 'Korelasi', 'Kabupaten vs kota'])
        with t1:
            desk = data[INDIKATOR_6].describe().T
            desk['CV (%)'] = desk['std'] / desk['mean'] * 100
            st.dataframe(desk.round(2), width='stretch')
            st.caption('CV = koefisien variasi; makin besar makin timpang antar wilayah.')
        with t2:
            f = st.selectbox('Indikator', INDIKATOR_6 + ['IPM'], format_func=lambda x: KET[x])
            a, b = st.columns(2, gap='large')
            with a:
                tampil(px.histogram(data, x=f, nbins=12, color='tipe', marginal='box', color_discrete_map=WARNA_TIPE,
                                    title=f'Sebaran {KET[f].lower()}'))
            with b:
                urut = data.sort_values(f)
                fig = px.bar(urut, x=f, y=urut['nama_wilayah'].str.replace('Kabupaten ', 'Kab. '), color='tipe',
                             orientation='h', height=760, color_discrete_map=WARNA_TIPE, title=f'Peringkat {KET[f].lower()}')
                fig.update_yaxes(title='')
                tampil(fig)
        with t3:
            tampil(px.imshow(data[INDIKATOR_6].corr().round(2), text_auto=True, color_continuous_scale='RdBu_r',
                             zmin=-1, zmax=1, aspect='auto', title='Korelasi Pearson antar indikator'))
            st.markdown('RLS berkorelasi kuat dengan pengeluaran (0,87) dan kemiskinan (−0,82). '
                        'TPT justru searah dengan indikator kesejahteraan; lihat halaman **Seleksi variabel**.')
        with t4:
            st.dataframe(data.groupby('tipe')[INDIKATOR_6].mean().round(2), width='stretch')
            st.markdown('Kota unggul di hampir semua indikator, **kecuali TPT** yang justru lebih tinggi di kota.')


def seleksi():
    judul_halaman('Seleksi variabel', 'TPT dikeluarkan dari model utama karena lebih mencerminkan struktur pasar kerja kota dan desa daripada kesejahteraan.')
    a, b = st.columns([1, 2], gap='medium')
    with a:
        with panel('kor_tpt'):
            judul_panel('Korelasi TPT dengan indikator lain')
            st.dataframe(data[INDIKATOR_6].corr()['TPT'].drop('TPT').round(3).rename('r'), width='stretch')
    with b:
        with panel('scatter_tpt'):
            fig = px.scatter(data, x='TPT', y='P0', color='tipe', hover_name='nama_wilayah', color_discrete_map=WARNA_TIPE,
                             labels={'TPT': 'TPT (%)', 'P0': 'Penduduk miskin (%)'}, title='Makin tinggi TPT, makin rendah kemiskinan')
            fig.update_traces(marker_size=10)
            tampil(fig, tinggi=380)
    with panel('sens'):
        judul_panel('Analisis sensitivitas (k = 3)')
        st.dataframe(hasil['sens'], width='stretch', hide_index=True)
        judul_panel('Wilayah yang berpindah cluster bila TPT dikeluarkan',
                    'Kelima kabupaten ber-TPT rendah sehingga ikut terdorong ke cluster prioritas saat TPT dipakai.')
        st.dataframe(hasil['pindah'], width='stretch', hide_index=True)
        with st.expander('Perbandingan metrik untuk k = 2 sampai 8'):
            ev = hasil['ev6'][['k', 'silhouette', 'DBI', 'CHI']].merge(hasil['ev5'][['k', 'silhouette', 'DBI', 'CHI']],
                                                                       on='k', suffixes=(' (6 var)', ' (5 var)'))
            st.dataframe(ev.round(3), width='stretch', hide_index=True)


def penentuan_k():
    ev = hasil['ev5']
    judul_halaman('Penentuan jumlah cluster', 'Dipilih k = 3: DBI terendah dan CHI tertinggi ada di k = 3, dan tiga kelompok bisa dibaca sebagai prioritas tinggi, sedang, dan rendah.')
    with panel('grafik_k'):
        grafik = st.columns(4)
        for kol, (nama, judul) in zip(grafik, [('inertia', 'Elbow (inertia)'), ('silhouette', 'Silhouette ↑'),
                                              ('DBI', 'Davies-Bouldin ↓'), ('CHI', 'Calinski-Harabasz ↑')]):
            with kol:
                fig = px.line(ev, x='k', y=nama, markers=True, title=judul, height=290)
                fig.update_traces(line_color=AKSEN, marker_size=8)
                fig.add_vline(x=3, line_dash='dot', line_color='rgba(255,255,255,0.45)')
                fig.update_layout(title_font_size=13, yaxis_title='')
                tampil(fig)
        st.caption('↑ makin tinggi makin baik; ↓ makin rendah makin baik. Garis titik-titik menandai k = 3.')
    with panel('tabel_k'):
        st.dataframe(ev.round(3), width='stretch', hide_index=True)
        st.markdown(f"""
- Silhouette k = 3 ({koma(ev.loc[ev.k == 3, 'silhouette'].iat[0], 3)}) hampir setara k = 2 ({koma(ev.loc[ev.k == 2, 'silhouette'].iat[0], 3)}).
- Penurunan inertia melandai setelah k = 3.
- Dendrogram Ward: jarak penggabungan terakhir {', '.join(koma(v) for v in hasil['Z_last'])} (menjadi 1, 2, 3, dan 4 cluster).
- Mulai k = 4 muncul cluster yang sangat kecil dan kualitasnya turun tajam.
""")


def hasil_cluster():
    judul_halaman('Hasil cluster', 'K-Means dengan k = 3 pada lima indikator. Nama cluster diurutkan dari rata-rata kemiskinan tertinggi.')
    kolom = st.columns(3, gap='medium')
    for kol, lab in zip(kolom, URUTAN):
        d = data[data.label == lab]
        with kol:
            with panel(f'c_{URUTAN.index(lab)}'):
                html(f'<p class="judul-panel" style="color:{WARNA[lab]} !important">{lab}</p>'
                     f'<p class="ket-panel">{len(d)} wilayah</p>'
                     '<table class="statistik">'
                     f'<tr><td>Penduduk miskin</td><td>{koma(d.P0.mean())}%</td></tr>'
                     f'<tr><td>Lama sekolah</td><td>{koma(d.RLS.mean())} th</td></tr>'
                     f'<tr><td>Pengeluaran/kapita</td><td>Rp{koma(d.PENGELUARAN.mean() / 1000, 1)} jt/th</td></tr>'
                     f'<tr><td>IPM</td><td>{koma(d.IPM.mean())}</td></tr></table>')
    with panel('hasil_tab'):
        t1, t2, t3 = st.tabs(['Profil', 'Ruang PCA', 'Anggota'])
        with t1:
            profil = data.groupby('label')[INDIKATOR_6 + ['IPM']].mean().loc[URUTAN]
            profil.insert(0, 'jumlah', data.groupby('label').size().loc[URUTAN])
            profil.loc['Rata-rata Jawa Timur'] = [len(data)] + data[INDIKATOR_6 + ['IPM']].mean().tolist()
            st.dataframe(profil.round(2), width='stretch')
            st.caption('TPT dan IPM hanya ditampilkan sebagai informasi, tidak dipakai dalam clustering.')
            cz = data.groupby('label')[FITUR].mean().loc[URUTAN]
            cz = (cz - data[FITUR].mean()) / data[FITUR].std(ddof=0)
            fig = px.imshow(cz.round(2), text_auto=True, color_continuous_scale='RdBu_r', zmin=-2.5, zmax=2.5, aspect='auto',
                            title='Jarak tiap cluster dari rata-rata Jawa Timur (Z-score)')
            fig.update_yaxes(title='')
            tampil(fig)
            f = st.selectbox('Bandingkan indikator', FITUR + ['TPT', 'IPM'], format_func=lambda x: KET[x])
            fig = px.box(data, x='label', y=f, color='label', points='all', hover_name='nama_wilayah',
                         category_orders={'label': URUTAN}, color_discrete_map=WARNA, title=KET[f])
            fig.update_layout(showlegend=False, xaxis_title='')
            tampil(fig)
        with t2:
            v = hasil['pca_var'] * 100
            fig = px.scatter(data, x='PC1', y='PC2', color='label', hover_name='nama_wilayah',
                             text=data['nama_wilayah'].str.replace('Kabupaten ', ''), height=620,
                             category_orders={'label': URUTAN}, color_discrete_map=WARNA,
                             labels={'PC1': f'PC1 ({koma(v[0], 1)}%), makin ke kanan makin sejahtera', 'PC2': f'PC2 ({koma(v[1], 1)}%)'})
            fig.update_traces(textposition='top center', textfont_size=9, marker_size=11)
            tampil(fig)
        with t3:
            lab = st.radio('Cluster', URUTAN, horizontal=True)
            st.dataframe(data.loc[data.label == lab, ['nama_wilayah'] + FITUR + ['TPT', 'IPM', 'silhouette']]
                         .sort_values('P0', ascending=False).round(3), width='stretch', hide_index=True)


def peta():
    judul_halaman('Peta sebaran', 'Pilih indikator untuk mewarnai peta berdasarkan nilainya. Arahkan kursor ke wilayah untuk melihat angkanya.')
    with panel('peta_penuh'):
        try:
            geo = muat_geojson()
            warna = st.selectbox('Warnai peta berdasarkan', ['label'] + FITUR + ['TPT', 'IPM'],
                                 format_func=lambda x: 'Cluster' if x == 'label' else KET[x])
            tampil(gambar_peta(geo, data, warna, tinggi=560))
            tidak = set(data['kode_bps']) - {f['properties']['kode_bps'] for f in geo['features']}
            if tidak:
                st.warning('Tidak ditemukan di peta: ' + ', '.join(data.loc[data.kode_bps.isin(tidak), 'nama_wilayah']))
        except Exception as e:
            st.error(f'Peta belum dapat dimuat: {e}. Pastikan file peta_jatim_kabkota.geojson ada di repositori.')
        st.caption('Batas wilayah: GADM v4.0 (repositori mahendrayudha/indonesia-geojson). Pulau Bawean (Gresik) dan '
                   'Kepulauan Masalembu (Sumenep) di utara tidak ditampilkan agar daratan utama terlihat jelas.')


def validasi():
    judul_halaman('Validasi dan stabilitas', 'Pengelompokan diuji dari tiga sisi: konsistensi dengan metode lain, ketahanan terhadap perubahan data, dan kesesuaian dengan IPM resmi BPS.')
    m = hasil['metrik']
    c = st.columns(4)
    c[0].metric('Silhouette', koma(m['Silhouette'], 3))
    c[1].metric('Davies-Bouldin', koma(m['DBI'], 3))
    c[2].metric('Calinski-Harabasz', koma(m['CHI'], 1))
    c[3].metric('Kesamaan dengan Ward', koma(m['ARI K-Means vs Ward'], 3))
    with panel('validasi_tab'):
        t1, t2, t3, t4 = st.tabs(['K-Means vs Ward', 'Silhouette per wilayah', 'Stabilitas bootstrap', 'Validasi IPM'])
        with t1:
            st.dataframe(pd.crosstab(data['label'], pd.Series(hasil['ward'], name='Ward').map(NAMA_CLUSTER).values,
                                     rownames=['K-Means'], colnames=['Ward']), width='stretch')
            st.caption('Ward dipakai untuk mengecek konsistensi, bukan untuk memilih algoritma terbaik.')
        with t2:
            s = data.sort_values(['cluster', 'silhouette'])
            fig = px.bar(s, x='silhouette', y=s['nama_wilayah'].str.replace('Kabupaten ', 'Kab. '), color='label',
                         orientation='h', height=780, color_discrete_map=WARNA, category_orders={'label': URUTAN})
            fig.update_yaxes(title='')
            tampil(fig)
        with t3:
            with st.spinner('Menghitung 500 sampel bootstrap...'):
                tabel, ari = stabilitas_bootstrap()
            st.dataframe(tabel, width='stretch', hide_index=True)
            st.markdown(f'Rata-rata ARI bootstrap **{koma(ari.mean(), 3)}** (median {koma(np.median(ari), 3)}). '
                        'Ketiga cluster tetap terbentuk walaupun data diresampling.')
        with t4:
            H, p = stats.kruskal(*[data.loc[data.label == lab, 'IPM'] for lab in URUTAN])
            st.markdown(f'Kruskal-Wallis: H = **{koma(H)}**, p = **{p:.1e}**, epsilon² = {koma(H / (len(data) - 1))}. '
                        'IPM berbeda nyata antar cluster.')
            st.dataframe(pd.crosstab(data['label'], data['kategori_IPM']).loc[URUTAN], width='stretch')
            fig = px.box(data, x='label', y='IPM', color='label', points='all', hover_name='nama_wilayah',
                         category_orders={'label': URUTAN}, color_discrete_map=WARNA)
            fig.update_layout(showlegend=False, xaxis_title='')
            tampil(fig)


def transisi():
    judul_halaman('Wilayah transisi', 'Wilayah di perbatasan dua cluster: silhouette di bawah 0,2 atau berpindah cluster saat TPT dikeluarkan. Kondisinya perlu dipantau agar tidak tertinggal.')
    with panel('transisi_penuh'):
        tr = data.loc[(data.silhouette < 0.2) | data.berpindah_tanpa_TPT,
                      ['nama_wilayah', 'label', 'silhouette', 'berpindah_tanpa_TPT', 'P0', 'RLS', 'PENGELUARAN', 'IPM']].sort_values('silhouette')
        st.dataframe(tr.round(3), width='stretch', hide_index=True)
        prioritas = data.loc[data.label == 'Prioritas Pembangunan']
        st.markdown(f'Sebagai pembanding, rata-rata cluster Prioritas Pembangunan: kemiskinan **{koma(prioritas.P0.mean())}%** '
                    f'dan lama sekolah **{koma(prioritas.RLS.mean())} tahun**. Rata-rata Jawa Timur: kemiskinan **{koma(data.P0.mean())}%**.')


# ----------------------------------------------------------------------------- navigasi
HALAMAN = {
    'beranda': st.Page(beranda, title='Dashboard', icon=':material/space_dashboard:', default=True),
    'data': st.Page(halaman_data, title='Data dan persiapan', icon=':material/database:', url_path='data'),
    'eda': st.Page(eda, title='Eksplorasi data', icon=':material/query_stats:', url_path='eksplorasi'),
    'seleksi': st.Page(seleksi, title='Seleksi variabel', icon=':material/filter_alt:', url_path='seleksi-variabel'),
    'k': st.Page(penentuan_k, title='Jumlah cluster', icon=':material/tune:', url_path='jumlah-cluster'),
    'hasil': st.Page(hasil_cluster, title='Hasil cluster', icon=':material/hub:', url_path='hasil-cluster'),
    'validasi': st.Page(validasi, title='Validasi', icon=':material/verified:', url_path='validasi'),
    'peta': st.Page(peta, title='Peta sebaran', icon=':material/map:', url_path='peta'),
    'transisi': st.Page(transisi, title='Wilayah transisi', icon=':material/swap_horiz:', url_path='wilayah-transisi'),
}
navigasi = st.navigation({
    'Ringkasan': [HALAMAN['beranda']],
    'Data': [HALAMAN['data'], HALAMAN['eda'], HALAMAN['seleksi']],
    'Model': [HALAMAN['k'], HALAMAN['hasil'], HALAMAN['validasi']],
    'Wilayah': [HALAMAN['peta'], HALAMAN['transisi']],
}, position='sidebar', expanded=True)

try:
    st.logo(str(BASIS / 'static' / 'logo.svg'), size='large', icon_image=str(BASIS / 'static' / 'logo-ikon.svg'))
except Exception:
    pass
with st.sidebar:
    st.markdown('<div class="info-sidebar"><b>Final Project Data Mining</b><br>Kelas B, Kelompok 01<br>'
                'Data BPS 2025, 38 kabupaten/kota</div>', unsafe_allow_html=True)
navigasi.run()
