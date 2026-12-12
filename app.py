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

st.set_page_config(page_title='Atlas Kesejahteraan Jawa Timur', page_icon=':material/map:', layout='wide')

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




# ----------------------------------------------------------------------------- gaya tampilan
import plotly.io as pio

TINTA, AKSEN, REDUP, GARIS = '#16242F', '#1E4D6B', '#5B6B78', '#E3E9EE'
WARNA_TIPE = {'Kabupaten': '#8A9AA6', 'Kota': AKSEN}

pio.templates['atlas'] = go.layout.Template(layout=dict(
    font=dict(family='Plus Jakarta Sans, system-ui, sans-serif', color=TINTA, size=13),
    paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
    colorway=[AKSEN, '#8A9AA6', '#d1495b', '#edae49', '#2e8b57'],
    title=dict(font=dict(size=15, color=TINTA), x=0, xanchor='left', y=0.985, yanchor='top'),
    xaxis=dict(gridcolor=GARIS, zerolinecolor='#C9D3DB', linecolor='#C9D3DB'),
    yaxis=dict(gridcolor=GARIS, zerolinecolor='#C9D3DB', linecolor='#C9D3DB'),
    legend=dict(title_text='', orientation='h', yanchor='bottom', y=1.02, xanchor='left', x=0),
    hoverlabel=dict(font_family='Plus Jakarta Sans, sans-serif', bgcolor='white'),
    margin=dict(l=10, r=10, t=78, b=10)))
pio.templates.default = 'plotly_white+atlas'

st.markdown("""
<style>
@font-face { font-family: 'Plus Jakarta Sans'; font-weight: 400; font-display: swap; src: url('app/static/fonts/plus-jakarta-sans-latin-400-normal.woff2') format('woff2'); }
@font-face { font-family: 'Plus Jakarta Sans'; font-weight: 500 600; font-display: swap; src: url('app/static/fonts/plus-jakarta-sans-latin-500-normal.woff2') format('woff2'); }
@font-face { font-family: 'Plus Jakarta Sans'; font-weight: 700; font-display: swap; src: url('app/static/fonts/plus-jakarta-sans-latin-700-normal.woff2') format('woff2'); }
@font-face { font-family: 'Plus Jakarta Sans'; font-weight: 800 900; font-display: swap; src: url('app/static/fonts/plus-jakarta-sans-latin-800-normal.woff2') format('woff2'); }
.stApp :is(p, li, label, h1, h2, h3, h4, h5, h6, td, th, a, button, input, textarea, div, span):not([data-testid="stIconMaterial"]):not([class*="material"]) {
  font-family: 'Plus Jakarta Sans', system-ui, -apple-system, 'Segoe UI', sans-serif;
}
.block-container { padding-top: 2.2rem; max-width: 1280px; }
h1 { font-weight: 800 !important; letter-spacing: -0.025em; line-height: 1.12 !important; }
h2, h3 { font-weight: 700 !important; letter-spacing: -0.015em; }
.stApp p, .stApp li { line-height: 1.6; }
.stApp .judul-hero { font-size: clamp(2.1rem, 3.8vw, 3.2rem) !important; font-weight: 800 !important; letter-spacing: -0.03em;
  line-height: 1.06 !important; color: #16242F; max-width: 21ch; margin: 0 0 0.7rem 0; }
.stApp .lede { font-size: 1.1rem !important; color: #3F4F5B; max-width: 64ch; margin-bottom: 0.6rem; }
.pengantar { color: #3F4F5B; max-width: 70ch; margin: -0.4rem 0 1.2rem 0; }
.kartu { border: 1px solid #E3E9EE; border-left: 6px solid var(--w); border-radius: 10px; padding: 14px 16px 12px;
  margin-bottom: 12px; background: #FFFFFF; }
.kartu .nama { font-weight: 700; font-size: 1rem; color: #16242F; }
.kartu .ringkas { color: #5B6B78; font-size: 0.88rem; margin-top: 1px; }
.kartu .kepala { display: flex; align-items: flex-start; justify-content: space-between; gap: 12px; }
.kartu .besar { font-size: 2.4rem; font-weight: 800; color: var(--w); line-height: 0.95; font-variant-numeric: tabular-nums; }
.kartu .besar small { display: block; font-size: 0.72rem; font-weight: 500; color: #5B6B78; text-align: right; margin-top: 2px; }
.kartu table.statistik { width: 100%; border-collapse: collapse; margin: 10px 0 8px; font-size: 0.86rem; font-variant-numeric: tabular-nums; }
.kartu table.statistik td { padding: 3px 0; border: none; border-top: 1px solid #EEF2F5; color: #3F4F5B; }
.kartu table.statistik td:last-child { text-align: right; font-weight: 700; color: #16242F; }
.kartu .anggota { font-size: 0.82rem; color: #5B6B78; line-height: 1.45; }
[data-testid="stMetricValue"] { font-weight: 800; font-variant-numeric: tabular-nums; }
[data-testid="stSidebarNav"] { padding-top: 0.4rem; }
.sumber { font-size: 0.8rem; color: #5B6B78; line-height: 1.5; }
@media (max-width: 640px) { .judul-hero { max-width: none; } }
</style>
""", unsafe_allow_html=True)


def tampil(fig):
    if fig.layout.title.text is None:
        fig.update_layout(margin=dict(t=40))
    fig.update_layout(legend_title_text='')
    st.plotly_chart(fig, theme=None, width='stretch', config={'displaylogo': False})


def gambar_peta(geo, data, kolom, tinggi=600, potong=False):
    # Peta digambar sebagai poligon (tanpa basemap/CDN eksternal) agar selalu tampil
    from plotly.colors import sample_colorscale
    info = data.set_index('kode_bps')
    fig = go.Figure()
    if kolom != 'label':
        vmin, vmax = data[kolom].min(), data[kolom].max()
        skala = 'Reds' if kolom in ('P0', 'TPT') else 'Teal'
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
            warna, grup = WARNA[r['label']], r['label']
        else:
            warna = sample_colorscale(skala, [(r[kolom] - vmin) / (vmax - vmin) if vmax > vmin else 0.5])[0]
            grup = None
        teks = (f"<b>{r['nama_wilayah']}</b><br>{r['label']}<br>Kemiskinan {r['P0']:.2f}%<br>"
                f"Rata-rata lama sekolah {r['RLS']:.2f} th<br>Pengeluaran Rp{r['PENGELUARAN']:,.0f} rb/th<br>IPM {r['IPM']:.2f}")
        tampil_legenda = grup is not None and grup not in sudah
        if tampil_legenda:
            sudah.add(grup)
        fig.add_trace(go.Scatter(x=xs, y=ys, fill='toself', mode='lines', fillcolor=warna,
                                 line=dict(color='white', width=0.8), hoveron='fills', hoverinfo='text', text=teks,
                                 name=grup or r['nama_wilayah'], legendgroup=grup, showlegend=tampil_legenda,
                                 legendrank=URUTAN.index(grup) + 1 if grup else 1000))
    if kolom != 'label':
        fig.add_trace(go.Scatter(x=[None], y=[None], mode='markers', showlegend=False, hoverinfo='skip',
                                 marker=dict(colorscale=skala, cmin=vmin, cmax=vmax, color=[vmin], showscale=True,
                                             colorbar=dict(title=dict(text=kolom), thickness=12, len=0.6))))
    # potong=True: fokus ke daratan utama dan Madura (pulau kecil di utara tidak ditampilkan)
    fig.update_xaxes(visible=False, range=[110.85, 116.3] if potong else None, constrain='domain')
    fig.update_yaxes(visible=False, scaleanchor='x', scaleratio=1, range=[-8.85, -6.65] if potong else None, constrain='domain')
    fig.update_layout(height=tinggi, margin=dict(l=0, r=0, t=0, b=0), dragmode='pan',
                      legend=dict(orientation='h', yanchor='top', y=1.0, xanchor='left', x=0.0, bgcolor='rgba(255,255,255,0.85)'))
    return fig


DESKRIPSI = {'Prioritas Pembangunan': 'Kemiskinan tinggi dan pendidikan penduduk dewasa rendah',
             'Menengah': 'Mendekati rata-rata Jawa Timur di semua indikator',
             'Sejahtera Tinggi': 'Wilayah perkotaan dengan kesejahteraan tertinggi'}


def kartu_cluster(data, labels=URUTAN, dengan_anggota=True):
    for lab in labels:
        d = data[data.label == lab].sort_values('P0', ascending=False)
        anggota = ', '.join(d['nama_wilayah'].str.replace('Kabupaten ', ''))
        st.markdown(f"""
<div class="kartu" style="--w:{WARNA[lab]}">
  <div class="kepala"><div><div class="nama">{lab}</div><div class="ringkas">{DESKRIPSI[lab]}</div></div>
    <div class="besar">{len(d)}<small>wilayah</small></div></div>
  <table class="statistik">
    <tr><td>Penduduk miskin</td><td>{koma(d.P0.mean())}%</td></tr>
    <tr><td>Lama sekolah</td><td>{koma(d.RLS.mean())} th</td></tr>
    <tr><td>Pengeluaran/kapita</td><td>Rp{koma(d.PENGELUARAN.mean() / 1000, 1)} jt/th</td></tr>
    <tr><td>IPM</td><td>{koma(d.IPM.mean())}</td></tr>
  </table>
  {f'<div class="anggota">{anggota}</div>' if dengan_anggota else ''}
</div>""", unsafe_allow_html=True)


def koma(x, d=2):
    return f'{x:,.{d}f}'.replace(',', '_').replace('.', ',').replace('_', '.')


def pengantar(teks):
    st.markdown(f'<p class="pengantar">{teks}</p>', unsafe_allow_html=True)


# ----------------------------------------------------------------------------- data
data_mentah, info_mentah, raw, langkah_dp = muat_data()
hasil = jalankan_model()
data = hasil['data']


# ----------------------------------------------------------------------------- halaman
def beranda():
    st.markdown('<p class="judul-hero">Madura dan Tapal Kuda menjadi kantong prioritas pembangunan Jawa Timur</p>',
                unsafe_allow_html=True)
    st.markdown(f'<p class="lede">Pengelompokan {len(data)} kabupaten/kota dengan K-Means berdasarkan kemiskinan, '
                'pendidikan, kesehatan, dan pengeluaran per kapita (data BPS 2025).</p>', unsafe_allow_html=True)
    try:
        tampil(gambar_peta(muat_geojson(), data, 'label', tinggi=470, potong=True))
    except Exception as e:
        st.error(f'Peta belum dapat dimuat: {e}. Pastikan file peta_jatim_kabkota.geojson ada di repositori.')
    kolom = st.columns(3, gap='medium')
    for kol, lab in zip(kolom, URUTAN):
        with kol:
            kartu_cluster(data, [lab])

    st.subheader('Kualitas pengelompokan')
    m = hasil['metrik']
    c1, c2, c3, c4 = st.columns(4)
    c1.metric('Silhouette', koma(m['Silhouette'], 3), border=True,
              help='Seberapa cocok wilayah dengan cluster-nya (−1 s.d. 1). Makin tinggi makin baik.')
    c2.metric('Davies-Bouldin', koma(m['DBI'], 3), border=True,
              help='Rasio sebaran dalam cluster terhadap jarak antar cluster. Makin rendah makin baik.')
    c3.metric('Calinski-Harabasz', koma(m['CHI'], 1), border=True,
              help='Rasio variansi antar cluster terhadap dalam cluster. Makin tinggi makin baik.')
    c4.metric('Kesamaan dengan Ward', koma(m['ARI K-Means vs Ward'], 3), border=True,
              help='Adjusted Rand Index antara K-Means dan Hierarchical Ward. 1 berarti pengelompokannya identik.')

    st.subheader('Alur analisis (CRISP-DM)')
    st.markdown("""
1. **Pemahaman masalah.** Kesejahteraan antar kabupaten/kota timpang; data tidak berlabel sehingga dipakai *cluster analysis*.
2. **Pemahaman data.** Tujuh tabel mentah BPS 2025 diperiksa kualitasnya, lalu dieksplorasi.
3. **Persiapan data.** Blok Jawa Timur dipisahkan, nama diseragamkan, tabel digabung, TPT dikeluarkan, data distandardisasi.
4. **Pemodelan.** K-Means dengan k = 3; Hierarchical Ward dipakai untuk mengecek konsistensi.
5. **Evaluasi.** Silhouette, DBI, CHI, uji stabilitas bootstrap, dan validasi dengan IPM.
6. **Penyajian.** Dashboard ini.
""")


def halaman_data():
    st.title('Data dan persiapan')
    pengantar('Tujuh tabel mentah dari BPS tahun 2025 dibersihkan dan digabung menjadi satu tabel berisi 38 kabupaten/kota.')
    st.subheader('Dataset mentah')
    st.dataframe(info_mentah, width='stretch', hide_index=True)
    pilih = st.selectbox('Lihat isi file mentah', list(FILES), format_func=lambda k: f'{k}: {FILES[k]}')
    st.dataframe(raw[pilih].head(15), width='stretch', hide_index=True)
    kiri, kanan = st.columns(2, gap='large')
    with kiri:
        st.subheader('Masalah yang ditemukan')
        st.markdown("""
- Tabel UHH, HLS, RLS, dan pengeluaran berisi **seluruh Indonesia** (579 baris).
- Tabel P0, TPT, dan IPM memuat **baris total "Jawa Timur"**.
- **Format nama berbeda**: "Kabupaten Pacitan" dan "Pacitan".
- Nilai kosong ditulis **"-"** (wilayah Papua di tabel nasional).
- Ada **nama wilayah ganda** antar provinsi, sehingga blok Jawa Timur diambil berdasarkan posisi.
""")
    with kanan:
        st.subheader('Langkah persiapan')
        st.dataframe(langkah_dp, width='stretch', hide_index=True)
    st.subheader('Data bersih')
    st.dataframe(data_mentah, width='stretch', hide_index=True)


def eda():
    st.title('Eksplorasi data')
    pengantar('Kemiskinan paling timpang antar wilayah (koefisien variasi 44%), sedangkan umur harapan hidup paling merata.')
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
            fig = px.histogram(data, x=f, nbins=12, color='tipe', marginal='box', color_discrete_map=WARNA_TIPE,
                               title=f'Sebaran {KET[f].lower()}')
            tampil(fig)
        with b:
            urut = data.sort_values(f)
            fig = px.bar(urut, x=f, y=urut['nama_wilayah'].str.replace('Kabupaten ', 'Kab. '), color='tipe',
                         orientation='h', height=760, color_discrete_map=WARNA_TIPE, title=f'Peringkat {KET[f].lower()}')
            fig.update_yaxes(title='')
            tampil(fig)
    with t3:
        kor = data[INDIKATOR_6].corr().round(2)
        fig = px.imshow(kor, text_auto=True, color_continuous_scale='RdBu_r', zmin=-1, zmax=1, aspect='auto',
                        title='Korelasi Pearson antar indikator')
        tampil(fig)
        st.markdown('RLS berkorelasi kuat dengan pengeluaran (0,87) dan kemiskinan (−0,82). '
                    'TPT justru searah dengan indikator kesejahteraan; lihat halaman **Seleksi variabel**.')
    with t4:
        st.dataframe(data.groupby('tipe')[INDIKATOR_6].mean().round(2), width='stretch')
        st.markdown('Kota unggul di hampir semua indikator, **kecuali TPT** yang justru lebih tinggi di kota.')


def seleksi():
    st.title('Seleksi variabel')
    pengantar('TPT dikeluarkan dari model utama karena lebih mencerminkan struktur pasar kerja kota dan desa '
              'daripada kesejahteraan.')
    a, b = st.columns([1, 2], gap='large')
    with a:
        st.subheader('Korelasi TPT')
        st.dataframe(data[INDIKATOR_6].corr()['TPT'].drop('TPT').round(3).rename('r'), width='stretch')
    with b:
        fig = px.scatter(data, x='TPT', y='P0', color='tipe', hover_name='nama_wilayah', color_discrete_map=WARNA_TIPE,
                         labels={'TPT': 'TPT (%)', 'P0': 'Penduduk miskin (%)'},
                         title='Makin tinggi TPT, makin rendah kemiskinan')
        fig.update_traces(marker_size=10)
        tampil(fig)
    st.subheader('Analisis sensitivitas (k = 3)')
    st.dataframe(hasil['sens'], width='stretch', hide_index=True)
    st.subheader('Wilayah yang berpindah cluster bila TPT dikeluarkan')
    st.dataframe(hasil['pindah'], width='stretch', hide_index=True)
    st.caption('Kelima kabupaten ber-TPT rendah sehingga ikut terdorong ke cluster prioritas saat TPT dipakai.')
    with st.expander('Perbandingan metrik untuk k = 2 sampai 8'):
        ev = hasil['ev6'][['k', 'silhouette', 'DBI', 'CHI']].merge(hasil['ev5'][['k', 'silhouette', 'DBI', 'CHI']],
                                                                   on='k', suffixes=(' (6 var)', ' (5 var)'))
        st.dataframe(ev.round(3), width='stretch', hide_index=True)


def penentuan_k():
    st.title('Penentuan jumlah cluster')
    ev = hasil['ev5']
    pengantar('Dipilih k = 3: DBI terendah dan CHI tertinggi ada di k = 3, dan tiga kelompok bisa dibaca sebagai '
              'prioritas tinggi, sedang, dan rendah.')
    grafik = st.columns(4)
    for kol, (nama, judul) in zip(grafik, [('inertia', 'Elbow (inertia)'), ('silhouette', 'Silhouette ↑'),
                                          ('DBI', 'Davies-Bouldin ↓'), ('CHI', 'Calinski-Harabasz ↑')]):
        with kol:
            fig = px.line(ev, x='k', y=nama, markers=True, title=judul, height=300)
            fig.update_traces(line_color=AKSEN, marker_size=8)
            fig.add_vline(x=3, line_dash='dot', line_color='#8A9AA6')
            fig.update_layout(title_font_size=13, yaxis_title='')
            tampil(fig)
    st.caption('↑ makin tinggi makin baik; ↓ makin rendah makin baik. Garis titik-titik menandai k = 3.')
    st.dataframe(ev.round(3), width='stretch', hide_index=True)
    st.markdown(f"""
- Silhouette k = 3 ({ev.loc[ev.k == 3, 'silhouette'].iat[0]:.3f}) hampir setara k = 2 ({ev.loc[ev.k == 2, 'silhouette'].iat[0]:.3f}).
- Penurunan inertia melandai setelah k = 3.
- Dendrogram Ward: jarak penggabungan terakhir {', '.join(f'{v:.2f}' for v in hasil['Z_last'])} (menjadi 1, 2, 3, dan 4 cluster).
- Mulai k = 4 muncul cluster yang sangat kecil dan kualitasnya turun tajam.
""")


def hasil_cluster():
    st.title('Hasil cluster')
    pengantar('K-Means dengan k = 3 pada lima indikator. Nama cluster diurutkan dari rata-rata kemiskinan tertinggi.')
    kolom = st.columns(3, gap='medium')
    for kol, lab in zip(kolom, URUTAN):
        with kol:
            kartu_cluster(data, [lab], dengan_anggota=False)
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
                         labels={'PC1': f'PC1 ({v[0]:.1f}%), makin ke kanan makin sejahtera', 'PC2': f'PC2 ({v[1]:.1f}%)'})
        fig.update_traces(textposition='top center', textfont_size=9, marker_size=11)
        tampil(fig)
    with t3:
        lab = st.radio('Cluster', URUTAN, horizontal=True)
        st.dataframe(data.loc[data.label == lab, ['nama_wilayah'] + FITUR + ['TPT', 'IPM', 'silhouette']]
                     .sort_values('P0', ascending=False).round(3), width='stretch', hide_index=True)


def peta():
    st.title('Peta sebaran')
    pengantar('Arahkan kursor ke wilayah untuk melihat angkanya. Pilih indikator untuk mewarnai peta berdasarkan nilainya.')
    try:
        geo = muat_geojson()
        warna = st.selectbox('Warnai peta berdasarkan', ['label'] + FITUR + ['TPT', 'IPM'],
                             format_func=lambda x: 'Cluster' if x == 'label' else KET[x])
        tampil(gambar_peta(geo, data, warna, tinggi=560, potong=True))
        tidak = set(data['kode_bps']) - {f['properties']['kode_bps'] for f in geo['features']}
        if tidak:
            st.warning('Tidak ditemukan di peta: ' + ', '.join(data.loc[data.kode_bps.isin(tidak), 'nama_wilayah']))
    except Exception as e:
        st.error(f'Peta belum dapat dimuat: {e}. Pastikan file peta_jatim_kabkota.geojson ada di repositori.')
    st.caption('Batas wilayah: GADM v4.0 (repositori mahendrayudha/indonesia-geojson). Pulau Bawean (Gresik) dan '
               'Kepulauan Masalembu (Sumenep) di utara tidak ditampilkan agar daratan utama terlihat jelas.')


def validasi():
    st.title('Validasi dan stabilitas')
    pengantar('Pengelompokan diuji dari tiga sisi: konsistensi dengan metode lain, ketahanan terhadap perubahan data, '
              'dan kesesuaian dengan IPM resmi BPS.')
    m = hasil['metrik']
    c = st.columns(4)
    c[0].metric('Silhouette', koma(m['Silhouette'], 3), border=True)
    c[1].metric('Davies-Bouldin', koma(m['DBI'], 3), border=True)
    c[2].metric('Calinski-Harabasz', koma(m['CHI'], 1), border=True)
    c[3].metric('Kesamaan dengan Ward', koma(m['ARI K-Means vs Ward'], 3), border=True)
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
        st.markdown(f'Rata-rata ARI bootstrap **{ari.mean():.3f}** (median {np.median(ari):.3f}). '
                    'Ketiga cluster tetap terbentuk walaupun data diresampling.')
    with t4:
        H, p = stats.kruskal(*[data.loc[data.label == lab, 'IPM'] for lab in URUTAN])
        st.markdown(f'Kruskal-Wallis: H = **{H:.2f}**, p = **{p:.1e}**, epsilon² = {H / (len(data) - 1):.2f}. '
                    'IPM berbeda nyata antar cluster.')
        st.dataframe(pd.crosstab(data['label'], data['kategori_IPM']).loc[URUTAN], width='stretch')
        fig = px.box(data, x='label', y='IPM', color='label', points='all', hover_name='nama_wilayah',
                     category_orders={'label': URUTAN}, color_discrete_map=WARNA)
        fig.update_layout(showlegend=False, xaxis_title='')
        tampil(fig)


def transisi():
    st.title('Wilayah transisi')
    pengantar('Wilayah di perbatasan dua cluster: silhouette di bawah 0,2 atau berpindah cluster saat TPT dikeluarkan. '
              'Kondisinya perlu dipantau agar tidak tertinggal.')
    tr = data.loc[(data.silhouette < 0.2) | data.berpindah_tanpa_TPT,
                  ['nama_wilayah', 'label', 'silhouette', 'berpindah_tanpa_TPT', 'P0', 'RLS', 'PENGELUARAN', 'IPM']].sort_values('silhouette')
    st.dataframe(tr.round(3), width='stretch', hide_index=True)
    prioritas = data.loc[data.label == 'Prioritas Pembangunan']
    st.markdown(f'Sebagai pembanding, rata-rata cluster Prioritas Pembangunan: kemiskinan **{prioritas.P0.mean():.2f}%** '
                f'dan lama sekolah **{prioritas.RLS.mean():.2f} tahun**. Rata-rata Jawa Timur: kemiskinan **{data.P0.mean():.2f}%**.')


# ----------------------------------------------------------------------------- navigasi
navigasi = st.navigation({
    'Ringkasan': [st.Page(beranda, title='Beranda', icon=':material/home:', default=True)],
    'Data': [st.Page(halaman_data, title='Data dan persiapan', icon=':material/database:', url_path='data'),
             st.Page(eda, title='Eksplorasi data', icon=':material/query_stats:', url_path='eksplorasi'),
             st.Page(seleksi, title='Seleksi variabel', icon=':material/filter_alt:', url_path='seleksi-variabel')],
    'Model': [st.Page(penentuan_k, title='Jumlah cluster', icon=':material/tune:', url_path='jumlah-cluster'),
              st.Page(hasil_cluster, title='Hasil cluster', icon=':material/hub:', url_path='hasil-cluster'),
              st.Page(validasi, title='Validasi', icon=':material/verified:', url_path='validasi')],
    'Wilayah': [st.Page(peta, title='Peta sebaran', icon=':material/map:', url_path='peta'),
                st.Page(transisi, title='Wilayah transisi', icon=':material/swap_horiz:', url_path='wilayah-transisi')],
})
with st.sidebar:
    st.markdown('**Atlas Kesejahteraan Jawa Timur**')
    st.markdown('<p class="sumber">Final Project Data Mining, Kelas B, Kelompok 01.<br>'
                'Data: BPS RI dan BPS Provinsi Jawa Timur, 2025.<br>Peta: GADM v4.0.</p>', unsafe_allow_html=True)
navigasi.run()
