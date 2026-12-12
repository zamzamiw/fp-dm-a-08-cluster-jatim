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

st.set_page_config(page_title='Cluster Kesejahteraan Jawa Timur', page_icon='🗺️', layout='wide')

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


@st.cache_data(show_spinner='Mengunduh peta batas wilayah (±9 MB)...')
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



def gambar_peta(geo, data, kolom):
    # Peta digambar sebagai poligon (tanpa basemap/CDN eksternal) agar selalu tampil
    from plotly.colors import sample_colorscale
    info = data.set_index('kode_bps')
    fig = go.Figure()
    if kolom != 'label':
        vmin, vmax = data[kolom].min(), data[kolom].max()
        skala = 'Reds' if kolom in ('P0', 'TPT') else 'Greens'
    sudah_legenda = set()
    for fitur in geo['features']:
        kode = fitur['properties']['kode_bps']
        if kode not in info.index:
            continue
        r = info.loc[kode]
        xs, ys = [], []
        for poly in fitur['geometry']['coordinates']:
            ring = poly[0]
            xs += [pt[0] for pt in ring] + [None]
            ys += [pt[1] for pt in ring] + [None]
        if kolom == 'label':
            warna, grup = WARNA[r['label']], r['label']
        else:
            warna = sample_colorscale(skala, [(r[kolom] - vmin) / (vmax - vmin) if vmax > vmin else 0.5])[0]
            grup = None
        teks = (f"<b>{r['nama_wilayah']}</b><br>Cluster: {r['label']}<br>P0: {r['P0']:.2f}%<br>RLS: {r['RLS']:.2f} th"
                f"<br>Pengeluaran: Rp{r['PENGELUARAN']:,.0f} rb<br>IPM: {r['IPM']:.2f}")
        tampil = grup is not None and grup not in sudah_legenda
        if tampil:
            sudah_legenda.add(grup)
        fig.add_trace(go.Scatter(x=xs, y=ys, fill='toself', mode='lines', fillcolor=warna,
                                 line=dict(color='white', width=0.6), hoveron='fills', hoverinfo='text', text=teks,
                                 name=grup or r['nama_wilayah'], legendgroup=grup, showlegend=tampil,
                                 legendrank=URUTAN.index(grup) + 1 if grup else 1000))
    if kolom != 'label':
        fig.add_trace(go.Scatter(x=[None], y=[None], mode='markers', showlegend=False, hoverinfo='skip',
                                 marker=dict(colorscale=skala, cmin=vmin, cmax=vmax, color=[vmin], showscale=True,
                                             colorbar=dict(title=kolom))))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, scaleanchor='x', scaleratio=1)
    fig.update_layout(height=620, margin=dict(l=0, r=0, t=10, b=0), plot_bgcolor='white',
                      legend=dict(orientation='h', yanchor='bottom', y=0.02, xanchor='left', x=0.01,
                                  traceorder='normal'))
    return fig

# ----------------------------------------------------------------------------- tampilan
data_mentah, info_mentah, raw, langkah_dp = muat_data()
hasil = jalankan_model()
data = hasil['data']

st.sidebar.title('Cluster Kesejahteraan Jatim')
st.sidebar.caption('FP Data Mining · Kelas B · Kelompok 01')
halaman = st.sidebar.radio('Halaman', [
    'Beranda', 'Data & Preparation', 'EDA', 'Seleksi Variabel (TPT)', 'Penentuan Jumlah Cluster',
    'Hasil Cluster', 'Peta Sebaran', 'Validasi & Stabilitas', 'Wilayah Transisi'])
st.sidebar.markdown('---')
st.sidebar.caption('Sumber data: BPS RI & BPS Provinsi Jawa Timur, tahun 2025. Peta: GADM v4.0.')


def kartu_cluster():
    cols = st.columns(3)
    for col, lab in zip(cols, URUTAN):
        d = data[data.label == lab]
        col.markdown(f"<div style='border-left:6px solid {WARNA[lab]};padding:6px 12px'>"
                     f"<b>{lab}</b><br><span style='font-size:28px'>{len(d)}</span> wilayah<br>"
                     f"P0 rata-rata {d.P0.mean():.2f}% · IPM {d.IPM.mean():.2f}</div>", unsafe_allow_html=True)


if halaman == 'Beranda':
    st.title('Analisis Cluster Kesejahteraan Kabupaten/Kota di Provinsi Jawa Timur')
    st.markdown('Menggunakan **K-Means** sebagai dasar penentuan **prioritas pembangunan daerah** · data BPS 2025 · 38 kabupaten/kota')
    kartu_cluster()
    st.markdown('')
    c1, c2, c3, c4 = st.columns(4)
    m = hasil['metrik']
    c1.metric('Silhouette', f"{m['Silhouette']:.3f}")
    c2.metric('Davies-Bouldin Index', f"{m['DBI']:.3f}")
    c3.metric('Calinski-Harabasz', f"{m['CHI']:.1f}")
    c4.metric('ARI K-Means vs Ward', f"{m['ARI K-Means vs Ward']:.3f}")
    st.subheader('Alur CRISP-DM')
    st.markdown("""
1. **Business Understanding** — kesejahteraan antar kabupaten/kota timpang; task: *cluster analysis* (data tanpa label).
2. **Data Understanding** — 7 tabel mentah BPS 2025, pemeriksaan kualitas data, EDA 6 indikator.
3. **Data Preparation** — pemisahan blok Jatim, penyeragaman nama, penggabungan, seleksi variabel (TPT dikeluarkan), standardisasi Z-score.
4. **Modeling** — K-Means k = 3 (model utama), Ward sebagai pengecek konsistensi.
5. **Evaluation** — Silhouette, DBI, CHI, stabilitas bootstrap, validasi eksternal dengan IPM.
6. **Deployment** — dashboard ini.
""")
    st.info('Variabel clustering: P0, UHH, HLS, RLS, Pengeluaran per kapita. IPM dipakai sebagai validasi eksternal; '
            'TPT dikeluarkan dari model utama berdasarkan analisis sensitivitas (lihat halaman Seleksi Variabel).')

elif halaman == 'Data & Preparation':
    st.header('Data Understanding & Data Preparation')
    st.subheader('Dataset mentah')
    st.dataframe(info_mentah, width='stretch', hide_index=True)
    pilih = st.selectbox('Lihat isi file mentah', list(FILES))
    st.dataframe(raw[pilih].head(15), width='stretch', hide_index=True)
    st.subheader('Masalah kualitas data yang ditemukan')
    st.markdown("""
- Tabel UHH, HLS, RLS, dan Pengeluaran mencakup **seluruh Indonesia** (579 baris).
- Tabel P0, TPT, dan IPM memuat **baris agregat "Jawa Timur"**.
- **Format nama tidak seragam**: "Kabupaten Pacitan" vs "Pacitan".
- Nilai kosong ditulis **"-"** (wilayah Papua di tabel nasional).
- Ada **nama wilayah ganda** antar provinsi, sehingga blok Jawa Timur diambil berdasarkan posisi.
""")
    st.subheader('Langkah Data Preparation')
    st.dataframe(langkah_dp, width='stretch', hide_index=True)
    st.subheader('Data bersih (38 kabupaten/kota)')
    st.dataframe(data_mentah, width='stretch', hide_index=True)

elif halaman == 'EDA':
    st.header('Exploratory Data Analysis')
    desk = data[INDIKATOR_6].describe().T
    desk['CV (%)'] = desk['std'] / desk['mean'] * 100
    st.subheader('Statistik deskriptif')
    st.dataframe(desk.round(2), width='stretch')
    st.caption('CV = koefisien variasi; makin besar makin timpang antar wilayah.')

    f = st.selectbox('Pilih indikator', INDIKATOR_6 + ['IPM'], format_func=lambda x: KET[x])
    c1, c2 = st.columns(2)
    c1.plotly_chart(px.histogram(data, x=f, nbins=12, color='tipe', marginal='box', title=f'Distribusi {KET[f]}'),
                    width='stretch')
    urut = data.sort_values(f)
    c2.plotly_chart(px.bar(urut, x=f, y='nama_wilayah', color='tipe', orientation='h', height=750,
                           title=f'Peringkat {KET[f]}'), width='stretch')

    st.subheader('Korelasi antar indikator')
    kor = data[INDIKATOR_6].corr().round(2)
    st.plotly_chart(px.imshow(kor, text_auto=True, color_continuous_scale='RdBu_r', zmin=-1, zmax=1, aspect='auto'),
                    width='stretch')
    st.subheader('Kabupaten vs kota')
    st.dataframe(data.groupby('tipe')[INDIKATOR_6].mean().round(2), width='stretch')
    st.markdown('Kota unggul di hampir semua indikator, **kecuali TPT** yang justru lebih tinggi di kota.')

elif halaman == 'Seleksi Variabel (TPT)':
    st.header('Seleksi Variabel: Mengapa TPT Tidak Dipakai di Model Utama')
    kor = data[INDIKATOR_6].corr()['TPT'].drop('TPT').round(3)
    c1, c2 = st.columns([1, 2])
    c1.subheader('Korelasi TPT')
    c1.dataframe(kor.rename('r'), width='stretch')
    c2.plotly_chart(px.scatter(data, x='TPT', y='P0', color='tipe', hover_name='nama_wilayah', trendline=None,
                               title='TPT vs persentase penduduk miskin'), width='stretch')
    st.markdown('TPT berkorelasi **negatif** dengan kemiskinan dan **positif** dengan indikator kesejahteraan lain: '
                'wilayah yang lebih sejahtera justru memiliki pengangguran terbuka lebih tinggi. Di Jawa Timur, TPT lebih '
                'mencerminkan struktur pasar kerja perkotaan vs perdesaan daripada kesejahteraan.')
    st.subheader('Analisis sensitivitas (k = 3)')
    st.dataframe(hasil['sens'], width='stretch', hide_index=True)
    st.subheader('Wilayah yang berpindah cluster bila TPT dikeluarkan')
    st.dataframe(hasil['pindah'], width='stretch', hide_index=True)
    ev = hasil['ev6'][['k', 'silhouette', 'DBI', 'CHI']].merge(hasil['ev5'][['k', 'silhouette', 'DBI', 'CHI']],
                                                               on='k', suffixes=(' (6 var)', ' (5 var)'))
    st.subheader('Perbandingan metrik untuk k = 2–8')
    st.dataframe(ev.round(3), width='stretch', hide_index=True)

elif halaman == 'Penentuan Jumlah Cluster':
    st.header('Penentuan Jumlah Cluster (5 indikator)')
    ev = hasil['ev5']
    c = st.columns(4)
    for col, (kol, judul) in zip(c, [('inertia', 'Elbow (inertia)'), ('silhouette', 'Silhouette ↑'), ('DBI', 'Davies-Bouldin ↓'), ('CHI', 'Calinski-Harabasz ↑')]):
        fig = px.line(ev, x='k', y=kol, markers=True, title=judul)
        fig.add_vline(x=3, line_dash='dot', line_color='grey')
        col.plotly_chart(fig, width='stretch')
    st.dataframe(ev.round(3), width='stretch', hide_index=True)
    st.markdown(f"""
**k = 3 dipilih** karena:
- DBI terendah dan CHI tertinggi berada pada k = 3; Silhouette k = 3 ({ev.loc[ev.k == 3, 'silhouette'].iat[0]:.3f}) hampir setara k = 2 ({ev.loc[ev.k == 2, 'silhouette'].iat[0]:.3f}).
- Elbow: penurunan inertia melandai setelah k = 3.
- Dendrogram Ward: jarak penggabungan terakhir {', '.join(f'{v:.2f}' for v in hasil['Z_last'])} (menjadi 1, 2, 3, 4 cluster).
- 3 kelompok dapat diterjemahkan menjadi prioritas tinggi–sedang–rendah; mulai k = 4 muncul cluster sangat kecil.
""")

elif halaman == 'Hasil Cluster':
    st.header('Hasil Clustering K-Means (k = 3)')
    kartu_cluster()
    st.subheader('Profil cluster (rata-rata, skala asli)')
    profil = data.groupby('label')[INDIKATOR_6 + ['IPM']].mean().loc[URUTAN]
    profil.insert(0, 'jumlah', data.groupby('label').size().loc[URUTAN])
    profil.loc['Rata-rata Jawa Timur'] = [len(data)] + data[INDIKATOR_6 + ['IPM']].mean().tolist()
    st.dataframe(profil.round(2), width='stretch')
    st.caption('TPT dan IPM ditampilkan sebagai informasi, tidak dipakai dalam clustering.')

    cz = data.groupby('label')[FITUR].mean().loc[URUTAN]
    cz = (cz - data[FITUR].mean()) / data[FITUR].std(ddof=0)
    st.plotly_chart(px.imshow(cz.round(2), text_auto=True, color_continuous_scale='RdBu_r', zmin=-2.5, zmax=2.5,
                              aspect='auto', title='Profil cluster dalam Z-score (0 = rata-rata Jawa Timur)'),
                    width='stretch')

    f = st.selectbox('Bandingkan indikator per cluster', FITUR + ['TPT', 'IPM'], format_func=lambda x: KET[x])
    st.plotly_chart(px.box(data, x='label', y=f, color='label', points='all', hover_name='nama_wilayah',
                           category_orders={'label': URUTAN}, color_discrete_map=WARNA), width='stretch')

    st.subheader('Visualisasi PCA 2 dimensi')
    v = hasil['pca_var'] * 100
    fig = px.scatter(data, x='PC1', y='PC2', color='label', hover_name='nama_wilayah', text=data['nama_wilayah'].str.replace('Kabupaten ', ''),
                     category_orders={'label': URUTAN}, color_discrete_map=WARNA, height=600,
                     labels={'PC1': f'PC1 ({v[0]:.1f}%) — makin ke kanan makin sejahtera', 'PC2': f'PC2 ({v[1]:.1f}%)'})
    fig.update_traces(textposition='top center', textfont_size=9, marker_size=11)
    st.plotly_chart(fig, width='stretch')
    st.subheader('Anggota cluster')
    lab = st.radio('Pilih cluster', URUTAN, horizontal=True)
    st.dataframe(data.loc[data.label == lab, ['nama_wilayah'] + FITUR + ['TPT', 'IPM', 'silhouette']]
                 .sort_values('P0', ascending=False).round(3), width='stretch', hide_index=True)

elif halaman == 'Peta Sebaran':
    st.header('Peta Sebaran Cluster Kesejahteraan')
    try:
        geo = muat_geojson()
        warna_ind = st.selectbox('Warnai peta berdasarkan', ['label'] + FITUR + ['TPT', 'IPM'],
                                 format_func=lambda x: 'Cluster' if x == 'label' else KET[x])
        st.plotly_chart(gambar_peta(geo, data, warna_ind), width='stretch')
        tidak = set(data['kode_bps']) - {f['properties']['kode_bps'] for f in geo['features']}
        if tidak:
            st.warning('Tidak ditemukan di peta: ' + ', '.join(data.loc[data.kode_bps.isin(tidak), 'nama_wilayah']))
        st.markdown('Cluster **Prioritas Pembangunan** terkonsentrasi di **Pulau Madura** dan kawasan **Tapal Kuda** '
                    '(Probolinggo, Bondowoso, Situbondo), sedangkan **Sejahtera Tinggi** didominasi wilayah kota.')
    except Exception as e:
        st.error(f'Peta tidak dapat dimuat: {e}')
    st.caption('Batas wilayah: GADM v4.0 (repositori mahendrayudha/indonesia-geojson).')

elif halaman == 'Validasi & Stabilitas':
    st.header('Evaluasi & Validasi')
    m = hasil['metrik']
    c1, c2, c3, c4 = st.columns(4)
    c1.metric('Silhouette', f"{m['Silhouette']:.3f}")
    c2.metric('DBI', f"{m['DBI']:.3f}")
    c3.metric('CHI', f"{m['CHI']:.1f}")
    c4.metric('ARI K-Means vs Ward', f"{m['ARI K-Means vs Ward']:.3f}")
    st.subheader('Konsistensi K-Means vs Ward')
    st.dataframe(pd.crosstab(data['label'], pd.Series(hasil['ward'], name='Ward').map(NAMA_CLUSTER).values,
                             rownames=['K-Means'], colnames=['Ward']), width='stretch')
    st.caption('Ward dipakai sebagai pengecek konsistensi, bukan untuk menentukan algoritma terbaik.')

    st.subheader('Silhouette per wilayah')
    s = data.sort_values(['cluster', 'silhouette'])
    st.plotly_chart(px.bar(s, x='silhouette', y='nama_wilayah', color='label', orientation='h', height=750,
                           color_discrete_map=WARNA, category_orders={'label': URUTAN}), width='stretch')

    st.subheader('Stabilitas bootstrap (500 resampling)')
    with st.spinner('Menghitung stabilitas...'):
        tabel, ari = stabilitas_bootstrap()
    st.dataframe(tabel, width='stretch', hide_index=True)
    st.write(f'ARI bootstrap: rata-rata **{ari.mean():.3f}**, median {np.median(ari):.3f}')

    st.subheader('Validasi eksternal dengan IPM')
    H, p = stats.kruskal(*[data.loc[data.label == lab, 'IPM'] for lab in URUTAN])
    st.write(f'Kruskal-Wallis: H = **{H:.2f}**, p = **{p:.1e}**, epsilon² = {H / (len(data) - 1):.2f}')
    st.dataframe(pd.crosstab(data['label'], data['kategori_IPM']).loc[URUTAN], width='stretch')
    st.plotly_chart(px.box(data, x='label', y='IPM', color='label', points='all', hover_name='nama_wilayah',
                           category_orders={'label': URUTAN}, color_discrete_map=WARNA), width='stretch')

elif halaman == 'Wilayah Transisi':
    st.header('Wilayah Transisi')
    st.markdown('Wilayah dengan **silhouette rendah (< 0,2)** atau yang **berpindah cluster** pada analisis sensitivitas TPT. '
                'Kondisinya mendekati cluster lain sehingga perlu perhatian khusus dalam perencanaan.')
    tr = data.loc[(data.silhouette < 0.2) | data.berpindah_tanpa_TPT,
                  ['nama_wilayah', 'label', 'silhouette', 'berpindah_tanpa_TPT', 'P0', 'RLS', 'PENGELUARAN', 'IPM']].sort_values('silhouette')
    st.dataframe(tr.round(3), width='stretch', hide_index=True)
    rata_prioritas = data.loc[data.label == 'Prioritas Pembangunan', 'P0'].mean()
    st.markdown(f'Rata-rata P0 cluster Prioritas Pembangunan: **{rata_prioritas:.2f}%**; rata-rata Jawa Timur: **{data.P0.mean():.2f}%**.')
