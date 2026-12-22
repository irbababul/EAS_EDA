from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import cdist
from sklearn.cluster import AgglomerativeClustering, DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_score)
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler

st.set_page_config(page_title="EAS Clustering Perilaku Konsumtif", page_icon="📊", layout="wide")
sns.set_theme(style="whitegrid")  # sama seperti notebook

# ----------------------------------------------------------------- TAMPILAN (UI)
# Warna: ink #14213D, teal #0F766E, amber #D98E04, latar #F4F6F9
px.defaults.template = "plotly_white"
px.defaults.color_discrete_sequence = ["#0F766E", "#D98E04", "#14213D", "#C2410C", "#6D5BD0", "#2E86AB"]

STYLE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"], .stApp, .stMarkdown, p, li, label, button, input, textarea {
    font-family: 'Plus Jakarta Sans', sans-serif;
}
.stApp { background: #F4F6F9; }
.block-container { padding-top: 2.2rem; padding-bottom: 4rem; max-width: 1280px; }
header[data-testid="stHeader"] { background: transparent; }

/* Judul */
h1, h2, h3, h4 { font-family: 'Plus Jakarta Sans', sans-serif; color: #14213D; letter-spacing: -0.02em; }
h1 { font-weight: 800; font-size: 2.2rem; }
h2 { font-weight: 700; padding-bottom: .45rem; border-bottom: 3px solid #0F766E; display: inline-block; }
h3 { font-weight: 700; margin-top: 1.4rem; }

/* Banner halaman awal */
.hero {
    background: linear-gradient(120deg, #14213D 0%, #1D3557 55%, #0F766E 100%);
    border-radius: 18px; padding: 2.2rem 2.4rem; margin-bottom: 1.4rem;
    box-shadow: 0 10px 30px rgba(20, 33, 61, .18);
}
.hero h1 { color: #fff; margin: 0 0 .35rem 0; font-size: 2.1rem; }
.hero .sub { color: #CFE7E3; font-size: 1.1rem; font-weight: 500; margin: 0; }
.hero .cap { color: #F2C35B; font-size: .9rem; margin-top: .9rem; font-weight: 600; }

/* Kartu metrik */
[data-testid="stMetric"] {
    background: #FFFFFF; border: 1px solid #E3E8EF; border-left: 5px solid #0F766E;
    border-radius: 12px; padding: 14px 18px; box-shadow: 0 2px 8px rgba(20, 33, 61, .06);
}
[data-testid="stMetricLabel"] { color: #5B6B82; font-weight: 600; }
[data-testid="stMetricValue"] { color: #14213D; font-weight: 800; }

/* Kotak info / sukses / peringatan */
[data-testid="stAlert"] {
    border-radius: 12px; border: 1px solid #E3E8EF; background: #FFFFFF;
    box-shadow: 0 2px 8px rgba(20, 33, 61, .05);
}
[data-testid="stAlert"] p { color: #14213D; }

/* Tab */
.stTabs [data-baseweb="tab-list"] { gap: 6px; border-bottom: 1px solid #D9E0EA; }
.stTabs [data-baseweb="tab"] {
    background: transparent; border-radius: 10px 10px 0 0; padding: 10px 18px; font-weight: 600; color: #5B6B82;
}
.stTabs [aria-selected="true"] { background: #FFFFFF; color: #0F766E; }
.stTabs [data-baseweb="tab-highlight"] { background-color: #0F766E; }

/* Tabel, grafik, dan gambar */
[data-testid="stDataFrame"], [data-testid="stPlotlyChart"], [data-testid="stImage"] {
    background: #FFFFFF; border: 1px solid #E3E8EF; border-radius: 12px; padding: 6px;
    box-shadow: 0 2px 8px rgba(20, 33, 61, .05);
}
[data-testid="stPyplot"] img, [data-testid="stImage"] img { border-radius: 10px; }

/* Input */
div[data-baseweb="select"] > div { border-radius: 10px; background: #FFFFFF; }
.stSlider [data-baseweb="slider"] div[role="slider"] { background-color: #0F766E; box-shadow: none; }
code { background: #E7F1F0; color: #0B5C56; border-radius: 6px; padding: 2px 6px; }

/* Tombol */
.stButton > button {
    background: #0F766E; color: #fff; border: 0; border-radius: 10px; font-weight: 600; padding: .55rem 1rem;
}
.stButton > button:hover { background: #0B5C56; color: #fff; }

/* Sidebar */
section[data-testid="stSidebar"] { background: linear-gradient(180deg, #14213D 0%, #0E1A31 100%); }
section[data-testid="stSidebar"] * { color: #E8EEF7; }
section[data-testid="stSidebar"] h1 { color: #FFFFFF; font-size: 1.35rem; font-weight: 800; }
section[data-testid="stSidebar"] [role="radiogroup"] { gap: 4px; }
section[data-testid="stSidebar"] [role="radiogroup"] > label {
    background: rgba(255, 255, 255, .05); border-radius: 10px; padding: 9px 12px; width: 100%;
}
section[data-testid="stSidebar"] [role="radiogroup"] > label:has(input:checked) {
    background: #0F766E; box-shadow: inset 4px 0 0 #F2C35B;
}
section[data-testid="stSidebar"] [role="radiogroup"] > label > div:first-child { display: none; }
section[data-testid="stSidebar"] .stButton > button { background: #F2C35B; color: #14213D; width: 100%; }
section[data-testid="stSidebar"] .stButton > button:hover { background: #E3B040; color: #14213D; }
</style>
"""
st.markdown(STYLE, unsafe_allow_html=True)

BG_URL = "https://th.bing.com/th/id/OIP.plu9XLG_tfFexpEKawcxTQHaHa?r=0&o=7rm=3&rs=1&pid=ImgDetMain&o=7&rm=3"
st.markdown(
    f"""<style>
    .stApp {{
        background-color: #F4F6F9;
        background-image: linear-gradient(rgba(244,246,249,.45), rgba(244,246,249,.45)), url("{BG_URL}");
        background-size: cover, 100% 100%; background-repeat: no-repeat, no-repeat;
        background-position: center, center; background-attachment: fixed, fixed;
    }}
    [data-testid="stMain"], section.main {{
        background: rgba(244,246,249,.90);
    }}
    /* Kotak info/sukses/peringatan: putih solid + garis warna agar tidak menyatu dengan latar */
    [data-testid="stAlert"], [data-testid="stAlert"] > div {{
        background: #FFFFFF !important;
    }}
    [data-testid="stAlert"] {{
        border: 1px solid #CBD5E1; border-left: 6px solid #0F766E;
        box-shadow: 0 4px 14px rgba(20,33,61,.14);
    }}
    [data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) {{ border-left-color: #2E9E5B; }}
    [data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) {{ border-left-color: #D98E04; }}
    [data-testid="stAlert"]:has([data-testid="stAlertContentError"]) {{ border-left-color: #C2410C; }}
    /* Nilai metrik panjang turun ke baris berikutnya, tidak dipotong titik-titik */
    [data-testid="stMetricValue"], [data-testid="stMetricValue"] > div {{
        white-space: normal !important; overflow: visible !important; text-overflow: clip !important;
        line-height: 1.2; overflow-wrap: anywhere;
    }}
    </style>""",
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------- KONFIGURASI
JUDUL = "Clustering Profil Perilaku Konsumtif Mahasiswa"
SUBJUDUL = "Perbandingan K-Medoids, DBSCAN, dan Agglomerative Clustering"
ANGGOTA = [
    ("Saktio Nur Najwan", "25083010048"),
    ("Muhammad Irbabul Salas", "25083010055"),
    ("Muhammad Fauzan Kamaludin", "25083010068"),
]
CSV_NAME = "DATA_EDAAN_CLEAN.csv"
COLS = ['timestamp', 'persetujuan', 'nama', 'npm', 'fakultas', 'prodi', 'universitas',
        'no_wa', 'usia', 'status_tinggal', 'metode_bayar_fav', 'pemasukan',
        'jam_nongkrong', 'frekuensi_paylater', 'pengeluaran_total',
        'pengeluaran_non_kebutuhan', 'pengeluaran_transport', 'nominal_paylater',
        'frekuensi_belanja_online', 'sisa_uang', 'jumlah_e_wallet',
        'perilaku_impulsif', 'penyesalan_belanja']
LIKERT = {'Sangat Tidak Setuju': 1, 'Tidak Setuju': 2, 'Netral / Cukup': 3,
          'Setuju': 4, 'Sangat Setuju': 5}
PAYLATER = {'Tidak Pernah': 0, 'Jarang': 1, 'Kadang-kadang': 2, 'Sering': 3}
STATUS = {'Kos atau Kontrakan': 1, 'Rumah': 2}
METODE = {'E-Wallet': 1, 'Mobile Banking': 2, 'Tunai (Cash)': 3}
STATUS_INV = {1: 'Kos/Kontrakan', 2: 'Rumah'}
METODE_INV = {1: 'E-Wallet', 2: 'Mobile Banking', 3: 'Tunai (Cash)'}
NUM_COLS = ['usia', 'pemasukan', 'jam_nongkrong', 'frekuensi_paylater', 'pengeluaran_total',
            'pengeluaran_non_kebutuhan', 'pengeluaran_transport', 'nominal_paylater',
            'frekuensi_belanja_online', 'sisa_uang', 'jumlah_e_wallet',
            'perilaku_impulsif', 'penyesalan_belanja']
PROFILE_COLS = ['pemasukan', 'jam_nongkrong', 'frekuensi_paylater', 'pengeluaran_total',
                'pengeluaran_non_kebutuhan', 'pengeluaran_transport', 'nominal_paylater',
                'frekuensi_belanja_online', 'sisa_uang', 'jumlah_e_wallet',
                'perilaku_impulsif', 'penyesalan_belanja']
ILABEL = {'Silhouette': 'Silhouette Score (↑)', 'DBI': 'Davies-Bouldin Index (↓)',
          'CHI': 'Calinski-Harabasz Index (↑)'}


def rp(v):
    return f"Rp {v:,.0f}".replace(",", ".")


# ----------------------------------------------------------------- DATA & MODEL
@st.cache_data
def load_raw(src):
    df = pd.read_csv(src)
    if df.shape[1] != len(COLS):
        raise ValueError(f"CSV punya {df.shape[1]} kolom, seharusnya {len(COLS)}.")
    df.columns = COLS
    df["metode_bayar_fav"] = df["metode_bayar_fav"].replace(
        ["E-Wallet (GoPay, Ovo, Dana, ShopeePay, dll)"], "E-Wallet")
    df["status_tinggal"] = df["status_tinggal"].replace(["Kos", "Kontrakan"], "Kos atau Kontrakan")
    return df


@st.cache_data
def prepare(raw):
    """Pre-processing identik dengan notebook: drop kolom, ordinal encoding,
    one-hot, Min-Max, PCA 5 komponen."""
    df = raw.drop(columns=['timestamp', 'persetujuan', 'nama', 'npm', 'fakultas',
                           'prodi', 'universitas', 'no_wa']).copy()
    for c in ['perilaku_impulsif', 'penyesalan_belanja']:
        df[c] = df[c].astype(str).str.strip().map(LIKERT)
    df['frekuensi_paylater'] = df['frekuensi_paylater'].astype(str).str.strip().map(PAYLATER)
    df['status_tinggal'] = df['status_tinggal'].astype(str).str.strip().map(STATUS)
    df['metode_bayar_fav'] = df['metode_bayar_fav'].astype(str).str.strip().map(METODE)
    df_asli = df.copy()
    enc = pd.get_dummies(df, columns=['status_tinggal', 'metode_bayar_fav'], dtype=int)
    enc[NUM_COLS] = MinMaxScaler().fit_transform(enc[NUM_COLS])
    pca = PCA(n_components=5, random_state=42)
    X = pca.fit_transform(enc)
    return df_asli, enc, X, pca.explained_variance_ratio_ * 100


def metrics(X, labels):
    if len(set(labels)) < 2:
        return np.nan, np.nan, np.nan
    return (silhouette_score(X, labels), davies_bouldin_score(X, labels),
            calinski_harabasz_score(X, labels))


def kmedoids(X, k, max_iter=300):
    """K-Medoids (PAM versi 'alternate', init heuristic) - setara sklearn_extra.KMedoids."""
    D = cdist(X, X)
    med = np.argpartition(np.sum(D / np.sum(D, axis=1)[:, None], axis=0), k)[:k]
    for _ in range(max_iter):
        labels = np.argmin(D[:, med], axis=1)
        new = med.copy()
        for c in range(k):
            idx = np.where(labels == c)[0]
            if len(idx):
                new[c] = idx[np.argmin(D[np.ix_(idx, idx)].sum(axis=1))]
        if np.array_equal(np.sort(new), np.sort(med)):
            break
        med = new
    return np.argmin(D[:, med], axis=1), med


@st.cache_data
def eval_kmedoids(X):
    rows = []
    for k in range(2, 7):
        s, d, c = metrics(X, kmedoids(X, k)[0])
        rows.append({'Jumlah Klaster (k)': k, ILABEL['Silhouette']: round(s, 4),
                     ILABEL['DBI']: round(d, 4), ILABEL['CHI']: round(c, 2)})
    return pd.DataFrame(rows)


@st.cache_data
def eval_dbscan(X):
    rows = []
    for eps in [0.3, 0.5, 0.7, 1.0, 1.5]:
        for ms in [3, 4, 5, 6, 8]:
            lab = DBSCAN(eps=eps, min_samples=ms).fit_predict(X)
            n = len(set(lab)) - (1 if -1 in lab else 0)
            if n >= 2:
                s, d, c = metrics(X, lab)
                rows.append({'Eps': eps, 'Min Samples': ms, 'Jumlah Klaster': n,
                             'Total Noise (-1)': int((lab == -1).sum()),
                             ILABEL['Silhouette']: round(s, 4), ILABEL['DBI']: round(d, 4),
                             ILABEL['CHI']: round(c, 2)})
    return pd.DataFrame(rows).sort_values(ILABEL['Silhouette'], ascending=False).reset_index(drop=True)


@st.cache_data
def eval_agg(X):
    rows = []
    for lk in ['ward', 'complete', 'average', 'single']:
        for k in range(2, 7):
            s, d, c = metrics(X, AgglomerativeClustering(n_clusters=k, linkage=lk).fit_predict(X))
            rows.append({'Linkage': lk, 'Jumlah Klaster (k)': k, ILABEL['Silhouette']: round(s, 4),
                         ILABEL['DBI']: round(d, 4), ILABEL['CHI']: round(c, 2)})
    return pd.DataFrame(rows).sort_values(ILABEL['Silhouette'], ascending=False).reset_index(drop=True)


# ----------------------------------------------------------------- KOMPONEN UI
def cluster_name(v):
    return "Noise (-1)" if v == -1 else f"Cluster {v}"


def show_fig(fig):
    st.pyplot(fig)
    plt.close(fig)


def pca_scatter(X, labels, title, medoids=None, outside_legend=True, var=None):
    """Scatter PCA persis seperti notebook: seaborn, palette Set1, s=100, style=cluster."""
    order = sorted(set(labels))
    fig = plt.figure(figsize=(9, 6))
    sns.scatterplot(
        x=X[:, 0], y=X[:, 1], hue=labels, hue_order=order,
        style=labels, style_order=order, palette='Set1', s=100
    )
    if medoids is not None:
        plt.scatter(
            X[medoids, 0], X[medoids, 1], c='yellow', marker='X',
            s=250, edgecolor='black', label='Medoids'
        )
    xlabel = 'Komponen Utama 1 (PCA 1)'
    ylabel = 'Komponen Utama 2 (PCA 2)'
    if var is not None and len(var) >= 2:
        xlabel += f' ({var[0]:.1f}%)'
        ylabel += f' ({var[1]:.1f}%)'
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    if outside_legend:
        plt.legend(title='Cluster', bbox_to_anchor=(1.05, 1), loc='upper left')
    else:
        plt.legend(title='Cluster')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    return fig


def show_metrics(X, labels, show_noise=True):
    s, d, c = metrics(X, labels)
    n = len(set(labels)) - (1 if -1 in labels else 0)
    if show_noise:
        a, b, c2, d2, e = st.columns(5)
        a.metric("Jumlah klaster", n)
        b.metric("Noise (-1)", int((labels == -1).sum()))
    else:
        a, c2, d2, e = st.columns(4)
        a.metric("Jumlah klaster", n)
    c2.metric("Silhouette ↑", "N/A" if np.isnan(s) else f"{s:.4f}")
    d2.metric("Davies-Bouldin ↓", "N/A" if np.isnan(d) else f"{d:.4f}")
    e.metric("Calinski-Harabasz ↑", "N/A" if np.isnan(c) else f"{c:.2f}")


def show_profile(df_asli, labels):
    d = df_asli.copy()
    d['cluster'] = labels
    d['Cluster'] = d['cluster'].map(cluster_name)
    num = d.groupby('Cluster')[PROFILE_COLS].mean().T
    st.markdown("**Rata-rata tiap variabel per klaster**")
    st.dataframe(num.style.format("{:,.2f}"), width="stretch")
    norm = num.sub(num.min(axis=1), axis=0).div((num.max(axis=1) - num.min(axis=1)).replace(0, 1), axis=0)
    fig = px.imshow(norm, color_continuous_scale="Blues", aspect="auto", text_auto=False,
                    title="Heatmap profil klaster (dinormalisasi per variabel)")
    fig.update_layout(height=430)
    st.plotly_chart(fig, width="stretch")
    c1, c2 = st.columns(2)
    m = (pd.crosstab(d['Cluster'], d['metode_bayar_fav'].map(METODE_INV), normalize='index') * 100).round(1)
    t = (pd.crosstab(d['Cluster'], d['status_tinggal'].map(STATUS_INV), normalize='index') * 100).round(1)
    c1.markdown("**Metode bayar favorit (%)**")
    c1.dataframe(m, width="stretch")
    c2.markdown("**Status tempat tinggal (%)**")
    c2.dataframe(t, width="stretch")


# ----------------------------------------------------------------- HALAMAN
def page_beranda(raw, X, var):
    st.markdown(
        f"""<div class="hero">
        <h1>📊 {JUDUL}</h1>
        <p class="sub">{SUBJUDUL}</p>
        <p class="cap">Akhirnya Liburrrrr</p>
        </div>""",
        unsafe_allow_html=True,
    )
    cols = st.columns(len(ANGGOTA))
    for c, (n, npm) in zip(cols, ANGGOTA):
        c.info(f"**{n}**\n\n{npm}")
    st.markdown("### Latar belakang")
    st.write("Pembayaran digital (e-wallet, mobile banking, QRIS) membuat batas psikologis saat berbelanja "
             "semakin kabur dibanding uang tunai (*pain of paying*). Penelitian sebelumnya umumnya memakai "
             "analisis kausal linear; pemetaan profil konsumen secara multidimensi masih jarang. Proyek ini "
             "mengelompokkan mahasiswa berdasarkan karakteristik transaksinya memakai **clustering**.")
    st.markdown("### Ringkasan data & hasil")
    a, b, c, d = st.columns(4)
    a.metric("Responden", len(raw))
    b.metric("Variabel", 15)
    c.metric("Komponen PCA", f"5 ({var.sum():.2f}%)")
    d.metric("Metode dibandingkan", 3)
    sd = eval_dbscan(X).iloc[0]
    st.success(f"Model terbaik: **DBSCAN (ε = 1.0, MinPts = 3)** — Silhouette {sd.iloc[4]:.4f}, "
               f"DBI {sd.iloc[5]:.4f}, CHI {sd.iloc[6]:.2f}, 6 klaster.")
    st.markdown("### Alur pengerjaban")
    st.markdown("`Pengumpulan data (Google Forms, 150 responden)` → `Preprocessing (encoding + Min-Max)` → "
                "`Reduksi dimensi (PCA, 5 komponen)` → `Clustering (K-Medoids, DBSCAN, Agglomerative)` → "
                "`Evaluasi (Silhouette, DBI, CHI)` → `Profiling klaster` → `Kesimpulan`")


def rupiah(v):
    return f'Rp {int(v):,}'.replace(',', '.')


def eda_fig(idx, df):
    """Kode visualisasi disalin dari notebook."""
    if idx == 0:
        plt.figure(figsize=(10, 6))
        sns.regplot(x='pemasukan', y='pengeluaran_total', data=df,
                    scatter_kws={'s': 80, 'alpha': 0.7, 'color': '#1f77b4'}, line_kws={'color': '#ff7f0e', 'linewidth': 2})
        plt.title('Hubungan Pemasukan vs Total Pengeluaran Bulanan Mahasiswa', fontsize=14, fontweight='bold', pad=15)
        plt.xlabel('Pemasukan Bulanan (Rp per Bulan)', fontsize=12)
        plt.ylabel('Total Pengeluaran Bulanan (Rp per Bulan)', fontsize=12)
        ax = plt.gca()
        ax.get_xaxis().set_major_formatter(plt.FuncFormatter(lambda x, loc: "{:,}".format(int(x))))
        ax.get_yaxis().set_major_formatter(plt.FuncFormatter(lambda x, loc: "{:,}".format(int(x))))
    elif idx == 1:
        avg = df.groupby('fakultas')[['pemasukan', 'pengeluaran_total']].mean().sort_values('pemasukan', ascending=False)
        ax = avg.plot(kind='barh', figsize=(12, 7), color=['#3498db', '#e74c3c'])
        for c in ax.containers:
            ax.bar_label(c, labels=[rupiah(v) if v > 0 else '' for v in c.datavalues], padding=5, fontsize=8, fontweight='bold')
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: rupiah(x)))
        ax.invert_yaxis()
        ax.margins(x=0.25)
        plt.title('Rata-rata Pemasukan dan Pengeluaran per Fakultas', fontsize=14, fontweight='bold', pad=20)
        plt.xlabel('Nominal (Rupiah)', fontsize=12)
        plt.ylabel('Fakultas', fontsize=12)
        plt.legend(['Rata-rata Pemasukan', 'Rata-rata Pengeluaran'], loc='lower right')
    elif idx in (2, 8):
        kol, judul, xl = (('status_tinggal', 'Rata-rata Pemasukan vs. Pengeluaran Mahasiswa Berdasarkan Status Tempat Tinggal', 'Status Tempat Tinggal')
                          if idx == 2 else ('metode_bayar_fav', 'Rata-rata Pemasukan dan Pengeluaran per Metode Pembayaran', 'Metode Pembayaran Favorit'))
        avg = df.groupby(kol)[['pemasukan', 'pengeluaran_total']].mean().sort_values('pemasukan', ascending=False)
        ax = avg.plot(kind='bar', figsize=(12, 7), color=['#3498db', '#e74c3c'])
        for c in ax.containers:
            ax.bar_label(c, labels=[rupiah(v) if v > 0 else '' for v in c.datavalues], padding=5, fontsize=8, fontweight='bold')
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: rupiah(x)))
        plt.title(judul, fontsize=14, fontweight='bold', pad=20)
        plt.xlabel(xl, fontsize=12)
        plt.ylabel('Nominal (Rupiah)', fontsize=12)
        plt.legend(['Rata-rata Pemasukan', 'Rata-rata Pengeluaran'])
        ax.margins(y=0.2)
        plt.xticks(rotation=0)
    elif idx == 3:
        avg = df.groupby('status_tinggal')['pengeluaran_transport'].mean().reset_index().sort_values('pengeluaran_transport', ascending=False)
        plt.figure(figsize=(10, 6))
        batang = plt.bar(avg['status_tinggal'], avg['pengeluaran_transport'], color='#1f77b4', width=0.6)
        plt.title('Rata-rata Pengeluaran Transportasi Berdasarkan Status Tempat Tinggal', fontsize=12, pad=15)
        plt.xlabel('Status Tempat Tinggal', fontsize=11)
        plt.ylabel('Rata-rata Pengeluaran Transportasi (Rp)', fontsize=11)
        plt.xticks(rotation=0, fontsize=11)
        for b in batang:
            h = b.get_height()
            plt.text(b.get_x() + b.get_width() / 2, h + h * 0.02, rupiah(h), ha='center', va='bottom', fontweight='bold', fontsize=11)
        plt.ylim(0, avg['pengeluaran_transport'].max() * 1.15)
    elif idx == 4:
        plt.figure()
        data = pd.to_numeric(df["jam_nongkrong"], errors="coerce").dropna()
        plt.hist(data, bins=range(int(data.min()), int(data.max()) + 2), edgecolor="black")
        plt.axvline(np.mean(data), color="red", linestyle="--", linewidth=2, label=f"Rata-rata ({np.mean(data):.2f})")
        plt.axvline(np.median(data), color="green", linestyle="-", linewidth=2, label=f"Median ({np.median(data):.2f})")
        plt.title("Distribusi Waktu Nongkrong Mahasiswa per Minggu")
        plt.xlabel("Durasi (Jam per Minggu)")
        plt.ylabel("Jumlah Responden")
        plt.legend()
    elif idx == 5:
        g = df.groupby('fakultas')['jam_nongkrong'].mean().sort_values()
        plt.figure(figsize=(9, 5))
        plt.hlines(y=g.index, xmin=0, xmax=g.values, color='skyblue', alpha=0.8, linewidth=2)
        plt.plot(g.values, g.index, "o", markersize=8, color='dodgerblue')
        for val, i in zip(g.values, g.index):
            plt.text(val + 0.1, i, f'{val:.1f}', va='center', fontsize=9)
        plt.xlim(0, max(g.values) + 0.6)
        plt.title('Rata-Rata Durasi Nongkrong per Fakultas', fontsize=12, fontweight='bold')
        plt.xlabel('Rata-Rata Durasi Nongkrong (jam)')
        plt.ylabel('Fakultas')
        plt.grid(axis='x', linestyle='--', alpha=0.5)
    elif idx == 6:
        plt.figure(figsize=(10, 6))
        sns.regplot(x='jam_nongkrong', y='pengeluaran_non_kebutuhan', data=df,
                    scatter_kws={'s': 80, 'alpha': 0.7, 'color': '#1f77b4'}, line_kws={'color': '#ff7f0e', 'linewidth': 2})
        plt.title('Hubungan Durasi Nongkrong vs Pengeluaran Non-Kebutuhan Mahasiswa', fontsize=14, fontweight='bold', pad=15)
        plt.xlabel('Waktu Hiburan/Nongkrong (Jam per Hari)', fontsize=12)
        plt.ylabel('Rata-rata Pengeluaran Non-Kebutuhan (Rp per Bulan)', fontsize=12)
        plt.gca().get_yaxis().set_major_formatter(plt.FuncFormatter(lambda x, loc: "{:,}".format(int(x))))
    else:
        counts = df['metode_bayar_fav'].value_counts()
        fig, ax = plt.subplots(figsize=(7, 7))
        _, texts, autotexts = ax.pie(counts.values, labels=counts.index, autopct='%1.1f%%', startangle=140,
                                     colors=sns.color_palette("pastel")[:len(counts)])
        plt.setp(autotexts, size=11, weight="bold")
        plt.setp(texts, size=11)
        ax.set_title('Persentase Metode Pembayaran Favorit Mahasiswa', fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    return plt.gcf()


EDA_ITEMS = [
    ("Scatter Plot: Hubungan Pemasukan dan Pengeluaran Total",
     "Kenaikan uang bulanan sejalan dengan kenaikan pengeluaran. Mayoritas mahasiswa berpemasukan di bawah Rp 1.000.000 dengan pengeluaran Rp 500.000–1.000.000; yang berpemasukan di atas Rp 2.500.000 pengeluarannya bisa mencapai Rp 2.000.000."),
    ("Diagram Batang: Rata-rata Pemasukan vs Pengeluaran per Fakultas",
     "Fakultas Arsitektur dan Desain tertinggi (pemasukan Rp 1.571.333; pengeluaran Rp 1.175.000), FISIP paling hemat (Rp 986.666; Rp 637.333). Kedokteran: Rp 1.506.666 dan Rp 1.022.666; Ilmu Komputer: Rp 1.075.555 dan Rp 811.622."),
    ("Diagram Batang: Rata-rata Pemasukan vs Pengeluaran per Status Tempat Tinggal",
     "Kos/kontrakan: pemasukan Rp 1.432.087, pengeluaran Rp 1.108.351. Tinggal di rumah: Rp 894.915 dan Rp 604.457."),
    ("Diagram Batang: Rata-rata Pengeluaran Transportasi per Status Tempat Tinggal",
     "Biaya transportasi justru lebih tinggi pada mahasiswa yang tinggal di rumah (Rp 168.178) dibanding anak kos (Rp 136.781), logis karena jarak ke kampus lebih jauh."),
    ("Histogram: Distribusi Waktu Nongkrong Mahasiswa",
     "Rata-rata nongkrong 2,95 jam, median 3 jam; data terbanyak terpusat pada 2–4 jam."),
    ("Diagram Lolipop: Rata-rata Durasi Nongkrong per Fakultas",
     "Arsitektur dan Desain nongkrong paling lama (4,9 jam), Kedokteran paling rendah (1,7 jam)."),
    ("Scatter Plot: Durasi Nongkrong vs Pengeluaran Non-Kebutuhan",
     "Korelasi positif: semakin lama nongkrong (di atas 3 jam), batas bawah pengeluaran non-kebutuhan cenderung ikut naik."),
    ("Diagram Lingkaran: Persentase Metode Pembayaran Favorit",
     "E-Wallet mendominasi (52,7%), Mobile Banking 28,7%, Tunai 18,7%."),
    ("Diagram Batang: Rata-rata Pemasukan vs Pengeluaran per Metode Pembayaran",
     "Arus uang terbesar lewat Mobile Banking (pemasukan Rp 1.504.651; pengeluaran Rp 1.179.069); terkecil Tunai (Rp 916.071; Rp 530.821)."),
]


def page_eda(raw):
    st.header("Eksplorasi Data (EDA)")
    t1, t2 = st.tabs(["Visualisasi", "Data mentah"])
    with t2:
        st.dataframe(raw.drop(columns=['nama', 'npm', 'no_wa']), width="stretch")  # data pribadi disembunyikan
        st.dataframe(raw[['usia', 'pemasukan', 'jam_nongkrong', 'pengeluaran_total', 'pengeluaran_non_kebutuhan',
                          'pengeluaran_transport', 'nominal_paylater', 'sisa_uang', 'jumlah_e_wallet']].describe().T)
    with t1:
        pilih = st.selectbox("Pilih visualisasi", [t for t, _ in EDA_ITEMS])
        idx = [t for t, _ in EDA_ITEMS].index(pilih)
        show_fig(eda_fig(idx, raw))
        st.info(f"**Penjelasan:** {EDA_ITEMS[idx][1]}")


def page_preprocessing(df_asli, enc, var):
    st.header("Preprocessing & Reduksi Dimensi (PCA)")
    st.markdown("""
1. **Pembersihan** — kolom identitas (timestamp, persetujuan, nama, NPM, fakultas, prodi, universitas, no. WA) dibuang; Kos & Kontrakan digabung (kontrakan hanya 2 data); label E-Wallet disingkat.
2. **Ordinal encoding** — Likert (1–5) untuk impulsif & penyesalan belanja; frekuensi PayLater 0–3.
3. **One-Hot Encoding** — status tempat tinggal & metode bayar favorit (data nominal).
4. **Min-Max Scaler** — semua fitur numerik ke rentang 0–1 agar tidak ada variabel yang mendominasi jarak.
5. **PCA 5 komponen** — mengatasi *curse of dimensionality* pada 18 fitur hasil encoding.
""")
    st.latex(r"x_{scaled}=\frac{x-x_{min}}{x_{max}-x_{min}}")
    c1, c2 = st.columns(2)
    c1.markdown("**Data setelah encoding + scaling**")
    c1.dataframe(enc.head(10).round(3), width="stretch")
    tab = pd.DataFrame({'Komponen': [f"PC{i+1}" for i in range(5)], 'Variansi (%)': var.round(2),
                        'Kumulatif (%)': var.cumsum().round(2)})
    c2.markdown("**Variansi terjelaskan PCA**")
    c2.dataframe(tab, hide_index=True, width="stretch")
    fig = go.Figure([go.Bar(x=tab['Komponen'], y=var, name='Per komponen'),
                     go.Scatter(x=tab['Komponen'], y=var.cumsum(), name='Kumulatif', mode='lines+markers')])
    fig.update_layout(title="Scree plot PCA", yaxis_title="Variansi (%)", height=380)
    c2.plotly_chart(fig, width="stretch")
    st.info(f"Lima komponen utama mempertahankan **{var.sum():.2f}%** informasi data asli.")


def page_kmedoids(df_asli, X, var=None):
    st.header("K-Medoids")
    st.write(
        "Algoritma partisi (PAM) yang memakai **titik data nyata (medoid)** sebagai pusat klaster, "
        "sehingga lebih tahan terhadap outlier dibanding K-Means. Jarak: Euclidean."
    )
    st.latex(r"d(x_i,v_j)=\sqrt{\sum_{m=1}^{d}(x_{im}-v_{jm})^2}")

    ev = eval_kmedoids(X)
    st.markdown("**Evaluasi nilai k**")
    st.dataframe(ev, hide_index=True, width="stretch")

    fig = px.line(
        ev, x='Jumlah Klaster (k)', y=ILABEL['Silhouette'],
        markers=True, title="Silhouette per k"
    )
    fig.update_xaxes(dtick=1, tickmode='linear')
    fig.update_layout(height=320)
    st.plotly_chart(fig, width="stretch")

    st.caption(
        "Catatan trade-off: k = 6 unggul pada Silhouette & DBI, sedangkan k = 2 memiliki "
        "Calinski-Harabasz lebih tinggi—pertimbangkan ukuran dan makna tiap segmen."
    )

    k = st.slider("Pilih k", 2, 6, 6)
    labels, med = kmedoids(X, k)
    show_metrics(X, labels, show_noise=False)

    sizes = (
        pd.Series(labels)
        .value_counts()
        .sort_index()
        .rename_axis("Cluster")
        .reset_index(name="Jumlah Anggota")
    )
    sizes["Cluster"] = sizes["Cluster"].map(cluster_name)
    sizes["Medoid (idx)"] = med
    st.dataframe(sizes, hide_index=True, width="stretch")

    show_fig(
        pca_scatter(
            X, labels, f"Visualisasi Klaster K-Medoids (k={k})",
            medoids=med, outside_legend=True, var=var
        )
    )
    show_profile(df_asli, labels)

    if k == 6:
        st.markdown("**Interpretasi (konfigurasi k = 6)**")
        st.markdown("""
- **Cluster 0 (pemasukan terendah, hemat nominal)**: pemasukan dan pengeluaran paling rendah, tetapi porsi non-kebutuhan paling besar (±52% dari pengeluaran).
- **Cluster 1 (pemasukan tertinggi, konsumtif)**: pemasukan, pengeluaran, non-kebutuhan, dan PayLater tertinggi, dengan sisa uang juga terbesar serta e-wallet terbanyak.
- **Cluster 2 (menengah-bawah, sisa uang tipis)**: sisa uang paling sedikit dan penggunaan PayLater cukup sering, sehingga relatif rentan secara finansial.
- **Cluster 3 (jarang nongkrong, pengeluaran terkendali)**: waktu nongkrong, transportasi, dan nominal non-kebutuhan paling rendah, tetapi sisa uangnya tetap kecil.
- **Cluster 4 (pemasukan tinggi, relatif stabil)**: porsi non-kebutuhan paling kecil (±29%), sisa uang besar, dan PayLater tergolong rendah.
- **Cluster 5 (sosial dan aktif belanja online, tanpa PayLater)**: nongkrong terlama, belanja online tersering, dan transportasi tertinggi, tetapi tidak memakai PayLater.
""")


def page_dbscan(df_asli, X):
    st.header("DBSCAN")
    st.write("*Density-Based Spatial Clustering of Applications with Noise*: membentuk klaster dari wilayah "
             "berkepadatan tinggi, tanpa perlu menentukan jumlah klaster, dan menandai titik di area jarang sebagai **noise (-1)**.")
    st.latex(r"N_{\epsilon}(p)=\{q\in D \mid d(p,q)\le\epsilon\}")
    c1, c2, c3 = st.columns(3)
    c1.info("**Core point**\n\nPunya ≥ MinPts tetangga dalam radius ε.")
    c2.info("**Border point**\n\nBukan core, tetapi berada dalam radius ε dari sebuah core point.")
    c3.info("**Noise**\n\nBukan core dan bukan border → label -1.")

    st.subheader("1. Pencarian parameter (grid search)")
    ev = eval_dbscan(X)
    st.dataframe(ev, hide_index=True, width="stretch")
    st.caption("Diurutkan berdasarkan Silhouette. ε = 1.0 menghasilkan 6 klaster tanpa noise untuk MinPts 3–6 (skor sama).")

    st.subheader("2. Coba parameter sendiri")
    a, b = st.columns(2)
    eps = a.slider("Epsilon (ε)", 0.10, 2.00, 1.00, 0.05)
    ms = b.slider("MinPts", 2, 10, 3)
    model = DBSCAN(eps=eps, min_samples=ms).fit(X)
    labels = model.labels_
    show_metrics(X, labels)
    if len(set(labels)) < 2:
        st.warning("Hanya satu klaster/semua noise — metrik tidak dapat dihitung. Coba ε lebih besar atau MinPts lebih kecil.")
    n_core, n_noise = len(model.core_sample_indices_), int((labels == -1).sum())
    show_fig(pca_scatter(X, labels, f"Visualisasi Klaster DBSCAN (eps={eps:g}, min_samples={ms})"))
    # st.caption(f"Core point: {n_core} · Border point: {len(labels) - n_core - n_noise} · Noise: {n_noise}")

    st.subheader("3. Profil klaster")
    show_profile(df_asli, labels)
    st.markdown("**Interpretasi (konfigurasi ε = 1.0, MinPts = 3)**")
    st.markdown("""
- **Cluster 0 (kos, Mobile Banking)**: pemasukan & pengeluaran tertinggi namun keuangan stabil.
- **Cluster 1 (kos, Tunai)**: sangat konservatif, pengeluaran rendah, penyesalan belanja tinggi.
- **Cluster 2 (kos, E-Wallet)**: konsumsi digital aktif dengan rasa bersalah pasca-belanja tertinggi.
- **Cluster 3 (rumah, E-Wallet)**: impulsif tertinggi dan paling bergantung pada PayLater → rentan secara finansial.
- **Cluster 4 (rumah, Tunai)**: fokus kebutuhan dasar (transportasi), menghindari pembelian impulsif.
- **Cluster 5 (rumah, Mobile Banking)**: paling sosial (nongkrong terlama) tetapi tanpa utang digital.
""")
    # st.caption("Catatan: label nomor klaster bisa berbeda bila data/parameter berubah; cocokkan dengan tabel profil di atas.")


def page_dbscan(df_asli, X):
    st.header("DBSCAN")
    st.write("*Density-Based Spatial Clustering of Applications with Noise*: membentuk klaster dari wilayah "
             "berkepadatan tinggi, tanpa perlu menentukan jumlah klaster, dan menandai titik di area jarang sebagai **noise (-1)**.")
    st.latex(r"N_{\epsilon}(p)=\{q\in D \mid d(p,q)\le\epsilon\}")
    c1, c2, c3 = st.columns(3)
    c1.info("**Core point**\n\nPunya ≥ MinPts tetangga dalam radius ε.")
    c2.info("**Border point**\n\nBukan core, tetapi berada dalam radius ε dari sebuah core point.")
    c3.info("**Noise**\n\nBukan core dan bukan border → label -1.")

    st.subheader("1. Pencarian parameter (grid search)")
    ev = eval_dbscan(X)
    st.dataframe(ev, hide_index=True, width="stretch")
    st.caption("Diurutkan berdasarkan Silhouette. ε = 1.0 menghasilkan 6 klaster tanpa noise untuk MinPts 3–6 (skor sama).")

    st.subheader("2. Coba parameter sendiri")
    a, b = st.columns(2)
    eps = a.slider("Epsilon (ε)", 0.10, 2.00, 1.00, 0.05)
    ms = b.slider("MinPts", 2, 10, 3)
    model = DBSCAN(eps=eps, min_samples=ms).fit(X)
    labels = model.labels_
    show_metrics(X, labels)
    if len(set(labels)) < 2:
        st.warning("Hanya satu klaster/semua noise — metrik tidak dapat dihitung. Coba ε lebih besar atau MinPts lebih kecil.")
    n_core, n_noise = len(model.core_sample_indices_), int((labels == -1).sum())
    show_fig(pca_scatter(X, labels, f"Visualisasi Klaster DBSCAN (eps={eps:g}, min_samples={ms})"))
    # st.caption(f"Core point: {n_core} · Border point: {len(labels) - n_core - n_noise} · Noise: {n_noise}")

    st.subheader("3. Profil klaster")
    show_profile(df_asli, labels)
    st.markdown("**Interpretasi (konfigurasi ε = 1.0, MinPts = 3)**")
    st.markdown("""
- **Cluster 0 (kos, Mobile Banking)**: pemasukan & pengeluaran tertinggi namun keuangan stabil.
- **Cluster 1 (kos, Tunai)**: sangat konservatif, pengeluaran rendah, penyesalan belanja tinggi.
- **Cluster 2 (kos, E-Wallet)**: konsumsi digital aktif dengan rasa bersalah pasca-belanja tertinggi.
- **Cluster 3 (rumah, E-Wallet)**: impulsif tertinggi dan paling bergantung pada PayLater → rentan secara finansial.
- **Cluster 4 (rumah, Tunai)**: fokus kebutuhan dasar (transportasi), menghindari pembelian impulsif.
- **Cluster 5 (rumah, Mobile Banking)**: paling sosial (nongkrong terlama) tetapi tanpa utang digital.
""")


def page_agg(df_asli, X):
    st.header("Agglomerative Clustering")
    st.write("Pendekatan hierarkis *bottom-up*: tiap titik dimulai sebagai klaster sendiri, lalu klaster terdekat "
             "digabung bertahap sesuai kriteria *linkage*. Hasilnya dapat dilihat pada dendrogram.")
    ev = eval_agg(X)
    st.dataframe(ev, hide_index=True, width="stretch")
    a, b = st.columns(2)
    lk = a.selectbox("Linkage", ['ward', 'complete', 'average', 'single'])
    k = b.slider("Jumlah klaster (k)", 2, 6, 6)
    labels = AgglomerativeClustering(n_clusters=k, linkage=lk).fit_predict(X)
    show_metrics(X, labels)
    show_fig(pca_scatter(X, labels, f"Visualisasi Klaster Agglomerative (linkage={lk}, k={k})"))
    fig, ax = plt.subplots(figsize=(11, 5))
    dendrogram(linkage(X, method=lk), truncate_mode='lastp', p=30, leaf_rotation=90, leaf_font_size=9, ax=ax)
    ax.set_title(f"Dendrogram Agglomerative Clustering (linkage={lk})", fontsize=14, fontweight="bold")
    ax.set_xlabel("Indeks Sampel / Ukuran Klaster")
    ax.set_ylabel("Jarak Euclidean")
    plt.tight_layout()
    show_fig(fig)
    show_profile(df_asli, labels)

    if lk == 'ward' and k == 6:
        st.markdown("**Interpretasi (konfigurasi linkage = ward, k = 6)**")
        st.markdown("""
- **Cluster 0 (kos, E-Wallet)**: konsumsi digital aktif dengan jumlah e-wallet terbanyak dan penyesalan belanja tertinggi.
- **Cluster 1 (rumah, E-Wallet)**: paling impulsif, paling sering memakai PayLater, dan sisa uang paling sedikit → rentan secara finansial.
- **Cluster 2 (kos, Mobile Banking)**: pemasukan, pengeluaran, dan non-kebutuhan tertinggi, tetapi keuangan tetap stabil (sisa uang terbesar, penyesalan terendah).
- **Cluster 3 (kos, Tunai)**: paling jarang nongkrong, perilaku impulsif rendah, dan sisa uang besar, tetapi penyesalan belanja tergolong tinggi.
- **Cluster 4 (rumah, Mobile Banking)**: paling sosial (nongkrong terlama) dan impulsif tinggi, tetapi nominal PayLater nol.
- **Cluster 5 (rumah, Tunai)**: pemasukan dan pengeluaran terendah, biaya transportasi tertinggi, dan paling tidak impulsif, tetapi nominal PayLater tertinggi.
""")


def page_banding(df_asli, X):
    st.header("Perbandingan Model & Kesimpulan")
    lab_k, _ = kmedoids(X, 6)
    lab_d = DBSCAN(eps=1.0, min_samples=3).fit_predict(X)
    lab_a = AgglomerativeClustering(n_clusters=6, linkage='ward').fit_predict(X)
    rows = []
    for nama, lab in [("K-Medoids (k=6)", lab_k), ("DBSCAN (eps=1, min=3)", lab_d),
                      ("Agglomerative (ward, k=6)", lab_a)]:
        s, d, c = metrics(X, lab)
        rows.append({'Model': nama, 'Jumlah Klaster': len(set(lab)) - (1 if -1 in lab else 0),
                     ILABEL['Silhouette']: round(s, 4), ILABEL['DBI']: round(d, 4), ILABEL['CHI']: round(c, 2)})
    comp = pd.DataFrame(rows)
    st.dataframe(comp, hide_index=True, width="stretch")
    cols = st.columns(3)
    for c, key in zip(cols, ILABEL.values()):
        f = px.bar(comp, x='Model', y=key, color='Model', title=key, text_auto=True)
        f.update_layout(showlegend=False, height=340, xaxis_title=None)
        c.plotly_chart(f, width="stretch")
    ari = adjusted_rand_score(lab_d, lab_a)
    st.info(f"Adjusted Rand Index DBSCAN vs Agglomerative (ward) = **{ari:.3f}** — "
            + ("kedua metode menghasilkan pengelompokan yang identik, menandakan struktur klaster pada data PCA sangat jelas dan terpisah."
               if ari > 0.999 else "pengelompokan keduanya berbeda sebagian."))
    st.markdown("### Kesimpulan")
    st.markdown("""
- **DBSCAN (ε = 1.0, MinPts = 3)** mengungguli K-Medoids pada ketiga metrik internal dan membentuk **6 profil konsumen**.
- Mahasiswa pengguna **pembayaran digital** (e-wallet, mobile banking) cenderung lebih konsumtif, impulsif, dan lebih bergantung pada **PayLater** dibanding pengguna tunai.
- **Status tempat tinggal** menentukan alokasi pengeluaran tetap (mis. transportasi lebih tinggi pada yang tinggal di rumah).
- Temuan ini menjadi dasar program **literasi keuangan** yang menyasar kelompok rentan (mis. pengguna e-wallet yang tinggal di rumah dengan PayLater tinggi).
""")
    st.markdown("### Keterbatasan")
    st.markdown("- Metrik internal dihitung pada ruang PCA 5 dimensi, bukan data asli.\n"
                "- Sampel purposive 150 responden (45 FASILKOM, 15 per fakultas lain) sehingga tidak mewakili seluruh populasi mahasiswa.\n"
                "- Klaster sangat terpisah secara metode bayar & tempat tinggal karena keduanya masuk sebagai fitur one-hot.")


# ----------------------------------------------------------------- MAIN
def main():
    LOGO_URL = "https://yt3.googleusercontent.com/ytc/AGIKgqOl75w_JQoxDhw8HWkdXj21jsk6tEyNiXoNPkxt=s900-c-k-c0x00ffffff-no-rj"
    st.sidebar.markdown(
        f'<h1><img src="{LOGO_URL}" referrerpolicy="no-referrer" alt="logo" '
        'style="width:38px;height:38px;border-radius:8px;object-fit:cover;vertical-align:middle;margin-right:10px;">'
        'MESSI LAGI EAS</h1>',
        unsafe_allow_html=True,
    )
    src = Path(__file__).parent / CSV_NAME
    if src.exists():
        raw = load_raw(str(src))
    else:
        up = st.sidebar.file_uploader(f"Upload '{CSV_NAME}'", type="csv")
        if up is None:
            st.title(f"📊 {JUDUL}")
            st.warning(f"File **{CSV_NAME}** tidak ditemukan. Letakkan di folder yang sama dengan app.py "
                       "atau upload lewat sidebar.")
            st.stop()
        raw = load_raw(up)
    df_asli, enc, X, var = prepare(raw)
    if df_asli.isna().any().any():
        st.sidebar.error("Ada nilai kategori yang tidak dikenali saat encoding. Cek penulisan kategori pada CSV.")
        st.stop()

    if "hide_menu" not in st.session_state:
        st.session_state.hide_menu = False

    if st.session_state.hide_menu:
        menu = ["🏠 Beranda", "🔵 K-Medoids", "🟣 DBSCAN", "🌳 Agglomerative"]
        label_btn = "👁️ Tampilkan Semua Menu"
    else:
        menu = [
            "🏠 Beranda", "🔎 EDA", "⚙️ Preprocessing & PCA", "🔵 K-Medoids",
            "🟣 DBSCAN", "🌳 Agglomerative", "🏆 Perbandingan & Kesimpulan"
        ]
        label_btn = "🙈 Sembunyikan Menu Lain"

    halaman = st.sidebar.radio("Navigasi", menu, label_visibility="collapsed")

    if st.sidebar.button(label_btn):
        st.session_state.hide_menu = not st.session_state.hide_menu
        st.rerun()

    if halaman.endswith("Beranda"):
        page_beranda(raw, X, var)
    elif halaman.endswith("EDA"):
        page_eda(raw)
    elif "Preprocessing" in halaman:
        page_preprocessing(df_asli, enc, var)
    elif "K-Medoids" in halaman:
        page_kmedoids(df_asli, X, var)
    elif "DBSCAN" in halaman:
        page_dbscan(df_asli, X)
    elif "Agglomerative" in halaman:
        page_agg(df_asli, X)
    else:
        page_banding(df_asli, X)


main()
