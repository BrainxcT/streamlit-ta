"""
Dashboard K-Means Clustering — Kisun Cell Cibubur
Tugas Akhir | Streamlit + MySQL
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, silhouette_samples
import datetime, time, io, base64

# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Dashboard K-Means | Kisun Cell Cibubur",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Global CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
}

[data-testid="collapsedControl"] svg {
    fill: white !important;
    color: white !important;
}
[data-testid="collapsedControl"]:hover {
    background: #0F6E56 !important;
}
/* Juga override tombol expand di dalam sidebar */
button[data-testid="baseButton-headerNoPadding"] {
    background: #1D9E75 !important;
    border-radius: 8px !important;
    color: white !important;
}
.stApp { background: #F5F4F0 !important; }

[data-testid="stSidebar"] {
    background: #FFFFFF !important;
    border-right: 1px solid rgba(0,0,0,.07) !important;
    padding-top: 0 !important;
    top: 0 !important;
}
[data-testid="stSidebar"] section[data-testid="stSidebarContent"] {
    padding: 0 !important;
}
/* Hapus semua gap atas di dalam sidebar */
[data-testid="stSidebar"] > div,
[data-testid="stSidebar"] > div > div {
    padding-top: 0 !important;
    margin-top: 0 !important;
    gap: 0 !important;
}

.stButton > button {
    background: #1D9E75 !important; color: #fff !important;
    border: none !important; border-radius: 8px !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-weight: 600 !important; font-size: 13px !important;
    padding: 0.45rem 1rem !important; transition: background .18s !important;
}
.stButton > button:hover { background: #0F6E56 !important; }
.stButton > button[kind="secondary"] {
    background: #f0efe9 !important; color: #444 !important;
}
.stButton > button[kind="secondary"]:hover { background: #e2e0d8 !important; }

[data-testid="metric-container"] {
    background: #ffffff !important;
    border: 0.5px solid rgba(0,0,0,.09) !important;
    border-radius: 12px !important;
    padding: .85rem 1rem !important;
}
/* Wrapper div metric — display contents agar tidak jadi kotak kosong */
.metric-green, .metric-amber, .metric-red, .metric-blue {
    display: contents !important;
}
.metric-green > div, .metric-amber > div,
.metric-red > div, .metric-blue > div { display: block; }

.metric-green [data-testid="metric-container"] {
    border-top: 3px solid #1D9E75 !important;
    background: linear-gradient(135deg, #fff 60%, #E1F5EE) !important;
}
.metric-amber [data-testid="metric-container"] {
    border-top: 3px solid #F59E0B !important;
    background: linear-gradient(135deg, #fff 60%, #FFF8E1) !important;
}
.metric-red [data-testid="metric-container"] {
    border-top: 3px solid #EF4444 !important;
    background: linear-gradient(135deg, #fff 60%, #FCEBEB) !important;
}
.metric-blue [data-testid="metric-container"] {
    border-top: 3px solid #3B82F6 !important;
    background: linear-gradient(135deg, #fff 60%, #EFF6FF) !important;
}
[data-testid="stMetricValue"]  { font-size: 22px !important; font-weight: 800 !important; color: #1a1a1a !important; }
[data-testid="stMetricLabel"]  { font-size: 11px !important; color: #888 !important; font-weight: 600 !important; text-transform: uppercase; letter-spacing: .04em; }

.sec-title {
    font-size: 13.5px;
    font-weight: 700;
    color: #1a1a1a;
    border-left: 3px solid #1D9E75;
    padding: .3rem 0 .3rem 9px;
    margin: .9rem 0 .5rem;
    line-height: 1.4;
}
.kc-card {
    background: #fff; border-radius: 12px;
    border: 0.5px solid rgba(0,0,0,.08);
    padding: 1.1rem 1.3rem; margin-bottom: .8rem;
    overflow: hidden;
}
/* Hapus box kosong yang kadang muncul dari wrapper div */
.kc-card:empty { display: none !important; }
div[style*="padding:.8rem"]:empty { display: none !important; }
.kc-green  { background:#E1F5EE; border:0.5px solid #1D9E75; border-radius:9px; padding:.8rem 1rem; font-size:13px; color:#0F6E56; margin:.6rem 0; }
.kc-yellow { background:#FFF8E1; border:0.5px solid #FFD54F; border-radius:9px; padding:.8rem 1rem; font-size:13px; color:#7B5E00; margin:.6rem 0; }
.kc-red    { background:#FCEBEB; border:0.5px solid #F09595; border-radius:9px; padding:.8rem 1rem; font-size:13px; color:#A32D2D; margin:.6rem 0; }

.sp { display:inline-block; padding:3px 11px; border-radius:20px; font-size:11.5px; font-weight:600; margin:2px 3px; }
.sp-done    { background:#E1F5EE; color:#0F6E56; border:1px solid #1D9E75; }
.sp-active  { background:#1D9E75; color:#fff; }
.sp-pending { background:#f0efe9; color:#bbb; border:1px solid #ddd; }

.pg-header {
    background: linear-gradient(135deg, #1D9E75 0%, #0D5C45 100%);
    border-radius: 0 0 12px 12px;
    padding: 1rem 2rem;
    margin: 0 -2rem 1.4rem -2rem;
    color: #fff;
    overflow: hidden;
}
.pg-title  { font-size: 20px; font-weight: 800; color: #fff; line-height: 1.2; margin: 0; }
.pg-sub    { font-size: 11.5px; color: rgba(255,255,255,.78); margin: 3px 0 0; }



details > summary {
    font-size: 13px !important; font-weight: 700 !important;
    color: #1a1a1a !important; background: #fff !important;
    border-radius: 8px !important; padding: .5rem .7rem !important;
}
details { border:0.5px solid rgba(0,0,0,.08) !important; border-radius:9px !important; background:#fff !important; margin-bottom:.7rem !important; }
details > div { padding:.8rem 1rem !important; }

[data-testid="stDataFrame"] { border-radius:10px; overflow:hidden; }
.stProgress > div > div { background:#1D9E75 !important; }
[data-testid="stFileUploader"] {
    background:#fff; border-radius:10px;
    border:2px dashed #1D9E75 !important; padding:.7rem !important;
}
#MainMenu, footer, header, .stDeployButton { visibility:hidden !important; }

/* ─ Sembunyikan SEMUA tombol collapse & chevron sidebar ─ */
[data-testid="collapsedControl"]   { display: none !important; }
button[aria-label="Close sidebar"] { display: none !important; }
button[aria-label="Open sidebar"]  { display: none !important; }
/* Tombol << di dalam sidebar */
[data-testid="stSidebarCollapseButton"],
[data-testid="stSidebar"] button[kind="header"],
[data-testid="stSidebar"] > div > div > div > button,
[data-testid="stSidebar"] .st-emotion-cache-h5rgaw { display: none !important; }

/* ─ Sidebar selalu tampil, lebar tetap ─ */
[data-testid="stSidebar"] {
    transform: none !important;
    margin-left: 0 !important;
    left: 0 !important;
    min-width: 220px !important;
    max-width: 220px !important;
    width: 220px !important;
}
[data-testid="stSidebarContent"] { transform: none !important; }

/* ─ Konten utama — padding kiri kanan cukup ─ */
[data-testid="stMainBlockContainer"] {
    padding-left: 2rem !important;
    padding-right: 2rem !important;
    padding-top: 0 !important;
    padding-bottom: 2rem !important;
    max-width: 100% !important;
    overflow-x: hidden !important;
}

/* ─ Block container ─ */
[data-testid="stAppViewBlockContainer"] > div:first-child { min-height: 0 !important; }
.block-container {
    padding-top: 0 !important;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
    max-width: 100% !important;
}
[data-testid="stVerticalBlock"] > div:first-child { margin-top: 0 !important; }

/* ─ Cegah scroll horizontal di seluruh halaman ─ */
html, body {
    overflow-x: hidden !important;
    max-width: 100vw !important;
}
.stApp {
    overflow-x: hidden !important;
    max-width: 100vw !important;
}
[data-testid="stAppViewContainer"] {
    overflow-x: hidden !important;
}
[data-testid="stMain"] {
    overflow-x: hidden !important;
}
/* Pastikan kolom tidak overflow */
[data-testid="column"] {
    min-width: 0 !important;
    overflow: hidden !important;
}
/* Gambar matplotlib tidak melebihi container */
[data-testid="stImage"] img,
.stPlotlyChart, .element-container img {
    max-width: 100% !important;
    height: auto !important;
}

/* ─ Hilangkan toolbar/header kosong bawaan Streamlit ─ */
[data-testid="stToolbar"] { display: none !important; }
[data-testid="stDecoration"] { display: none !important; }
[data-testid="stHeader"] { display: none !important; }
[data-testid="stSidebar"] .stButton > button {
    text-align: left !important;
    justify-content: flex-start !important;
    padding-left: .75rem !important;
    font-size: 12.5px !important;
    padding-top: .38rem !important;
    padding-bottom: .38rem !important;
}
/* Sidebar font konsisten */
[data-testid="stSidebar"] * {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
}
/* Hapus gap atas sidebar — semua level */
[data-testid="stSidebar"] > div:first-child,
[data-testid="stSidebar"] > div:first-child > div,
[data-testid="stSidebar"] [data-testid="stSidebarContent"] > div:first-child,
[data-testid="stSidebar"] .stVerticalBlock > div:first-child {
    padding-top: 0 !important;
    margin-top: 0 !important;
}
</style>
""", unsafe_allow_html=True)


# ─── DB ───────────────────────────────────────────────────────────────────────
from utils.db import verify_login, logout_session, save_analysis_log, save_clustering_results


# ─── State Init ───────────────────────────────────────────────────────────────
def init_state():
    defs = {
        "logged_in": False, "username": "", "full_name": "", "role": "analyst",
        "active_menu": "overview",
        "sidebar_open": True,
        "df_raw": None, "filename": "",
        "data_produk": None, "X_scaled": None, "scaler": None,
        "inertia": None, "K_range": None,
        "kmeans": None, "history": None, "n_iter_conv": 0,
        "n_clusters": 3, "final_dist": [], "silhouette": None,
        "_saved_to_db": False,
    }
    for k, v in defs.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()


# ─── Helpers ──────────────────────────────────────────────────────────────────
def data_ready():
    return st.session_state.get("df_raw") is not None

def clustering_done():
    dp = st.session_state.get("data_produk")
    return dp is not None and "kategori" in dp.columns

def pg_header(title, sub=""):
    st.markdown(f"""
    <div class="pg-header">
      <div class="pg-title">{title}</div>
      {'<div class="pg-sub">'+sub+'</div>' if sub else ''}
    </div>
    """, unsafe_allow_html=True)

def sec(title):
    st.markdown(f'<div class="sec-title">{title}</div>', unsafe_allow_html=True)

def sec_card(title, color="#1D9E75", bg="#E1F5EE"):
    """Section title dengan background badge berwarna."""
    st.markdown(f"""
    <div style="background:{bg};border-radius:8px;padding:.5rem .9rem;
         margin:.8rem 0 .5rem;display:inline-block;
         font-size:13px;font-weight:700;color:{color};
         border-left:3px solid {color};">
      {title}
    </div>""", unsafe_allow_html=True)

def info_box(html, kind="green"):
    st.markdown(f'<div class="kc-{kind}">{html}</div>', unsafe_allow_html=True)

def metric_card(label, value, icon="", color="#1D9E75", bg="#E1F5EE", text_color="#0F6E56", sub=""):
    """Metric card berwarna — pengganti st.metric wrapper."""
    sub_html = f'<div style="font-size:10px;color:{text_color};opacity:.7;margin-top:3px;">{sub}</div>' if sub else ""
    st.markdown(f"""
    <div style="background:{bg};border-radius:12px;padding:.9rem 1.1rem;
         border-left:4px solid {color};border:0.5px solid {color}33;
         margin-bottom:.2rem;">
      <div style="font-size:10px;font-weight:700;color:{text_color};
           text-transform:uppercase;letter-spacing:.05em;margin-bottom:4px;">
        {icon} {label}
      </div>
      <div style="font-size:20px;font-weight:800;color:#1a1a1a;line-height:1.15;
           word-break:break-word;">
        {value}
      </div>
      {sub_html}
    </div>
    """, unsafe_allow_html=True)

WARNA_KAT = {"Sangat Laku": "#1D9E75", "Sedang": "#F59E0B", "Tidak Laku": "#EF4444"}

def fig_style(fig, ax):
    ax.set_facecolor("#FAFAF8")
    ax.spines[["top","right"]].set_visible(False)
    fig.patch.set_facecolor("#FFFFFF")
    plt.tight_layout(pad=1.5)


# ─── LOGIN ────────────────────────────────────────────────────────────────────
def login_page():
    c1, c2, c3 = st.columns([1, 1.1, 1])
    with c2:
        st.markdown("<br><br>", unsafe_allow_html=True)
        st.markdown("""
        <div style="background:#fff;border-radius:16px;border:0.5px solid rgba(0,0,0,.1);
             padding:2.2rem 2rem 1.8rem;box-shadow:0 4px 24px rgba(0,0,0,.06);">
          <div style="text-align:center;margin-bottom:1.6rem;">
            <div style="font-size:40px;margin-bottom:.4rem;">📊</div>
            <div style="font-size:20px;font-weight:800;color:#1D9E75;margin-bottom:3px;">Kisun Cell Cibubur</div>
            <div style="font-size:12px;color:#888;">Analisis K-Means 3 Cluster Produk Penjualan</div>
          </div>
        </div>
        """, unsafe_allow_html=True)
        with st.form("login_form"):
            st.markdown("##### 🔐 Masuk ke Dashboard")
            user = st.text_input("Username", placeholder="Masukkan username")
            pwd  = st.text_input("Password", type="password", placeholder="Masukkan password")
            sub  = st.form_submit_button("Masuk →", use_container_width=True)
            if sub:
                result = verify_login(user, pwd)
                if result:
                    st.session_state.logged_in  = True
                    st.session_state.username   = result["username"]
                    st.session_state.full_name  = result.get("full_name", user)
                    st.session_state.role       = result.get("role", "analyst")
                    st.session_state.login_time = datetime.datetime.now()
                    st.rerun()
                else:
                    st.error("❌ Username atau password salah.")
        st.markdown("""
        <div style="background:#f0fdf8;border-radius:8px;padding:9px 12px;
             font-size:12px;color:#555;margin-top:.5rem;text-align:center;">
        💡 Demo: <b>admin</b> / admin123 &nbsp;·&nbsp; <b>kisun</b> / kisun2025
        </div>
        """, unsafe_allow_html=True)


# ─── SIDEBAR ──────────────────────────────────────────────────────────────────
def sidebar():
    with st.sidebar:
        st.markdown("""
        <div style="background:linear-gradient(135deg,#1D9E75,#0D5C45);
             padding:.9rem 1rem .9rem .9rem;
             margin:-4rem -1rem .6rem -1rem;
             display:flex;align-items:center;gap:10px;">
          <div style="background:rgba(255,255,255,.18);border-radius:7px;
               width:32px;height:32px;display:flex;align-items:center;
               justify-content:center;font-size:16px;flex-shrink:0;">📊</div>
          <div style="min-width:0;flex:1;">
            <div style="font-size:12.5px;font-weight:800;color:#fff;
                 line-height:1.25;white-space:nowrap;overflow:hidden;
                 text-overflow:ellipsis;">Kisun Cell Cibubur</div>
            <div style="font-size:9px;color:rgba(255,255,255,.7);
                 line-height:1.3;margin-top:1px;">K-Means Dashboard</div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        MENU = [
            ("🏠", "Overview",               "overview"),
            ("📁", "Upload Data",            "upload"),
            ("🛒", "Data Penjualan",         "data_penjualan"),
            ("SEP", "── ANALISIS ──",        ""),
            ("⚙️",  "Preprocessing & Analisis", "analisis"),
            ("📊", "Hasil Clustering",       "hasil"),
            ("SEP", "── OUTPUT ──",          ""),
            ("📥", "Export PDF",             "export"),
        ]

        am = st.session_state.get("active_menu", "overview")
        for item in MENU:
            if item[0] == "SEP":
                st.markdown(
                    f"<div style='font-size:9.5px;color:#bbb;font-weight:700;"
                    f"padding:6px 4px 2px;letter-spacing:.06em;'>{item[1]}</div>",
                    unsafe_allow_html=True)
                continue
            icon, label, key = item
            is_active = (am == key)
            if st.button(f"{icon}  {label}", key=f"nav_{key}",
                         use_container_width=True,
                         type="primary" if is_active else "secondary"):
                st.session_state.active_menu = key
                st.rerun()

        st.markdown("<hr style='border:none;border-top:0.5px solid rgba(0,0,0,.07);margin:.8rem 0;'>",
                    unsafe_allow_html=True)

        uname = st.session_state.get("username", "")
        fname = st.session_state.get("full_name", uname)
        role  = st.session_state.get("role", "analyst")
        st.markdown(f"""
        <div style="background:#f0fdf8;border-radius:10px;padding:8px 10px;
             display:flex;align-items:center;gap:8px;margin-bottom:.5rem;">
          <div style="background:#1D9E75;border-radius:50%;width:28px;height:28px;
               display:flex;align-items:center;justify-content:center;
               color:#fff;font-size:12px;font-weight:800;flex-shrink:0;">
               {uname[0].upper() if uname else 'U'}</div>
          <div>
            <div style="font-size:12px;font-weight:700;color:#1a1a1a;">{fname}</div>
            <div style="font-size:10px;color:#888;">{role}</div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        if st.button("🚪  Logout", use_container_width=True, key="btn_logout"):
            logout_session(uname)
            for k in list(st.session_state.keys()):
                del st.session_state[k]
            st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
def page_overview():
    pg_header("🏠 Overview", "Analisis K-Means 3 Cluster Produk Penjualan · Kisun Cell Cibubur")

    _df_raw = st.session_state.get("df_raw")
    df = _df_raw if _df_raw is not None else pd.DataFrame()
    _dp_raw = st.session_state.get("data_produk")
    dp = _dp_raw if _dp_raw is not None else pd.DataFrame()
    sc   = st.session_state.get("silhouette")
    done = clustering_done()

    # ── Progress pills ────────────────────────────────────────────────────────
    STEPS = ["Upload","Preprocessing","Elbow","Clustering","Labeling","Evaluasi","Export"]
    step = 0
    if data_ready():                                           step = 1
    if st.session_state.get("X_scaled") is not None:          step = 2
    if st.session_state.get("inertia"):                        step = 3
    if st.session_state.get("history"):                        step = 4
    if done:                                                   step = 5
    if sc:                                                     step = 6
    pills = ""
    for i, s in enumerate(STEPS):
        cls = "sp-done" if i < step else "sp-active" if i == step else "sp-pending"
        pfx = "✓ " if i < step else "▶ " if i == step else ""
        pills += f"<span class='sp {cls}'>{pfx}{s}</span>"
    st.markdown(f'<div style="margin-bottom:.8rem;">{pills}</div>', unsafe_allow_html=True)

    if not done:
        info_box("💡 <b>Panduan:</b> Upload Data → Preprocessing &amp; Analisis → Hasil Clustering → Export PDF")
        st.markdown('<div class="kc-card">', unsafe_allow_html=True)
        st.markdown("""
        **K-Means Clustering** mengelompokkan produk berdasarkan pola penjualan.

        **Fitur:** `jumlah_transaksi` · `total_penjualan`

        **Kategori output:**
        - 🟢 **Sangat Laku** — transaksi & penjualan tertinggi
        - 🟡 **Sedang** — performa menengah
        - 🔴 **Tidak Laku** — transaksi & penjualan terendah
        """)
        st.markdown('</div>', unsafe_allow_html=True)
        return

    cats = [k for k in ["Sangat Laku","Sedang","Tidak Laku"] if k in dp["kategori"].values]
    jumlah = [len(dp[dp["kategori"]==k]) for k in cats]
    omzet  = [dp[dp["kategori"]==k]["total_penjualan"].sum() for k in cats]
    rata_trx = [dp[dp["kategori"]==k]["jumlah_transaksi"].mean() for k in cats]

    # ── 5 Metric Cards ────────────────────────────────────────────────────────
    top_prod = dp.sort_values("jumlah_transaksi", ascending=False).iloc[0] if not dp.empty else None
    top_name = top_prod["nama_item"] if top_prod is not None else "—"
    top_kat  = top_prod["kategori"]  if top_prod is not None else "—"
    kat_color = {"Sangat Laku":"#1D9E75","Sedang":"#F59E0B","Tidak Laku":"#EF4444"}

    c1,c2,c3,c4,c5 = st.columns(5)
    with c1:
        metric_card("Total Produk", f"{len(dp)}", "📦", "#1D9E75","#E1F5EE","#0F6E56",
                    sub="jenis item unik")
    with c2:
        metric_card("Total Transaksi", f"{len(df):,}", "🧾", "#3B82F6","#EFF6FF","#1D4ED8",
                    sub="dalam 3 bulan")
    with c3:
        total_omz = df["harga_jual"].sum() if not df.empty and "harga_jual" in df.columns else 0
        metric_card("Total Pendapatan", f"Rp {total_omz/1e6:.2f} jt", "💰","#F59E0B","#FFF8E1","#92400E",
                    sub="omzet kotor")
    with c4:
        interp_short = "Clustering Baik" if sc>=.5 else "Clustering Sedang" if sc>=.25 else "Kurang Baik"
        metric_card("Silhouette Score", f"{sc:.3f}", "📊","#8B5CF6","#F5F3FF","#6D28D9",
                    sub=interp_short)
    with c5:
        c_top = kat_color.get(top_kat, "#888")
        metric_card("Produk Terlaris", top_name[:20], "🏆","#EF4444","#FEF2F2","#991B1B",
                    sub=top_kat)

    st.markdown("<div style='height:.8rem;'></div>", unsafe_allow_html=True)

    # ── Grid 2x2 Charts ───────────────────────────────────────────────────────
    col_L, col_R = st.columns(2)

    # Chart 1: Donut distribusi
    with col_L:
        st.markdown('<div class="kc-card" style="padding:.9rem;">', unsafe_allow_html=True)
        st.markdown("""<div style='background:#E1F5EE;border-radius:7px;padding:.35rem .8rem;margin-bottom:.4rem;'><div style='font-size:12px;font-weight:700;color:#0F6E56;'>Distribusi Kategori Produk</div><div style='font-size:10px;color:#0F6E56;opacity:.75;margin-top:1px;'>Jumlah produk per cluster K-Means</div></div>""", unsafe_allow_html=True)
        fig1, ax1 = plt.subplots(figsize=(4.0, 3.2))
        wedges, texts, autos = ax1.pie(
            jumlah, labels=None,
            colors=[WARNA_KAT[k] for k in cats],
            autopct="%1.1f%%", startangle=90,
            pctdistance=.75,
            wedgeprops=dict(edgecolor="white", linewidth=3, width=0.55))
        for t in autos:
            t.set_fontsize(8.5); t.set_fontweight("bold"); t.set_color("white")
        legend_labels = [f"{k} ({v})" for k,v in zip(cats, jumlah)]
        ax1.legend(wedges, legend_labels, loc="lower center",
                   bbox_to_anchor=(.5,-.08), ncol=3, fontsize=8,
                   frameon=False)
        fig1.patch.set_facecolor("#fff")
        plt.tight_layout(pad=1)
        st.pyplot(fig1, use_container_width=True); plt.close()
        st.markdown('</div>', unsafe_allow_html=True)

    # Chart 2: Bar total penjualan per kategori
    with col_R:
        st.markdown('<div class="kc-card" style="padding:1rem;">', unsafe_allow_html=True)
        st.markdown("""<div style='background:#EFF6FF;border-radius:7px;padding:.35rem .8rem;margin-bottom:.4rem;'><div style='font-size:12px;font-weight:700;color:#1D4ED8;'>Total Penjualan per Kategori</div><div style='font-size:10px;color:#1D4ED8;opacity:.75;margin-top:1px;'>Perbandingan omzet dalam Rupiah</div></div>""", unsafe_allow_html=True)
        fig2, ax2 = plt.subplots(figsize=(4.0, 3.2))
        bars2 = ax2.bar(cats, omzet,
                        color=[WARNA_KAT[k] for k in cats],
                        edgecolor="none", width=.5, zorder=3)
        for b, v in zip(bars2, omzet):
            ax2.text(b.get_x()+b.get_width()/2, b.get_height()*1.02,
                     f"Rp {v/1e6:.1f}jt", ha="center", va="bottom",
                     fontsize=8, fontweight="bold", color="#333")
        ax2.set_ylabel("Omzet (Rp)", fontsize=8)
        ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x,_: f"Rp {x/1e6:.0f}jt"))
        ax2.tick_params(labelsize=8); ax2.grid(axis="y", alpha=.25, zorder=0)
        ax2.set_ylim(0, max(omzet)*1.18)
        fig_style(fig2, ax2)
        st.pyplot(fig2, use_container_width=True); plt.close()
        st.markdown('</div>', unsafe_allow_html=True)

    col_L2, col_R2 = st.columns(2)

    # Chart 3: Line rata-rata transaksi per kategori
    with col_L2:
        st.markdown('<div class="kc-card" style="padding:1rem;">', unsafe_allow_html=True)
        st.markdown("""<div style='background:#E1F5EE;border-radius:7px;padding:.35rem .8rem;margin-bottom:.4rem;'><div style='font-size:12px;font-weight:700;color:#0F6E56;'>Rata-rata Transaksi per Kategori</div><div style='font-size:10px;color:#0F6E56;opacity:.75;margin-top:1px;'>Frekuensi penjualan rata-rata tiap cluster</div></div>""", unsafe_allow_html=True)
        cats_sorted = sorted(cats, key=lambda k: rata_trx[cats.index(k)])
        rt_sorted   = [rata_trx[cats.index(k)] for k in cats_sorted]
        fig3, ax3 = plt.subplots(figsize=(4.0, 3.2))
        ax3.plot(cats_sorted, rt_sorted, marker="o", color="#1D9E75",
                 linewidth=2, markersize=6, markerfacecolor="white",
                 markeredgewidth=2, zorder=3)
        ax3.fill_between(cats_sorted, rt_sorted, alpha=.12, color="#1D9E75")
        for x, y in zip(cats_sorted, rt_sorted):
            ax3.annotate(f"{y:.1f}x", (x, y), textcoords="offset points",
                         xytext=(0, 8), ha="center", fontsize=8,
                         fontweight="bold", color="#0F6E56")
        ax3.set_ylabel("Rata-rata Transaksi", fontsize=8)
        ax3.set_ylim(0, max(rt_sorted)*1.25)
        ax3.tick_params(labelsize=8); ax3.grid(axis="y", alpha=.25)
        fig_style(fig3, ax3)
        st.pyplot(fig3, use_container_width=True); plt.close()
        st.markdown('</div>', unsafe_allow_html=True)

    # Chart 4: Scatter plot clustering
    with col_R2:
        st.markdown('<div class="kc-card" style="padding:1rem;">', unsafe_allow_html=True)
        st.markdown("""<div style='background:#FFF8E1;border-radius:7px;padding:.35rem .8rem;margin-bottom:.4rem;'><div style='font-size:12px;font-weight:700;color:#92400E;'>Scatter Plot Clustering</div><div style='font-size:10px;color:#92400E;opacity:.75;margin-top:1px;'>Jumlah transaksi vs total penjualan</div></div>""", unsafe_allow_html=True)
        fig4, ax4 = plt.subplots(figsize=(4.0, 3.2))
        for kat in cats:
            sub = dp[dp["kategori"]==kat]
            ax4.scatter(sub["jumlah_transaksi"], sub["total_penjualan"],
                        c=WARNA_KAT[kat], label=kat, s=50,
                        edgecolors="white", linewidths=1, zorder=3, alpha=.9)
        ax4.set_xlabel("Jml Transaksi", fontsize=8)
        ax4.set_ylabel("Penjualan (Rp jt)", fontsize=8)
        ax4.yaxis.set_major_formatter(plt.FuncFormatter(
            lambda x,_: f"{x/1e6:.1f}" if x>=1e6 else f"{x/1e3:.0f}k"))
        ax4.legend(fontsize=7.5, loc="upper left"); ax4.grid(True, alpha=.2)
        ax4.tick_params(labelsize=7.5)
        fig_style(fig4, ax4)
        st.pyplot(fig4, use_container_width=True); plt.close()
        st.markdown('</div>', unsafe_allow_html=True)

    # ── Bar Chart Top 10 ──────────────────────────────────────────────────────
    st.markdown('<div class="kc-card" style="padding:1rem;">', unsafe_allow_html=True)
    st.markdown("""<div style='background:#FEF2F2;border-radius:7px;padding:.35rem .8rem;margin-bottom:.4rem;'><div style='font-size:12px;font-weight:700;color:#991B1B;'>Top 10 Produk berdasarkan Jumlah Transaksi</div><div style='font-size:10px;color:#991B1B;opacity:.75;margin-top:1px;'>Produk paling sering dibeli pelanggan</div></div>""", unsafe_allow_html=True)

    top10 = dp.sort_values("jumlah_transaksi", ascending=False).head(10)
    bar_colors = [WARNA_KAT.get(r["kategori"], "#888") for _, r in top10.iterrows()]

    fig5, ax5 = plt.subplots(figsize=(8, 3.2))
    bars5 = ax5.barh(top10["nama_item"][::-1], top10["jumlah_transaksi"][::-1],
                     color=bar_colors[::-1], edgecolor="none", height=.55, zorder=3)
    for b, v in zip(bars5, top10["jumlah_transaksi"][::-1]):
        ax5.text(v + .5, b.get_y()+b.get_height()/2,
                 f"{v}x", va="center", fontsize=8.5, fontweight="bold", color="#333")
    ax5.set_xlabel("Jumlah Transaksi", fontsize=9)
    ax5.set_xlim(0, top10["jumlah_transaksi"].max()*1.12)
    ax5.tick_params(labelsize=8.5); ax5.grid(axis="x", alpha=.25, zorder=0)
    # Legend
    from matplotlib.patches import Patch
    legend_el = [Patch(facecolor=WARNA_KAT[k], label=k) for k in cats if k in WARNA_KAT]
    ax5.legend(handles=legend_el, loc="lower right", fontsize=8.5, frameon=True)
    fig_style(fig5, ax5)
    st.pyplot(fig5, use_container_width=True); plt.close()
    st.markdown('</div>', unsafe_allow_html=True)

    # ── Silhouette compact ────────────────────────────────────────────────────
    nc = st.session_state.get("n_clusters", 3)
    silhouette_vals = silhouette_samples(st.session_state.X_scaled, dp["cluster"])
    kat_map = {c: dp[dp["cluster"]==c]["kategori"].iloc[0]
               for c in sorted(dp["cluster"].unique())}
    KAT_SIL_COLOR = {"Sangat Laku":"#1D9E75","Sedang":"#F59E0B","Tidak Laku":"#EF4444"}

    col_s1, col_s2 = st.columns([1.7, 1])
    with col_s1:
        st.markdown('<div class="kc-card" style="padding:1rem;">', unsafe_allow_html=True)
        st.markdown("""<div style='background:#F5F3FF;border-radius:7px;padding:.35rem .8rem;margin-bottom:.4rem;'><div style='font-size:12px;font-weight:700;color:#6D28D9;'>Silhouette Plot</div></div>""", unsafe_allow_html=True)
        fig6, ax6 = plt.subplots(figsize=(5.5, 3.0))
        y_lower = 10
        for i, c in enumerate(sorted(dp["cluster"].unique())):
            vals = np.sort(silhouette_vals[dp["cluster"]==c])
            y_upper = y_lower + vals.shape[0]
            ax6.fill_betweenx(np.arange(y_lower, y_upper), 0, vals,
                              alpha=.85, color=KAT_SIL_COLOR.get(kat_map[c],"#888"),
                              label=f"Cluster {c} ({kat_map[c]})")
            ax6.text(-0.06, y_lower+vals.shape[0]/2, kat_map[c], fontsize=8, va="center")
            y_lower = y_upper + 5
        ax6.axvline(x=sc, color="red", linestyle="--", linewidth=1.5, label=f"Avg: {sc:.3f}")
        ax6.set_xlabel("Nilai Silhouette", fontsize=8); ax6.set_ylabel("Produk", fontsize=8)
        ax6.set_title(f"Silhouette Plot — K={nc}", fontsize=10, fontweight="bold")
        ax6.set_xlim(-.2, 1.0); ax6.legend(loc="lower right", fontsize=7.5)
        fig_style(fig6, ax6); st.pyplot(fig6, use_container_width=True); plt.close()
        st.markdown('</div>', unsafe_allow_html=True)

    with col_s2:
        st.markdown('<div class="kc-card">', unsafe_allow_html=True)
        st.markdown("""<div style='background:#F5F3FF;border-radius:7px;padding:.35rem .8rem;margin-bottom:.4rem;'><div style='font-size:12px;font-weight:700;color:#6D28D9;'>Nilai per Cluster</div></div>""", unsafe_allow_html=True)
        sil_rows = []
        for c in sorted(dp["cluster"].unique()):
            avg_s = silhouette_vals[dp["cluster"]==c].mean()
            sil_rows.append({"Cluster": c, "Kategori": kat_map[c],
                             "Avg Score": round(avg_s, 4),
                             "Jml Produk": int((dp["cluster"]==c).sum())})
        st.dataframe(pd.DataFrame(sil_rows), use_container_width=True, hide_index=True)
        interp_txt = "✅ Clustering <b>BAIK</b>" if sc>=.5 else "⚠️ Clustering <b>SEDANG</b>" if sc>=.25 else "❌ Clustering <b>KURANG BAIK</b>"
        info_box(f"Score: <b>{sc:.3f}</b> — {interp_txt}")
        st.markdown("""
        <div style="font-size:11px;color:#666;margin-top:.5rem;line-height:1.8;">
        <b>Panduan:</b><br>
        0.71–1.00 → Sangat kuat<br>
        0.51–0.70 → Kuat (Baik)<br>
        0.26–0.50 → Sedang<br>
        &lt; 0.25 → Lemah
        </div>
        """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: UPLOAD
# ══════════════════════════════════════════════════════════════════════════════
def page_upload():
    pg_header("📁 Upload Data", "Analisis K-Means 3 Cluster Produk Penjualan · Kisun Cell Cibubur")

    col_up, col_info = st.columns([1.6, 1])
    with col_up:
        st.markdown('<div class="kc-card" style="min-height:auto;">', unsafe_allow_html=True)
        st.markdown("""
        <div style="background:linear-gradient(90deg,#1D9E75,#0D7A5A);
             border-radius:8px;padding:.6rem 1rem;margin-bottom:.8rem;">
          <span style="color:#fff;font-size:14px;font-weight:700;">📁 Upload File Excel</span>
        </div>
        """, unsafe_allow_html=True)
        info_box("Format: <b>.xlsx / .xls</b> &nbsp;·&nbsp; Kolom wajib: <b>nama_item</b>, <b>harga_jual</b>")
        uploaded = st.file_uploader("Pilih file Excel", type=["xlsx","xls"])

        if uploaded:
            try:
                df = pd.read_excel(uploaded)
                st.session_state.df_raw   = df
                st.session_state.filename = uploaded.name
                for k in ["data_produk","X_scaled","scaler","inertia","K_range",
                          "kmeans","history","n_iter_conv","n_clusters","silhouette",
                          "final_dist","_saved_to_db"]:
                    st.session_state.pop(k, None)
                st.session_state.n_clusters = 3
                st.success(f"✅ **{uploaded.name}** berhasil diupload!")
                m1, m2, m3 = st.columns(3)
                with m1:
                    st.markdown('<div class="metric-green">', unsafe_allow_html=True)
                    st.metric("Total Baris",  f"{len(df):,}")
                    st.markdown('</div>', unsafe_allow_html=True)
                with m2:
                    st.markdown('<div class="metric-blue">', unsafe_allow_html=True)
                    st.metric("Total Kolom",  len(df.columns))
                    st.markdown('</div>', unsafe_allow_html=True)
                with m3:
                    st.markdown('<div class="metric-amber">', unsafe_allow_html=True)
                    st.metric("Ukuran", f"{uploaded.size/1024:.1f} KB")
                    st.markdown('</div>', unsafe_allow_html=True)
                st.markdown("**Preview 10 baris pertama:**")
                st.dataframe(df.head(10), use_container_width=True, hide_index=True)
            except Exception as e:
                st.error(f"❌ Gagal membaca file: {e}")
        elif data_ready():
            df = st.session_state.df_raw
            info_box(f"✅ Data sudah tersedia: <b>{st.session_state.filename}</b> ({len(df):,} baris)")
            st.dataframe(df.head(10), use_container_width=True, hide_index=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with col_info:
        st.markdown('<div class="kc-card">', unsafe_allow_html=True)
        st.markdown("""
        <div style="background:linear-gradient(90deg,#3B82F6,#1D4ED8);
             border-radius:8px;padding:.6rem 1rem;margin-bottom:.8rem;">
          <span style="color:#fff;font-size:14px;font-weight:700;">📋 Panduan Format File</span>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("""
        **Kolom yang diperlukan:**

        | Kolom | Keterangan |
        |-------|-----------|
        | `nama_item` | Nama produk |
        | `harga_jual` | Harga/nilai transaksi |

        Kolom lain tidak mempengaruhi proses.

        **Tips:** Pastikan tidak ada nilai kosong di kolom utama.
        """)
        st.markdown('</div>', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: DATA PENJUALAN
# ══════════════════════════════════════════════════════════════════════════════
def page_data_penjualan():
    pg_header("🛒 Data Penjualan", "Analisis K-Means 3 Cluster Produk Penjualan · Kisun Cell Cibubur")

    if not data_ready():
        info_box("⚠️ Upload data terlebih dahulu.", "yellow")
        return

    df = st.session_state.df_raw

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("Total Transaksi", f"{len(df):,}", "🧾", "#3B82F6", "#EFF6FF", "#1D4ED8")
    with c2:
        v = df["nama_item"].nunique() if "nama_item" in df.columns else "—"
        metric_card("Produk Unik", v, "📦", "#1D9E75", "#E1F5EE", "#0F6E56")
    with c3:
        v = f"Rp {df['harga_jual'].sum():,.0f}" if "harga_jual" in df.columns else "—"
        metric_card("Total Omzet", v, "💰", "#F59E0B", "#FFF8E1", "#92400E")
    with c4:
        v = f"Rp {df['harga_jual'].mean():,.0f}" if "harga_jual" in df.columns else "—"
        metric_card("Rata-rata Harga", v, "📈", "#EF4444", "#FEF2F2", "#991B1B")

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown('<div class="kc-card">', unsafe_allow_html=True)
    st.markdown("""
    <div style="background:linear-gradient(90deg,#1D9E75,#0D7A5A);
         border-radius:8px;padding:.6rem 1rem;margin-bottom:.8rem;">
      <span style="color:#fff;font-size:14px;font-weight:700;">🔍 Filter &amp; Tabel Data</span>
    </div>
    """, unsafe_allow_html=True)
    col_f, col_n = st.columns([2, 1])
    with col_f:
        search = st.text_input("Cari produk...", placeholder="Ketik nama produk", label_visibility="collapsed")
    with col_n:
        n_show = st.selectbox("Tampilkan", [50, 100, 200, "Semua"], label_visibility="collapsed")

    filtered = df.copy()
    if search and "nama_item" in df.columns:
        filtered = df[df["nama_item"].str.contains(search, case=False, na=False)]
    if n_show != "Semua":
        filtered = filtered.head(int(n_show))

    st.dataframe(filtered, use_container_width=True, height=360, hide_index=True)
    st.caption(f"Menampilkan {len(filtered):,} dari {len(df):,} baris")
    st.markdown('</div>', unsafe_allow_html=True)

    if "nama_item" in df.columns and "harga_jual" in df.columns:
        col_g1, col_g2 = st.columns(2)
        with col_g1:
            st.markdown('<div class="kc-card">', unsafe_allow_html=True)
            st.markdown("""<div style="background:linear-gradient(90deg,#1D9E75,#0D7A5A);border-radius:8px;padding:.5rem .9rem;margin-bottom:.6rem;"><span style="color:#fff;font-size:13px;font-weight:700;">📊 Top 10 Produk by Omzet</span></div>""", unsafe_allow_html=True)
            top10 = df.groupby("nama_item")["harga_jual"].sum().nlargest(10).reset_index()
            fig, ax = plt.subplots(figsize=(7, 4))
            colors_b = ["#1D9E75" if i==0 else "#A8D5C2" for i in range(len(top10))]
            ax.barh(top10["nama_item"][::-1], top10["harga_jual"][::-1],
                    color=colors_b[::-1], edgecolor="none", height=.55)
            ax.set_xlabel("Total Penjualan (Rp)", fontsize=9)
            ax.xaxis.set_major_formatter(plt.FuncFormatter(
                lambda x,_: f"Rp {x/1e6:.1f}Jt" if x>=1e6 else f"Rp {x:,.0f}"))
            ax.tick_params(labelsize=8)
            fig_style(fig, ax); st.pyplot(fig, use_container_width=True); plt.close()
            st.markdown('</div>', unsafe_allow_html=True)

        with col_g2:
            st.markdown('<div class="kc-card">', unsafe_allow_html=True)
            st.markdown("""<div style="background:linear-gradient(90deg,#3B82F6,#1D4ED8);border-radius:8px;padding:.5rem .9rem;margin-bottom:.6rem;"><span style="color:#fff;font-size:13px;font-weight:700;">📊 Top 10 Produk by Transaksi</span></div>""", unsafe_allow_html=True)
            top10t = df.groupby("nama_item")["harga_jual"].count().nlargest(10).reset_index()
            top10t.columns = ["nama_item","jumlah"]
            fig2, ax2 = plt.subplots(figsize=(7, 4))
            ax2.barh(top10t["nama_item"][::-1], top10t["jumlah"][::-1],
                     color="#2196F3", alpha=.75, edgecolor="none", height=.55)
            ax2.set_xlabel("Jumlah Transaksi", fontsize=9)
            ax2.tick_params(labelsize=8)
            fig_style(fig2, ax2); st.pyplot(fig2, use_container_width=True); plt.close()
            st.markdown('</div>', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: ANALISIS
# ══════════════════════════════════════════════════════════════════════════════
def page_analisis():
    pg_header("⚙️ Preprocessing & Analisis", "Analisis K-Means 3 Cluster Produk Penjualan · Kisun Cell Cibubur")

    if not data_ready():
        info_box("⚠️ Upload data terlebih dahulu.", "yellow")
        return

    df = st.session_state.df_raw

    with st.expander("🔧 STEP 1 — Preprocessing & Normalisasi", expanded=True):
        st.markdown("**Agregasi** per produk + **normalisasi** StandardScaler (mean=0, std=1).")
        if st.button("▶ Jalankan Preprocessing", key="btn_pre"):
            if "nama_item" not in df.columns or "harga_jual" not in df.columns:
                st.error("❌ Kolom `nama_item` dan `harga_jual` wajib ada.")
            else:
                with st.spinner("Memproses..."):
                    dp = df.groupby("nama_item").agg(
                        jumlah_transaksi=("nama_item","count"),
                        total_penjualan =("harga_jual","sum"),
                    ).reset_index()
                    X = dp[["jumlah_transaksi","total_penjualan"]].values
                    scaler   = StandardScaler()
                    X_scaled = scaler.fit_transform(X)
                    st.session_state.data_produk = dp
                    st.session_state.X_scaled    = X_scaled
                    st.session_state.scaler      = scaler
                    time.sleep(.2)
                st.success(f"✅ Preprocessing selesai! {len(dp)} produk unik.")

        if st.session_state.get("data_produk") is not None:
            dp = st.session_state.data_produk
            X_scaled = st.session_state.X_scaled
            m1, m2 = st.columns(2)
            with m1:
                st.markdown('<div class="metric-green">', unsafe_allow_html=True)
                st.metric("Produk Unik", len(dp))
                st.markdown('</div>', unsafe_allow_html=True)
            with m2:
                st.markdown('<div class="metric-blue">', unsafe_allow_html=True)
                st.metric("Fitur Digunakan", 2)
                st.markdown('</div>', unsafe_allow_html=True)

            # Gabung tabel agregasi + kolom normalized sekaligus
            sec("Hasil Agregasi & Normalisasi per Produk")
            disp = dp.copy()
            disp.insert(2, "trx_scaled",      X_scaled[:, 0].round(4))
            disp.insert(3, "penjualan_scaled", X_scaled[:, 1].round(4))
            disp["total_penjualan"] = disp["total_penjualan"].apply(lambda x: f"Rp {x:,.0f}")
            disp = disp.rename(columns={
                "nama_item":          "Nama Produk",
                "jumlah_transaksi":   "Jml Transaksi",
                "trx_scaled":         "trx_scaled (Z)",
                "penjualan_scaled":   "penjualan_scaled (Z)",
                "total_penjualan":    "Total Penjualan",
            })
            st.dataframe(disp, use_container_width=True, height=300, hide_index=True)

            st.markdown('<div style="font-size:11px;color:#888;margin-top:4px;">* Kolom <b>trx_scaled</b> dan <b>penjualan_scaled</b> adalah hasil normalisasi StandardScaler (mean=0, std=1)</div>', unsafe_allow_html=True)

            col_t, col_b = st.columns(2)
            with col_t:
                sec("Distribusi Jumlah Transaksi (Boxplot)")
                fig_bx1, ax_bx1 = plt.subplots(figsize=(4.5, 2.8))
                ax_bx1.boxplot(dp["jumlah_transaksi"], patch_artist=True,
                               boxprops=dict(facecolor="#1D9E75", alpha=.7),
                               medianprops=dict(color="#fff", linewidth=2))
                ax_bx1.set_title("Jumlah Transaksi", fontsize=9, fontweight="bold")
                ax_bx1.set_facecolor("#FAFAF8"); ax_bx1.spines[["top","right"]].set_visible(False)
                ax_bx1.tick_params(labelsize=7)
                fig_bx1.patch.set_facecolor("#fff"); plt.tight_layout(pad=1)
                st.pyplot(fig_bx1, use_container_width=True); plt.close()
            with col_b:
                sec("Distribusi Total Penjualan (Boxplot)")
                fig_bx2, ax_bx2 = plt.subplots(figsize=(4.5, 2.8))
                ax_bx2.boxplot(dp["total_penjualan"], patch_artist=True,
                               boxprops=dict(facecolor="#0D5C45", alpha=.7),
                               medianprops=dict(color="#fff", linewidth=2))
                ax_bx2.set_title("Total Penjualan (Rp)", fontsize=9, fontweight="bold")
                ax_bx2.yaxis.set_major_formatter(plt.FuncFormatter(
                    lambda x,_: f"{x/1e6:.1f}jt" if x>=1e6 else f"{x/1e3:.0f}k"))
                ax_bx2.set_facecolor("#FAFAF8"); ax_bx2.spines[["top","right"]].set_visible(False)
                ax_bx2.tick_params(labelsize=7)
                fig_bx2.patch.set_facecolor("#fff"); plt.tight_layout(pad=1)
                st.pyplot(fig_bx2, use_container_width=True); plt.close()

    with st.expander("📐 STEP 2 — Elbow Method (K Optimal)",
                     expanded=st.session_state.get("X_scaled") is not None):
        st.markdown("Hitung **Inertia** untuk K=1…K-max. Titik *siku* = K optimal.")
        if st.session_state.get("X_scaled") is None:
            st.info("⏳ Selesaikan Step 1 terlebih dahulu.")
        else:
            k_max = st.slider("K maksimum:", 5, 15, 10, key="sl_kmax")
            if st.button("▶ Hitung Elbow Method", key="btn_elbow"):
                with st.spinner("Menghitung inertia..."):
                    inertia = []; K_range = list(range(1, k_max+1))
                    prog = st.progress(0)
                    for i, k in enumerate(K_range):
                        km = KMeans(n_clusters=k, random_state=42, n_init=10)
                        km.fit(st.session_state.X_scaled)
                        inertia.append(km.inertia_)
                        prog.progress((i+1)/len(K_range))
                    st.session_state.inertia = inertia
                    st.session_state.K_range = K_range
                st.success("✅ Elbow Method selesai!")

            if st.session_state.get("inertia"):
                inertia = st.session_state.inertia
                K_range = st.session_state.K_range
                col_el1, col_el2 = st.columns([1.8, 1])
                with col_el1:
                    st.markdown('<div class="kc-card" style="padding:.7rem;">', unsafe_allow_html=True)
                    fig, ax = plt.subplots(figsize=(7, 3.8))
                    ax.plot(K_range, inertia, marker="o", color="#1D9E75", linewidth=2.5,
                            markersize=8, markerfacecolor="#fff", markeredgewidth=2.5, markeredgecolor="#1D9E75")
                    ax.fill_between(K_range, inertia, alpha=.08, color="#1D9E75")
                    ax.axvline(x=3, color="red", linestyle="--", linewidth=1.5, label="K=3 (Optimal)")
                    ax.set_xlabel("Jumlah Cluster (K)", fontsize=10); ax.set_ylabel("Inertia (WCSS)", fontsize=10)
                    ax.set_title("Elbow Method", fontsize=11, fontweight="bold")
                    ax.set_xticks(K_range); ax.legend(fontsize=9); ax.grid(True, alpha=.3)
                    fig_style(fig, ax); st.pyplot(fig, use_container_width=True); plt.close()
                    st.markdown('</div>', unsafe_allow_html=True)
                with col_el2:
                    st.markdown('<div class="kc-card">', unsafe_allow_html=True)
                    tbl = pd.DataFrame({
                        "K": K_range, "Inertia": [f"{v:.4f}" for v in inertia],
                        "Penurunan": ["—"]+[f"{inertia[i-1]-inertia[i]:.4f}" for i in range(1,len(inertia))]
                    })
                    st.dataframe(tbl, use_container_width=True, height=260, hide_index=True)
                    info_box("💡 <b>K=3</b> umumnya optimal. Lihat titik siku pada grafik.")
                    st.markdown('</div>', unsafe_allow_html=True)

    with st.expander("🔵 STEP 3 — K-Means Clustering & Iterasi",
                     expanded=(st.session_state.get("inertia") is not None)):
        st.markdown("Jalankan **K-Means** dan proses iterasi hingga konvergensi.")
        if st.session_state.get("X_scaled") is None:
            st.info("⏳ Selesaikan Step 1 terlebih dahulu.")
        else:
            col_p1, col_p2 = st.columns(2)
            with col_p1:
                n_clusters = st.number_input("Jumlah Cluster (K):", 2, 10, 3, key="ni_k")
            with col_p2:
                rand_seed = st.number_input("Random State:", 0, 999, 42, key="ni_rs")

            if st.button("▶ Jalankan K-Means", key="btn_km"):
                with st.spinner("Menjalankan K-Means dan iterasi manual..."):
                    X_scaled = st.session_state.X_scaled
                    dp = st.session_state.data_produk.copy()
                    kmeans = KMeans(n_clusters=int(n_clusters), random_state=int(rand_seed), n_init=10)
                    dp["cluster"] = kmeans.fit_predict(X_scaled)
                    np.random.seed(int(rand_seed))
                    idx = np.random.choice(len(X_scaled), int(n_clusters), replace=False)
                    centroids = X_scaled[idx].copy()
                    history = []; max_iter = 300; tol = 1e-4
                    for it in range(1, max_iter+1):
                        dists  = np.sqrt(((X_scaled[:,np.newaxis]-centroids)**2).sum(axis=2))
                        labels = np.argmin(dists, axis=1)
                        dist_c = np.bincount(labels, minlength=int(n_clusters))
                        new_c  = np.array([X_scaled[labels==k].mean(axis=0) if dist_c[k]>0 else centroids[k]
                                           for k in range(int(n_clusters))])
                        delta  = np.sqrt(((new_c - centroids)**2).sum())
                        history.append({"iterasi": it, "distribusi": dist_c.copy(),
                                        "perubahan": delta, "centroids": new_c.copy()})
                        centroids = new_c
                        if delta < tol: break
                    st.session_state.data_produk = dp
                    st.session_state.kmeans      = kmeans
                    st.session_state.history     = history
                    st.session_state.n_iter_conv = it
                    st.session_state.n_clusters  = int(n_clusters)
                    st.session_state.final_dist  = history[-1]["distribusi"].tolist()
                    st.session_state.pop("silhouette", None)
                    st.session_state.pop("_saved_to_db", None)
                    if "kategori" in dp.columns:
                        st.session_state.data_produk.drop(columns=["kategori"], inplace=True, errors="ignore")
                st.success(f"✅ K-Means konvergen dalam **{it} iterasi**!")

            if st.session_state.get("history"):
                history = st.session_state.history
                nc = st.session_state.n_clusters
                m1, m2, m3 = st.columns(3)
                with m1:
                    st.markdown('<div class="metric-green">', unsafe_allow_html=True)
                    st.metric("Total Iterasi", st.session_state.n_iter_conv)
                    st.markdown('</div>', unsafe_allow_html=True)
                with m2:
                    st.markdown('<div class="metric-blue">', unsafe_allow_html=True)
                    st.metric("Jumlah Cluster", nc)
                    st.markdown('</div>', unsafe_allow_html=True)
                with m3:
                    st.markdown('<div class="metric-amber">', unsafe_allow_html=True)
                    st.metric("Toleransi", "1e-4")
                    st.markdown('</div>', unsafe_allow_html=True)

                col_t, col_g = st.columns([1, 1.3])
                with col_t:
                    st.markdown('<div class="kc-card">', unsafe_allow_html=True)
                    sec("Tabel Detail Iterasi")
                    rows = []
                    for h in history:
                        d = h["distribusi"]
                        row = {"Iterasi": h["iterasi"], "Perubahan": f"{h['perubahan']:.6f}",
                               "Status": "✓ Konvergen" if h["perubahan"] < 1e-4 else ""}
                        for ci in range(nc):
                            row[f"C{ci}"] = int(d[ci]) if ci < len(d) else 0
                        rows.append(row)
                    st.dataframe(pd.DataFrame(rows), use_container_width=True, height=280, hide_index=True)
                    st.markdown('</div>', unsafe_allow_html=True)

                with col_g:
                    st.markdown('<div class="kc-card">', unsafe_allow_html=True)
                    sec("Grafik Konvergensi Centroid")
                    pvals = [h["perubahan"] for h in history]
                    fig, ax = plt.subplots(figsize=(6, 3.5))
                    ax.plot(range(1, len(pvals)+1), pvals, color="#1D9E75",
                            linewidth=2, marker="o", markersize=4, markerfacecolor="#fff")
                    ax.axhline(y=1e-4, color="red", linestyle="--", linewidth=1, label="Toleransi (1e-4)")
                    ax.set_xlabel("Iterasi", fontsize=10); ax.set_ylabel("Perubahan", fontsize=10)
                    ax.set_title("Konvergensi Centroid", fontsize=11, fontweight="bold")
                    ax.legend(fontsize=8); ax.grid(True, alpha=.3)
                    fig_style(fig, ax); st.pyplot(fig, use_container_width=True); plt.close()
                    sec("Posisi Centroid Akhir")
                    last = history[-1]["centroids"]
                    cent_df = pd.DataFrame(last, columns=["trx_scaled","penjualan_scaled"])
                    cent_df.index = [f"Cluster {i}" for i in range(nc)]
                    st.dataframe(cent_df.round(4), use_container_width=True)
                    st.markdown('</div>', unsafe_allow_html=True)

    # ── STEP 4: EVALUASI SILHOUETTE ───────────────────────────────────────────
    _km_done = st.session_state.get("history") is not None
    with st.expander("📉 STEP 4 — Evaluasi Silhouette Score",
                     expanded=_km_done):
        st.markdown("Hitung **Silhouette Score** untuk mengevaluasi kualitas pemisahan cluster.")
        if not _km_done:
            st.info("⏳ Selesaikan Step 3 terlebih dahulu.")
        else:
            dp_eval = st.session_state.get("data_produk")
            X_eval  = st.session_state.get("X_scaled")
            if dp_eval is None or "cluster" not in dp_eval.columns:
                st.warning("⚠️ Jalankan K-Means di Step 3 terlebih dahulu.")
            else:
                if st.button("▶ Hitung Silhouette Score", key="btn_sil_eval"):
                    with st.spinner("Menghitung Silhouette Score..."):
                        sc_eval = silhouette_score(X_eval, dp_eval["cluster"])
                        st.session_state.silhouette = sc_eval
                    st.success(f"✅ Silhouette Score: **{sc_eval:.4f}**")

                sc_eval = st.session_state.get("silhouette")
                if sc_eval:
                    # Interpretasi
                    if sc_eval >= 0.71:
                        interp = "Sangat Kuat"; color_i = "#0F6E56"; bg_i = "#E1F5EE"
                    elif sc_eval >= 0.51:
                        interp = "Kuat (Baik)"; color_i = "#1D4ED8"; bg_i = "#EFF6FF"
                    elif sc_eval >= 0.26:
                        interp = "Sedang"; color_i = "#92400E"; bg_i = "#FFF8E1"
                    else:
                        interp = "Lemah"; color_i = "#991B1B"; bg_i = "#FEF2F2"

                    c1, c2, c3 = st.columns(3)
                    with c1:
                        metric_card("Silhouette Score", f"{sc_eval:.4f}", "📊",
                                    "#8B5CF6","#F5F3FF","#6D28D9")
                    with c2:
                        metric_card("Interpretasi", interp, "🏷️",
                                    color_i, bg_i, color_i)
                    with c3:
                        metric_card("Jumlah Cluster", str(st.session_state.get("n_clusters",3)),
                                    "🔢","#1D9E75","#E1F5EE","#0F6E56")

                    # Silhouette plot
                    st.markdown('<div class="kc-card" style="margin-top:.6rem;">', unsafe_allow_html=True)
                    st.markdown("""<div style='background:#F5F3FF;border-radius:7px;padding:.35rem .8rem;margin-bottom:.5rem;'>
                        <div style='font-size:12px;font-weight:700;color:#6D28D9;'>Silhouette Plot per Cluster</div>
                        <div style='font-size:10px;color:#6D28D9;opacity:.75;'>Nilai silhouette setiap produk — semakin ke kanan semakin baik</div>
                    </div>""", unsafe_allow_html=True)

                    nc_ev = st.session_state.get("n_clusters", 3)
                    sil_vals = silhouette_samples(X_eval, dp_eval["cluster"])

                    # Labeling
                    rata_ev = dp_eval.groupby("cluster")["jumlah_transaksi"].mean()
                    urutan_ev = rata_ev.sort_values().index.tolist()
                    n_ev = len(urutan_ev)
                    if n_ev >= 3:
                        lmap_ev = {urutan_ev[0]:"Tidak Laku", urutan_ev[1]:"Sedang", urutan_ev[2]:"Sangat Laku"}
                    elif n_ev == 2:
                        lmap_ev = {urutan_ev[0]:"Tidak Laku", urutan_ev[1]:"Sangat Laku"}
                    else:
                        lmap_ev = {urutan_ev[0]:"Sangat Laku"}

                    KAT_SIL_C = {"Sangat Laku":"#1D9E75","Sedang":"#F59E0B","Tidak Laku":"#EF4444"}
                    col_sil1, col_sil2 = st.columns([1.8, 1])
                    with col_sil1:
                        fig_sil, ax_sil = plt.subplots(figsize=(6, 3.8))
                        y_lower = 10
                        for i, c in enumerate(sorted(dp_eval["cluster"].unique())):
                            vals = np.sort(sil_vals[dp_eval["cluster"]==c])
                            y_upper = y_lower + vals.shape[0]
                            kat_label = lmap_ev.get(c, f"Cluster {c}")
                            ax_sil.fill_betweenx(np.arange(y_lower, y_upper), 0, vals,
                                                 alpha=.85, color=KAT_SIL_C.get(kat_label,"#888"),
                                                 label=f"Cluster {c} ({kat_label})")
                            ax_sil.text(-0.06, y_lower+vals.shape[0]/2, kat_label,
                                        fontsize=8, va="center")
                            y_lower = y_upper + 5
                        ax_sil.axvline(x=sc_eval, color="red", linestyle="--",
                                       linewidth=1.5, label=f"Avg: {sc_eval:.3f}")
                        ax_sil.set_xlabel("Nilai Silhouette", fontsize=9)
                        ax_sil.set_ylabel("Produk", fontsize=9)
                        ax_sil.set_title(f"Silhouette Plot — K={nc_ev}", fontsize=11, fontweight="bold")
                        ax_sil.set_xlim(-.2, 1.0)
                        ax_sil.legend(loc="lower right", fontsize=8)
                        fig_style(fig_sil, ax_sil)
                        st.pyplot(fig_sil, use_container_width=True)
                        plt.close()

                    with col_sil2:
                        # Tabel nilai per cluster
                        sil_rows = []
                        for c in sorted(dp_eval["cluster"].unique()):
                            avg_s = sil_vals[dp_eval["cluster"]==c].mean()
                            sil_rows.append({
                                "Cluster": c,
                                "Kategori": lmap_ev.get(c, f"Cluster {c}"),
                                "Avg Score": round(avg_s, 4),
                                "Jml Produk": int((dp_eval["cluster"]==c).sum())
                            })
                        st.dataframe(pd.DataFrame(sil_rows), use_container_width=True, hide_index=True)
                        st.markdown("""
                        <div style="font-size:11px;color:#666;margin-top:.5rem;line-height:1.9;">
                        <b>Panduan nilai:</b><br>
                        0.71–1.00 → Sangat kuat<br>
                        0.51–0.70 → Kuat (Baik)<br>
                        0.26–0.50 → Sedang<br>
                        &lt; 0.25 → Lemah
                        </div>
                        """, unsafe_allow_html=True)
                    st.markdown('</div>', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: HASIL CLUSTERING
# ══════════════════════════════════════════════════════════════════════════════
def page_hasil():
    pg_header("📊 Hasil Clustering", "Analisis K-Means 3 Cluster Produk Penjualan · Kisun Cell Cibubur")

    dp = st.session_state.get("data_produk")
    if dp is None or "cluster" not in dp.columns:
        info_box("⚠️ Jalankan K-Means di menu Preprocessing & Analisis terlebih dahulu.", "yellow")
        return

    X_scaled = st.session_state.X_scaled

    if "kategori" not in dp.columns:
        rata   = dp.groupby("cluster")["jumlah_transaksi"].mean()
        urutan = rata.sort_values().index.tolist()
        n = len(urutan)
        if n >= 3:   lmap = {urutan[0]:"Tidak Laku", urutan[1]:"Sedang", urutan[2]:"Sangat Laku"}
        elif n == 2: lmap = {urutan[0]:"Tidak Laku", urutan[1]:"Sangat Laku"}
        else:        lmap = {urutan[0]:"Sangat Laku"}
        dp["kategori"] = dp["cluster"].map(lmap)
        st.session_state.data_produk = dp

    if not st.session_state.get("silhouette"):
        st.session_state.silhouette = silhouette_score(X_scaled, dp["cluster"])
    sc = st.session_state.silhouette

    if not st.session_state.get("_saved_to_db"):
        aid = save_analysis_log(
            st.session_state.get("username",""),
            st.session_state.get("filename",""),
            len(st.session_state.get("df_raw", pd.DataFrame())),
            len(dp), st.session_state.n_clusters,
            st.session_state.n_iter_conv, sc
        )
        save_clustering_results(aid, dp)
        st.session_state._saved_to_db = True

    cats = [k for k in ["Sangat Laku","Sedang","Tidak Laku"] if k in dp["kategori"].values]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("Silhouette Score", f"{sc:.3f}", "📊", "#3B82F6", "#EFF6FF", "#1D4ED8")
    _cat_styles = [
        ("#1D9E75","#E1F5EE","#0F6E56","🟢"),
        ("#F59E0B","#FFF8E1","#92400E","🟡"),
        ("#EF4444","#FEF2F2","#991B1B","🔴"),
    ]
    for i, kat in enumerate(cats[:3]):
        c, bg, tc, ico = _cat_styles[i]
        with [c2, c3, c4][i]:
            metric_card(kat, len(dp[dp["kategori"]==kat]), ico, c, bg, tc)

    interp_sc = "✅ BAIK" if sc>=.5 else "⚠️ SEDANG" if sc>=.25 else "❌ KURANG BAIK"
    info_box(f"Interpretasi Silhouette: <b>{interp_sc}</b> (Score: {sc:.3f})")

    st.markdown('<div class="kc-card">', unsafe_allow_html=True)
    st.markdown("""<div style="background:linear-gradient(90deg,#1D9E75,#0D7A5A);border-radius:8px;padding:.6rem 1rem;margin-bottom:.8rem;"><span style="color:#fff;font-size:14px;font-weight:700;">🏷️ Mapping Cluster ke Kategori</span></div>""", unsafe_allow_html=True)
    rata = dp.groupby("cluster")["jumlah_transaksi"].mean()
    mrows = []
    for c in sorted(dp["cluster"].unique()):
        mrows.append({"Cluster": c, "Kategori": dp[dp["cluster"]==c]["kategori"].iloc[0],
                      "Jml Produk": len(dp[dp["cluster"]==c]),
                      "Rata Transaksi": f"{rata[c]:.1f}x",
                      "Rata Penjualan": f"Rp {dp[dp['cluster']==c]['total_penjualan'].mean():,.0f}",
                      "Total Omzet": f"Rp {dp[dp['cluster']==c]['total_penjualan'].sum():,.0f}"})
    st.dataframe(pd.DataFrame(mrows), use_container_width=True, hide_index=True)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="kc-card">', unsafe_allow_html=True)
    st.markdown("""<div style="background:linear-gradient(90deg,#0891B2,#0E7490);border-radius:8px;padding:.6rem 1rem;margin-bottom:.8rem;"><span style="color:#fff;font-size:14px;font-weight:700;">📋 Daftar Produk per Kategori</span></div>""", unsafe_allow_html=True)
    HDR = {"Sangat Laku":"#1D9E75", "Sedang":"#F59E0B", "Tidak Laku":"#EF4444"}
    ICO = {"Sangat Laku":"🟢", "Sedang":"🟡", "Tidak Laku":"🔴"}
    for kat in cats:
        subset = dp[dp["kategori"]==kat].sort_values("jumlah_transaksi", ascending=False)
        st.markdown(f"""
        <div style="background:{HDR[kat]};color:#fff;border-radius:8px 8px 0 0;
             padding:.5rem 1rem;font-size:13px;font-weight:700;margin-top:.6rem;">
          {ICO[kat]} {kat.upper()} — {len(subset)} produk
        </div>""", unsafe_allow_html=True)
        disp = subset[["nama_item","jumlah_transaksi","total_penjualan"]].copy()
        disp["total_penjualan"] = disp["total_penjualan"].apply(lambda x: f"Rp {x:,.0f}")
        st.dataframe(disp.rename(columns={"nama_item":"Nama Produk",
                                          "jumlah_transaksi":"Jml Transaksi",
                                          "total_penjualan":"Total Penjualan"}).reset_index(drop=True),
                     use_container_width=True, height=min(200, 40+len(subset)*35), hide_index=True)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="kc-card">', unsafe_allow_html=True)
    st.markdown("""<div style="background:linear-gradient(90deg,#0891B2,#0E7490);border-radius:8px;padding:.6rem 1rem;margin-bottom:.8rem;"><span style="color:#fff;font-size:14px;font-weight:700;">📈 Ringkasan Statistik per Kategori</span></div>""", unsafe_allow_html=True)
    summary = dp.groupby("kategori").agg(
        Jml_Produk    =("nama_item","count"),
        Min_Transaksi =("jumlah_transaksi","min"),
        Max_Transaksi =("jumlah_transaksi","max"),
        Rata_Transaksi=("jumlah_transaksi","mean"),
        Total_Omzet   =("total_penjualan","sum"),
    ).reindex([c for c in ["Sangat Laku","Sedang","Tidak Laku"] if c in dp["kategori"].values])
    disp_sum = summary.copy()
    disp_sum["Rata_Transaksi"] = disp_sum["Rata_Transaksi"].apply(lambda x: f"{x:.1f}x")
    disp_sum["Total_Omzet"]    = disp_sum["Total_Omzet"].apply(lambda x: f"Rp {x:,.0f}")
    st.dataframe(disp_sum, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="kc-card">', unsafe_allow_html=True)
    st.markdown("""<div style="background:linear-gradient(90deg,#F59E0B,#D97706);border-radius:8px;padding:.6rem 1rem;margin-bottom:.8rem;"><span style="color:#fff;font-size:14px;font-weight:700;">🔍 Insight Pola Penjualan</span></div>""", unsafe_allow_html=True)

    # Hitung statistik tiap cluster untuk insight
    sangat_df = dp[dp["kategori"]=="Sangat Laku"] if "Sangat Laku" in dp["kategori"].values else pd.DataFrame()
    sedang_df = dp[dp["kategori"]=="Sedang"]      if "Sedang"      in dp["kategori"].values else pd.DataFrame()
    tidak_df  = dp[dp["kategori"]=="Tidak Laku"]  if "Tidak Laku"  in dp["kategori"].values else pd.DataFrame()

    insights = []

    if not sangat_df.empty:
        top_items = ", ".join(sangat_df.sort_values("jumlah_transaksi",ascending=False)["nama_item"].head(3).tolist())
        avg_trx   = sangat_df["jumlah_transaksi"].mean()
        avg_omz   = sangat_df["total_penjualan"].mean()
        insights.append((
            "🟢","#1D9E75","#E1F5EE",
            f"Cluster Sangat Laku — {len(sangat_df)} produk",
            f"Produk pada cluster ini memiliki rata-rata <b>{avg_trx:.1f} transaksi</b> dengan rata-rata omzet "
            f"<b>Rp {avg_omz:,.0f}</b> per produk. Contoh: {top_items}. "
            f"Pola menunjukkan permintaan yang konsisten dan tinggi selama periode analisis."
        ))

    if not sedang_df.empty:
        top_items = ", ".join(sedang_df.sort_values("jumlah_transaksi",ascending=False)["nama_item"].head(3).tolist())
        avg_trx   = sedang_df["jumlah_transaksi"].mean()
        avg_omz   = sedang_df["total_penjualan"].mean()
        insights.append((
            "🟡","#F59E0B","#FFF8E1",
            f"Cluster Sedang — {len(sedang_df)} produk",
            f"Produk pada cluster ini menunjukkan rata-rata <b>{avg_trx:.1f} transaksi</b> dengan rata-rata omzet "
            f"<b>Rp {avg_omz:,.0f}</b> per produk. Contoh: {top_items}. "
            f"Pola frekuensi penjualan berada di rentang menengah — tidak setinggi cluster Sangat Laku namun masih aktif."
        ))

    if not tidak_df.empty:
        top_items = ", ".join(tidak_df.sort_values("jumlah_transaksi",ascending=False)["nama_item"].head(3).tolist())
        avg_trx   = tidak_df["jumlah_transaksi"].mean()
        avg_omz   = tidak_df["total_penjualan"].mean()
        insights.append((
            "🔴","#EF4444","#FCEBEB",
            f"Cluster Tidak Laku — {len(tidak_df)} produk",
            f"Produk pada cluster ini hanya memiliki rata-rata <b>{avg_trx:.1f} transaksi</b> dengan rata-rata omzet "
            f"<b>Rp {avg_omz:,.0f}</b> per produk. Contoh: {top_items}. "
            f"Pola menunjukkan frekuensi penjualan yang sangat rendah dalam periode yang dianalisis."
        ))

    # Insight umum dari silhouette
    sc_val = st.session_state.get("silhouette", 0)
    kualitas = "kuat dan terpisah dengan baik" if sc_val >= 0.5 else "cukup terpisah" if sc_val >= 0.25 else "lemah dan saling tumpang tindih"
    insights.append((
        "📊","#3B82F6","#EFF6FF",
        "Kualitas Pemisahan Cluster (Silhouette)",
        f"Nilai Silhouette Score sebesar <b>{sc_val:.3f}</b> menunjukkan bahwa pemisahan antar cluster bersifat "
        f"<b>{kualitas}</b>. Hal ini mengindikasikan bahwa algoritma K-Means berhasil mengidentifikasi "
        f"pola pengelompokan yang {'jelas' if sc_val >= 0.5 else 'cukup jelas' if sc_val >= 0.25 else 'kurang jelas'} "
        f"dari data penjualan."
    ))

    col_r1, col_r2 = st.columns(2)
    for i, (ico, color, bg, title, desc) in enumerate(insights):
        col = col_r1 if i%2==0 else col_r2
        with col:
            st.markdown(f"""
            <div style="background:{bg};border-radius:10px;
                 border:0.5px solid rgba(0,0,0,.07);border-left:4px solid {color};
                 padding:.9rem 1.1rem;margin-bottom:.6rem;">
              <div style="font-size:13px;font-weight:700;margin-bottom:5px;color:#1a1a1a;">{ico} {title}</div>
              <div style="font-size:12px;color:#444;line-height:1.7;">{desc}</div>
            </div>""", unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: EXPORT PDF
# ══════════════════════════════════════════════════════════════════════════════
def page_export():
    pg_header("📥 Export PDF", "Analisis K-Means 3 Cluster Produk Penjualan · Kisun Cell Cibubur")

    if not clustering_done():
        info_box("⚠️ Selesaikan seluruh proses analisis sebelum export.", "yellow")
        return

    try:
        from utils.pdf_export import (pdf_data_awal, pdf_preprocessing, pdf_iterasi,
                                       pdf_hasil_clustering, pdf_ringkasan)
    except ImportError as e:
        st.error(f"❌ Modul PDF tidak ditemukan: {e}"); return

    dp         = st.session_state.data_produk
    df_raw     = st.session_state.get("df_raw", pd.DataFrame())
    X_scaled   = st.session_state.get("X_scaled", np.array([]))
    history    = st.session_state.get("history", [])
    sc         = st.session_state.get("silhouette", 0)
    n_iter     = st.session_state.get("n_iter_conv", 0)
    final_dist = st.session_state.get("final_dist", [0,0,0])
    uname      = st.session_state.get("username", "")
    fname_user = st.session_state.get("full_name", uname)

    info_box("Tersedia <b>5 laporan PDF</b> — header: <b>Kisun Cell Cibubur</b>, alamat, kontak. "
             "Setiap laporan dilengkapi <b>kolom tanda tangan</b> atas nama akun login.")

    PDFS = [
        (1, "Data Penjualan Awal",           "Seluruh data transaksi yang diupload (60 baris pertama).",
         lambda: pdf_data_awal(df_raw, uname, fname_user)),
        (2, "Preprocessing & Normalisasi",   "Hasil agregasi per produk dan data setelah StandardScaler.",
         lambda: pdf_preprocessing(dp, X_scaled, uname, fname_user)),
        (3, "Proses Iterasi K-Means",        "Tabel detail setiap iterasi hingga konvergensi.",
         lambda: pdf_iterasi(history, n_iter, sc, final_dist, uname, fname_user)),
        (4, "Hasil Clustering per Produk",   "Daftar produk per kategori (Sangat Laku / Sedang / Tidak Laku).",
         lambda: pdf_hasil_clustering(dp, sc, uname, fname_user)),
        (5, "Ringkasan & Rekomendasi Bisnis","Statistik ringkasan, parameter, dan rekomendasi bisnis.",
         lambda: pdf_ringkasan(dp, sc, n_iter, uname, fname_user)),
    ]

    for num, title, desc, fn in PDFS:
        with st.expander(f"📄 Output {num} — {title}", expanded=True):
            st.markdown(f'<div style="font-size:12px;color:#666;margin-bottom:.6rem;">{desc}</div>',
                        unsafe_allow_html=True)
            if st.button(f"⬇️  Buat & Download PDF: Output {num}", key=f"pdf_{num}"):
                with st.spinner(f"Membuat PDF Output {num}..."):
                    try:
                        data  = fn()
                        safe  = title.replace(" ","_").replace("&","dan").replace("/","_")
                        fname = f"KisunCell_Output{num}_{safe}.pdf"
                        st.download_button(label=f"📥  Download: {fname}",
                                           data=data, file_name=fname,
                                           mime="application/pdf", key=f"dl_{num}")
                        st.success(f"✅ PDF Output {num} berhasil dibuat!")
                    except Exception as e:
                        st.error(f"❌ Gagal membuat PDF: {e}")
                        import traceback; st.code(traceback.format_exc())


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    if not st.session_state.get("logged_in"):
        login_page(); return

    # ── Tombol hamburger native Streamlit di pojok kiri ─────────────────────
    # Streamlit punya built-in toggle, kita pastikan sidebar tidak ter-hide
    # dengan menambah tombol expand di luar sidebar jika sidebar tertutup
    sidebar()
    pages = {
        "overview":       page_overview,
        "upload":         page_upload,
        "data_penjualan": page_data_penjualan,
        "analisis":       page_analisis,
        "hasil":          page_hasil,
        "export":         page_export,
    }
    pages.get(st.session_state.get("active_menu","overview"), page_overview)()

if __name__ == "__main__":
    main()
