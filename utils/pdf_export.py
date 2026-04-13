"""PDF export — Kisun Cell Cibubur | ReportLab"""

from io import BytesIO
import datetime
import pandas as pd
import numpy as np
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    HRFlowable, Image as RLImage, PageBreak, KeepTogether,
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT

# ─── Palette ──────────────────────────────────────────────────────────────────
GREEN  = colors.HexColor("#1D9E75")
DGREEN = colors.HexColor("#0F6E56")
AMBER  = colors.HexColor("#F59E0B")
RED_C  = colors.HexColor("#EF4444")
LGREEN = colors.HexColor("#E1F5EE")
LBG    = colors.HexColor("#F5F4F0")
DARK   = colors.HexColor("#1A1A1A")
GREY   = colors.HexColor("#888888")
LGREY  = colors.HexColor("#F0EFE9")
WHITE  = colors.white

W, H = A4
PW   = W - 40*mm


# ─── Styles ───────────────────────────────────────────────────────────────────
def _S():
    base = dict(fontName="Helvetica", fontSize=9, leading=13, textColor=DARK)
    return {
        "title":     ParagraphStyle("T1", fontName="Helvetica-Bold", fontSize=16, textColor=DARK, spaceAfter=2),
        "sub":       ParagraphStyle("T2", fontName="Helvetica", fontSize=10, textColor=GREY, spaceAfter=2),
        "section":   ParagraphStyle("SEC", fontName="Helvetica-Bold", fontSize=11, textColor=GREEN, spaceBefore=10, spaceAfter=5),
        "body":      ParagraphStyle("B",   **base),
        "small":     ParagraphStyle("SM",  fontName="Helvetica", fontSize=8, textColor=GREY, leading=11),
        "bold":      ParagraphStyle("BD",  fontName="Helvetica-Bold", fontSize=9, leading=13, textColor=DARK),
        "center":    ParagraphStyle("C",   **{**base, "alignment": TA_CENTER}),
        "right":     ParagraphStyle("R",   **{**base, "alignment": TA_RIGHT}),
        "green_big": ParagraphStyle("GB",  fontName="Helvetica-Bold", fontSize=28, textColor=GREEN, alignment=TA_CENTER),
    }


# ─── Header Block ─────────────────────────────────────────────────────────────
def _header(story, S, doc_title=""):
    header_data = [[
        Paragraph("<b>Kisun Cell Cibubur</b>",
                  ParagraphStyle("HN", fontName="Helvetica-Bold", fontSize=17, textColor=GREEN)),
        Paragraph(
            "Kp. Cikeas, RT 001/RW 001, Desa Nagrak,<br/>"
            "Gunung Putri, Kabupaten Bogor, Jawa Barat<br/>"
            "<b>Kontak:</b> +62 882-2479-7207",
            ParagraphStyle("HA", fontName="Helvetica", fontSize=8,
                           textColor=GREY, alignment=TA_RIGHT, leading=12)),
    ]]
    ht = Table(header_data, colWidths=[PW*0.55, PW*0.45])
    ht.setStyle(TableStyle([("VALIGN", (0,0), (-1,-1), "MIDDLE"), ("BOTTOMPADDING", (0,0), (-1,-1), 6)]))
    story.append(ht)
    story.append(HRFlowable(width="100%", thickness=2, color=GREEN, spaceAfter=6))
    if doc_title:
        story.append(Paragraph(doc_title, S["title"]))
        story.append(Paragraph(
            f"Insight analisa laporan produk penjualan  |  "
            f"Dicetak: {datetime.datetime.now().strftime('%d %B %Y, %H:%M')}",
            S["sub"]))
        story.append(HRFlowable(width="100%", thickness=0.5,
                                color=colors.HexColor("#E0E0E0"), spaceAfter=8))


def _footer():
    return (f"Kisun Cell Cibubur  |  Kp. Cikeas, Desa Nagrak, Gunung Putri, Kab. Bogor  |  "
            f"+62 882-2479-7207  |  Dicetak: {datetime.datetime.now().strftime('%d %B %Y %H:%M')}")


def _tbl_style(header_bg=GREEN, row_colors=None):
    rc = row_colors or [WHITE, LGREY]
    return TableStyle([
        ("BACKGROUND",    (0,0), (-1,0),  header_bg),
        ("TEXTCOLOR",     (0,0), (-1,0),  WHITE),
        ("FONTNAME",      (0,0), (-1,0),  "Helvetica-Bold"),
        ("FONTSIZE",      (0,0), (-1,-1), 8),
        ("ROWBACKGROUNDS",(0,1), (-1,-1), rc),
        ("GRID",          (0,0), (-1,-1), 0.25, colors.HexColor("#CCCCCC")),
        ("TOPPADDING",    (0,0), (-1,-1), 4),
        ("BOTTOMPADDING", (0,0), (-1,-1), 4),
        ("LEFTPADDING",   (0,0), (-1,-1), 6),
        ("RIGHTPADDING",  (0,0), (-1,-1), 6),
        ("ALIGN",         (0,0), (-1,-1), "LEFT"),
        ("VALIGN",        (0,0), (-1,-1), "MIDDLE"),
    ])


def _doc(buf):
    return SimpleDocTemplate(buf, pagesize=A4,
                             leftMargin=20*mm, rightMargin=20*mm,
                             topMargin=15*mm, bottomMargin=15*mm)


def _ttd_block(story, S, uname, fname_user):
    """Blok tanda tangan di bagian bawah setiap PDF."""
    story.append(Spacer(1, 20))
    story.append(HRFlowable(width="100%", thickness=0.5,
                             color=colors.HexColor("#E0E0E0"), spaceAfter=10))

    now_str = datetime.datetime.now().strftime("%d %B %Y")
    ttd_data = [
        [
            Paragraph(f"Diketahui oleh,\n\n\n\n\n\n___________________________\n"
                      f"Pimpinan Toko\n<b>Kisun Cell Cibubur</b>",
                      ParagraphStyle("TTD1", fontName="Helvetica", fontSize=9,
                                     textColor=DARK, leading=14)),
            Paragraph("",  ParagraphStyle("TTD_SP", fontSize=9)),
            Paragraph(f"Dibuat oleh,\n\n\n\n\n\n___________________________\n"
                      f"<b>{fname_user}</b>\n({uname})\nTanggal: {now_str}",
                      ParagraphStyle("TTD2", fontName="Helvetica", fontSize=9,
                                     textColor=DARK, leading=14)),
        ]
    ]
    ttd_t = Table(ttd_data, colWidths=[PW*0.38, PW*0.24, PW*0.38])
    ttd_t.setStyle(TableStyle([
        ("VALIGN",  (0,0), (-1,-1), "TOP"),
        ("ALIGN",   (0,0), (-1,-1), "CENTER"),
        ("TOPPADDING",    (0,0), (-1,-1), 4),
        ("BOTTOMPADDING", (0,0), (-1,-1), 4),
    ]))
    story.append(ttd_t)
    story.append(Spacer(1, 8))
    story.append(Paragraph(_footer(), S["small"]))


# ══════════════════════════════════════════════════════════════════════════════
# OUTPUT 1 — Data Penjualan Awal
# ══════════════════════════════════════════════════════════════════════════════
def pdf_data_awal(df: pd.DataFrame, uname: str = "", fname_user: str = "") -> bytes:
    buf = BytesIO()
    doc = _doc(buf)
    S = _S()
    story = []

    _header(story, S, "Output 1 — Data Penjualan Awal")

    story.append(Paragraph(
        f"Total baris data: <b>{len(df):,}</b> transaksi  |  "
        f"Kolom: {', '.join(str(c) for c in df.columns.tolist())}",
        S["body"]))
    story.append(Spacer(1, 8))

    sample = df.head(60)
    col_w  = PW / max(len(sample.columns), 1)
    tdata  = [[str(c) for c in sample.columns]]
    for _, row in sample.iterrows():
        tdata.append([str(v)[:35] for v in row.values])

    t = Table(tdata, colWidths=[col_w]*len(sample.columns), repeatRows=1)
    t.setStyle(_tbl_style())
    story.append(t)

    if len(df) > 60:
        story.append(Spacer(1, 4))
        story.append(Paragraph(
            f"... dan {len(df)-60:,} baris lainnya. Ditampilkan 60 baris pertama.",
            S["small"]))

    _ttd_block(story, S, uname, fname_user)
    doc.build(story)
    return buf.getvalue()


# ══════════════════════════════════════════════════════════════════════════════
# OUTPUT 2 — Preprocessing & Normalisasi
# ══════════════════════════════════════════════════════════════════════════════
def pdf_preprocessing(data_produk: pd.DataFrame, X_scaled,
                      uname: str = "", fname_user: str = "") -> bytes:
    buf = BytesIO()
    doc = _doc(buf)
    S = _S()
    story = []

    _header(story, S, "Output 2 — Preprocessing & Normalisasi Data")

    story.append(Paragraph(
        f"Produk unik: <b>{len(data_produk)}</b>  |  "
        "Fitur: jumlah_transaksi, total_penjualan  |  "
        "Normalisasi: StandardScaler (mean=0, std=1)",
        S["body"]))
    story.append(Spacer(1, 10))

    story.append(Paragraph("Agregasi Data per Produk:", S["section"]))
    rows = [["Nama Produk", "Jumlah Transaksi", "Total Penjualan (Rp)"]]
    for _, r in data_produk.iterrows():
        rows.append([str(r["nama_item"]), str(int(r["jumlah_transaksi"])),
                     f"Rp {r['total_penjualan']:,.0f}"])
    t = Table(rows, colWidths=[PW*0.55, PW*0.22, PW*0.23], repeatRows=1)
    t.setStyle(_tbl_style())
    story.append(t)
    story.append(Spacer(1, 12))

    story.append(Paragraph("Statistik Deskriptif:", S["section"]))
    desc = data_produk[["jumlah_transaksi","total_penjualan"]].describe().round(2)
    desc_rows = [["Statistik", "Jumlah Transaksi", "Total Penjualan (Rp)"]]
    for idx, row in desc.iterrows():
        desc_rows.append([str(idx), f"{row['jumlah_transaksi']:.2f}",
                          f"Rp {row['total_penjualan']:,.2f}"])
    t2 = Table(desc_rows, colWidths=[PW*0.25, PW*0.35, PW*0.40])
    t2.setStyle(_tbl_style())
    story.append(t2)
    story.append(Spacer(1, 12))

    story.append(Paragraph("Data Setelah Normalisasi StandardScaler (semua produk):", S["section"]))
    norm_rows = [["No.", "Nama Produk", "trx_scaled", "penjualan_scaled"]]
    for i, (_, r) in enumerate(data_produk.iterrows()):
        norm_rows.append([str(i+1), str(r["nama_item"]),
                          f"{X_scaled[i][0]:.4f}", f"{X_scaled[i][1]:.4f}"])
    t3 = Table(norm_rows, colWidths=[PW*0.08, PW*0.52, PW*0.20, PW*0.20], repeatRows=1)
    t3.setStyle(_tbl_style())
    story.append(t3)

    _ttd_block(story, S, uname, fname_user)
    doc.build(story)
    return buf.getvalue()


# ══════════════════════════════════════════════════════════════════════════════
# OUTPUT 3 — Proses Iterasi K-Means
# ══════════════════════════════════════════════════════════════════════════════
def pdf_iterasi(history: list, n_iter: int, silhouette: float,
                final_dist: list, uname: str = "", fname_user: str = "") -> bytes:
    buf = BytesIO()
    doc = _doc(buf)
    S = _S()
    story = []

    _header(story, S, "Output 3 — Proses Iterasi K-Means")

    nc = len(final_dist) if final_dist else 3
    story.append(Paragraph(
        f"Total iterasi hingga konvergen: <b>{n_iter}</b>  |  "
        f"Toleransi: <b>1e-4</b>  |  "
        f"Silhouette Score: <b>{silhouette:.3f}</b>  |  "
        f"Jumlah Cluster: <b>{nc}</b>",
        S["body"]))
    story.append(Spacer(1, 10))

    story.append(Paragraph("Detail Setiap Iterasi:", S["section"]))
    c_headers = [f"C{i}" for i in range(nc)]
    header_row = ["Iterasi"] + c_headers + ["Perubahan Centroid", "Status"]
    iter_rows  = [header_row]
    for h in history:
        d = h["distribusi"]
        status = "Konvergen" if h["perubahan"] < 1e-4 else ""
        row = [str(h["iterasi"])]
        for ci in range(nc):
            row.append(str(int(d[ci])) if ci < len(d) else "0")
        row += [f"{h['perubahan']:.6f}", status]
        iter_rows.append(row)

    col_ws = [16*mm] + [18*mm]*nc + [40*mm, 28*mm]
    t = Table(iter_rows, colWidths=col_ws, repeatRows=1)
    ts = _tbl_style()
    ts.add("ALIGN",  (0,0), (-1,-1), "CENTER")
    ts.add("BACKGROUND", (0,len(iter_rows)-1), (-1,-1), LGREEN)
    t.setStyle(ts)
    story.append(t)
    story.append(Spacer(1, 12))

    story.append(Paragraph("Distribusi Cluster Final:", S["section"]))
    fd_header = [f"Cluster {i}" for i in range(nc)]
    fd_row    = [str(final_dist[i]) if i < len(final_dist) else "0" for i in range(nc)]
    t2 = Table([fd_header, fd_row], colWidths=[PW/nc]*nc)
    t2.setStyle(TableStyle([
        ("BACKGROUND",    (0,0), (-1,0),  GREEN),
        ("TEXTCOLOR",     (0,0), (-1,0),  WHITE),
        ("FONTNAME",      (0,0), (-1,0),  "Helvetica-Bold"),
        ("FONTSIZE",      (0,0), (-1,-1), 10),
        ("ALIGN",         (0,0), (-1,-1), "CENTER"),
        ("FONTNAME",      (0,1), (-1,1),  "Helvetica-Bold"),
        ("FONTSIZE",      (0,1), (-1,-1), 14),
        ("BACKGROUND",    (0,1), (-1,1),  LGREEN),
        ("GRID",          (0,0), (-1,-1), 0.5, GREY),
        ("TOPPADDING",    (0,0), (-1,-1), 8),
        ("BOTTOMPADDING", (0,0), (-1,-1), 8),
    ]))
    story.append(t2)

    _ttd_block(story, S, uname, fname_user)
    doc.build(story)
    return buf.getvalue()


# ══════════════════════════════════════════════════════════════════════════════
# OUTPUT 4 — Hasil Clustering per Produk
# ══════════════════════════════════════════════════════════════════════════════
def pdf_hasil_clustering(data_produk: pd.DataFrame, silhouette: float,
                         uname: str = "", fname_user: str = "") -> bytes:
    buf = BytesIO()
    doc = _doc(buf)
    S = _S()
    story = []

    _header(story, S, "Output 4 — Hasil Clustering per Produk")

    story.append(Paragraph(
        f"Silhouette Score: <b>{silhouette:.3f}</b>  |  "
        f"Total produk dianalisis: <b>{len(data_produk)}</b>",
        S["body"]))
    story.append(Spacer(1, 10))

    CAT_COLOR = {"Sangat Laku": GREEN, "Sedang": AMBER, "Tidak Laku": RED_C}
    CAT_BG    = {"Sangat Laku": LGREEN,
                 "Sedang":      colors.HexColor("#FFF3E0"),
                 "Tidak Laku":  colors.HexColor("#FCEBEB")}

    for kat in ["Sangat Laku", "Sedang", "Tidak Laku"]:
        subset = data_produk[data_produk["kategori"] == kat]
        if subset.empty:
            continue
        subset = subset.sort_values("jumlah_transaksi", ascending=False)
        story.append(Paragraph(f"{kat.upper()} — {len(subset)} Produk",
                               ParagraphStyle("CAT", fontName="Helvetica-Bold", fontSize=11,
                                              textColor=CAT_COLOR[kat], spaceBefore=10, spaceAfter=4)))
        rows = [["No.", "Nama Produk", "Jumlah Transaksi", "Total Penjualan (Rp)"]]
        for i, (_, r) in enumerate(subset.iterrows(), 1):
            rows.append([str(i), str(r["nama_item"]),
                         str(int(r["jumlah_transaksi"])),
                         f"Rp {r['total_penjualan']:,.0f}"])
        t = Table(rows, colWidths=[PW*0.07, PW*0.53, PW*0.18, PW*0.22], repeatRows=1)
        ts = _tbl_style(header_bg=CAT_COLOR[kat], row_colors=[WHITE, CAT_BG[kat]])
        ts.add("ALIGN", (2,0), (-1,-1), "RIGHT")
        t.setStyle(ts)
        story.append(t)

    _ttd_block(story, S, uname, fname_user)
    doc.build(story)
    return buf.getvalue()


# ══════════════════════════════════════════════════════════════════════════════
# OUTPUT 5 — Ringkasan & Rekomendasi Bisnis
# ══════════════════════════════════════════════════════════════════════════════
def pdf_ringkasan(data_produk: pd.DataFrame, silhouette: float, n_iter: int,
                  uname: str = "", fname_user: str = "") -> bytes:
    buf = BytesIO()
    doc = _doc(buf)
    S = _S()
    story = []

    _header(story, S, "Output 5 — Ringkasan & Rekomendasi Bisnis")

    cats = [k for k in ["Sangat Laku","Sedang","Tidak Laku"]
            if k in data_produk["kategori"].values]

    kpi_data = [
        ["Total Produk", "Total Transaksi", "Total Omzet", "Silhouette Score"],
        [
            str(len(data_produk)),
            f"{data_produk['jumlah_transaksi'].sum():,}",
            f"Rp {data_produk['total_penjualan'].sum():,.0f}",
            f"{silhouette:.3f}",
        ],
    ]
    kpi_t = Table(kpi_data, colWidths=[PW/4]*4)
    kpi_t.setStyle(TableStyle([
        ("BACKGROUND",    (0,0), (-1,0),  GREEN),
        ("TEXTCOLOR",     (0,0), (-1,0),  WHITE),
        ("FONTNAME",      (0,0), (-1,0),  "Helvetica-Bold"),
        ("FONTSIZE",      (0,0), (-1,0),  9),
        ("BACKGROUND",    (0,1), (-1,1),  LGREEN),
        ("FONTNAME",      (0,1), (-1,1),  "Helvetica-Bold"),
        ("FONTSIZE",      (0,1), (-1,1),  13),
        ("TEXTCOLOR",     (0,1), (-1,1),  DARK),
        ("ALIGN",         (0,0), (-1,-1), "CENTER"),
        ("VALIGN",        (0,0), (-1,-1), "MIDDLE"),
        ("GRID",          (0,0), (-1,-1), 0.3, GREY),
        ("TOPPADDING",    (0,0), (-1,-1), 8),
        ("BOTTOMPADDING", (0,0), (-1,-1), 8),
    ]))
    story.append(kpi_t)
    story.append(Spacer(1, 12))

    story.append(Paragraph("Ringkasan Statistik per Kategori:", S["section"]))
    summary = data_produk.groupby("kategori").agg(
        jml_produk    =("nama_item",         "count"),
        rata_transaksi=("jumlah_transaksi",  "mean"),
        ttl_transaksi =("jumlah_transaksi",  "sum"),
        rata_penjualan=("total_penjualan",   "mean"),
        total_omzet   =("total_penjualan",   "sum"),
    ).reindex(cats)

    sum_rows = [["Kategori","Jml Produk","Rata Transaksi","Total Transaksi","Rata Penjualan","Total Omzet"]]
    for kat in cats:
        r = summary.loc[kat]
        sum_rows.append([kat, str(int(r["jml_produk"])), f"{r['rata_transaksi']:.1f}x",
                         str(int(r["ttl_transaksi"])), f"Rp {r['rata_penjualan']:,.0f}",
                         f"Rp {r['total_omzet']:,.0f}"])
    sum_rows.append(["TOTAL", str(len(data_produk)),
                     f"{data_produk['jumlah_transaksi'].mean():.1f}x",
                     str(data_produk["jumlah_transaksi"].sum()),
                     f"Rp {data_produk['total_penjualan'].mean():,.0f}",
                     f"Rp {data_produk['total_penjualan'].sum():,.0f}"])
    sum_t = Table(sum_rows, colWidths=[PW*0.17,PW*0.13,PW*0.15,PW*0.15,PW*0.20,PW*0.20], repeatRows=1)
    ts = _tbl_style()
    ts.add("BACKGROUND", (0,len(sum_rows)-1), (-1,-1), LGREEN)
    ts.add("FONTNAME",   (0,len(sum_rows)-1), (-1,-1), "Helvetica-Bold")
    ts.add("ALIGN",      (1,0), (-1,-1), "RIGHT")
    sum_t.setStyle(ts)
    story.append(sum_t)
    story.append(Spacer(1, 12))

    story.append(Paragraph("Parameter Analisis:", S["section"]))
    interp = ("Baik (score >= 0.5)" if silhouette>=.5
              else "Sedang (0.25 <= score < 0.5)" if silhouette>=.25
              else "Kurang Baik (score < 0.25)")
    param_rows = [
        ["Algoritma",         "K-Means Clustering"],
        ["Jumlah Cluster (K)", str(len(cats))],
        ["Total Iterasi",     str(n_iter)],
        ["Toleransi",         "1e-4"],
        ["Normalisasi",       "StandardScaler"],
        ["Fitur",             "jumlah_transaksi, total_penjualan"],
        ["Silhouette Score",  f"{silhouette:.3f}"],
        ["Interpretasi",      interp],
    ]
    p_t = Table(param_rows, colWidths=[PW*0.35, PW*0.65])
    p_ts = TableStyle([
        ("FONTNAME",      (0,0), (0,-1),  "Helvetica-Bold"),
        ("FONTSIZE",      (0,0), (-1,-1), 8.5),
        ("ROWBACKGROUNDS",(0,0), (-1,-1), [WHITE, LGREY]),
        ("GRID",          (0,0), (-1,-1), 0.25, colors.HexColor("#DDDDDD")),
        ("TOPPADDING",    (0,0), (-1,-1), 5),
        ("BOTTOMPADDING", (0,0), (-1,-1), 5),
        ("LEFTPADDING",   (0,0), (-1,-1), 8),
        ("RIGHTPADDING",  (0,0), (-1,-1), 8),
        ("VALIGN",        (0,0), (-1,-1), "MIDDLE"),
    ])
    p_t.setStyle(p_ts)
    story.append(p_t)
    story.append(Spacer(1, 12))

    story.append(Paragraph("Rekomendasi Bisnis:", S["section"]))
    sangat = (data_produk[data_produk["kategori"]=="Sangat Laku"]["nama_item"]
              .tolist() if "Sangat Laku" in data_produk["kategori"].values else [])
    tidak  = (data_produk[data_produk["kategori"]=="Tidak Laku"]["nama_item"]
              .tolist() if "Tidak Laku" in data_produk["kategori"].values else [])
    recs = [
        ("1. Pertahankan Stok Produk Laris",
         f"Produk: {', '.join(sangat[:6])}{'...' if len(sangat)>6 else ''}. Pastikan selalu tersedia."),
        ("2. Evaluasi Produk Tidak Laku",
         f"Pertimbangkan mengurangi/menghentikan: {', '.join(tidak[:6])}{'...' if len(tidak)>6 else ''}."),
        ("3. Promosi Produk Kategori Sedang",
         "Tingkatkan visibilitas dengan bundling atau diskon."),
        ("4. Optimasi Pengadaan Modal",
         "Fokuskan anggaran pada produk Sangat Laku untuk memaksimalkan arus kas."),
    ]
    for title, desc in recs:
        story.append(Paragraph(f"<b>{title}</b>", S["bold"]))
        story.append(Paragraph(desc, S["body"]))
        story.append(Spacer(1, 5))

    _ttd_block(story, S, uname, fname_user)
    doc.build(story)
    return buf.getvalue()
