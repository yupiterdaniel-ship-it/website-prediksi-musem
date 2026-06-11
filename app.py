import io
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title='Museum Analytics · Prediksi Pengunjung',
    page_icon='🏛️',
    layout='wide',
    initial_sidebar_state='expanded',
)

# ── Design tokens ─────────────────────────────────────────────────────────────
# Palette: warm sand background, deep slate primary, amber accent, sage secondary
BG        = '#F7F5F2'   # warm off-white background
SURFACE   = '#FFFFFF'   # card surface
BORDER    = '#E4E0D9'   # subtle border
TEXT_PRI  = '#1C1917'   # near-black primary text
TEXT_SEC  = '#78716C'   # stone-500 secondary text
TEXT_MUT  = '#A8A29E'   # stone-400 muted
ACCENT    = '#B45309'   # amber-700 — warm and authoritative
ACCENT_LT = '#FEF3C7'   # amber-50 light tint
TEAL      = '#0F766E'   # teal-700
TEAL_LT   = '#CCFBF1'   # teal-50
NAVY      = '#1E3A5F'   # deep navy for charts
CHART1    = '#B45309'   # amber
CHART2    = '#0F766E'   # teal
CHART3    = '#6366F1'   # indigo
CHART4    = '#E11D48'   # rose
CHART_BG  = '#FAFAF9'   # chart canvas

# ── Global CSS ────────────────────────────────────────────────────────────────
st.markdown(f"""
<style>
/* ── Base ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Playfair+Display:wght@700&display=swap');

html, body, [class*="css"] {{
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}}

.stApp {{
    background-color: {BG};
    color: {TEXT_PRI};
}}

.block-container {{
    padding: 2rem 2.5rem 3rem !important;
    max-width: 1280px;
}}

/* ── Sidebar ── */
[data-testid="stSidebar"] {{
    background-color: {SURFACE};
    border-right: 1px solid {BORDER};
}}
[data-testid="stSidebar"] .block-container {{
    padding: 2rem 1.5rem !important;
}}

/* ── Hide Streamlit chrome ── */
#MainMenu, footer, header {{ visibility: hidden; }}

/* ── Page header ── */
.page-header {{
    margin-bottom: 2rem;
    padding-bottom: 1.5rem;
    border-bottom: 1px solid {BORDER};
}}
.page-header .eyebrow {{
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: {ACCENT};
    margin-bottom: 0.35rem;
}}
.page-header h1 {{
    font-family: 'Playfair Display', Georgia, serif;
    font-size: 2rem;
    font-weight: 700;
    color: {TEXT_PRI};
    margin: 0 0 0.4rem 0;
    line-height: 1.2;
}}
.page-header .subtitle {{
    font-size: 14px;
    color: {TEXT_SEC};
    margin: 0;
}}

/* ── KPI cards ── */
.kpi-grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 1rem;
    margin-bottom: 2rem;
}}
.kpi-card {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 10px;
    padding: 1.25rem 1.4rem;
    position: relative;
    overflow: hidden;
}}
.kpi-card::before {{
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: {ACCENT};
    border-radius: 10px 10px 0 0;
}}
.kpi-card.teal::before {{ background: {TEAL}; }}
.kpi-card .label {{
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: {TEXT_MUT};
    margin-bottom: 0.5rem;
}}
.kpi-card .value {{
    font-size: 1.75rem;
    font-weight: 700;
    color: {TEXT_PRI};
    line-height: 1;
    margin-bottom: 0.3rem;
}}
.kpi-card .sub {{
    font-size: 12px;
    color: {TEXT_SEC};
}}

/* ── Section label ── */
.section-label {{
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: {TEXT_MUT};
    margin-bottom: 0.5rem;
}}
.section-title {{
    font-size: 1.05rem;
    font-weight: 600;
    color: {TEXT_PRI};
    margin-bottom: 1.25rem;
}}

/* ── Prediction card ── */
.pred-card {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 10px;
    padding: 1.75rem;
    margin-top: 1rem;
    text-align: center;
}}
.pred-card .pred-label {{
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: {TEXT_MUT};
    margin-bottom: 0.5rem;
}}
.pred-card .pred-value {{
    font-family: 'Playfair Display', Georgia, serif;
    font-size: 3.5rem;
    font-weight: 700;
    color: {ACCENT};
    line-height: 1;
    margin-bottom: 0.3rem;
}}
.pred-card .pred-unit {{
    font-size: 13px;
    color: {TEXT_SEC};
    font-weight: 500;
}}

/* ── Tag badge ── */
.tag {{
    display: inline-block;
    font-size: 11px;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 4px;
    margin-right: 4px;
}}
.tag-amber {{ background: {ACCENT_LT}; color: {ACCENT}; }}
.tag-teal  {{ background: {TEAL_LT};   color: {TEAL};   }}

/* ── Dataframe ── */
[data-testid="stDataFrame"] {{ border: 1px solid {BORDER} !important; border-radius: 8px; overflow: hidden; }}

/* ── Metrics override ── */
[data-testid="stMetricValue"] {{ color: {TEXT_PRI}; font-weight: 700; }}
[data-testid="stMetricLabel"] {{ color: {TEXT_SEC}; }}

/* ── Upload / info box ── */
[data-testid="stFileUploader"] {{
    border: 1.5px dashed {BORDER};
    border-radius: 8px;
    padding: 0.5rem;
}}

/* ── Radio buttons ── */
.stRadio > label {{ font-size: 13px; font-weight: 500; color: {TEXT_SEC}; }}

/* ── Sidebar headings ── */
.sidebar-section {{
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: {TEXT_MUT};
    margin: 1.5rem 0 0.5rem;
}}

/* ── Divider ── */
hr {{ border-color: {BORDER}; margin: 1.75rem 0; }}

/* ── Download button ── */
[data-testid="stDownloadButton"] button {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    color: {TEXT_PRI};
    font-weight: 500;
    font-size: 13px;
    border-radius: 6px;
    padding: 0.4rem 1rem;
    transition: border-color 0.15s;
}}
[data-testid="stDownloadButton"] button:hover {{
    border-color: {ACCENT};
    color: {ACCENT};
}}

/* ── Select / widget labels ── */
label[data-testid="stWidgetLabel"] {{
    font-size: 12px;
    font-weight: 600;
    color: {TEXT_SEC} !important;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}}
</style>
""", unsafe_allow_html=True)

# ── Constants ─────────────────────────────────────────────────────────────────
HARI_MAP   = {'Senin':1,'Selasa':2,'Rabu':3,'Kamis':4,'Jumat':5,'Sabtu':6,'Minggu':7}
ORDER_HARI = list(HARI_MAP.keys())

# ── Data helpers ──────────────────────────────────────────────────────────────
@st.cache_data
def load_default_dataset():
    try:
        return pd.read_csv('dataset_museum_2020_2026.csv')
    except FileNotFoundError:
        return None

@st.cache_resource
def train_model(df):
    data = df.copy()
    data['Tanggal']      = pd.to_datetime(data['Tanggal'])
    data['HariNum']      = data['Hari'].map(HARI_MAP)
    X                    = data[['HariNum','Libur','StudyTour']]
    y                    = data['Pengunjung']
    model                = GradientBoostingRegressor(n_estimators=200, learning_rate=0.1, max_depth=4, random_state=42)
    model.fit(X, y)
    data['PrediksiTrain'] = model.predict(X)
    mae                  = mean_absolute_error(y, data['PrediksiTrain'])
    return model, data, mae

def validate_dataset(df):
    required = {'Tanggal','Hari','Libur','StudyTour','Pengunjung'}
    missing  = required - set(df.columns)
    if missing:
        st.error(f'Kolom CSV tidak lengkap: **{", ".join(sorted(missing))}**')
        st.stop()
    return df

# ── Chart style ───────────────────────────────────────────────────────────────
def apply_chart_style():
    plt.rcParams.update({
        'figure.facecolor' : CHART_BG,
        'axes.facecolor'   : CHART_BG,
        'axes.edgecolor'   : BORDER,
        'axes.spines.top'  : False,
        'axes.spines.right': False,
        'axes.labelcolor'  : TEXT_SEC,
        'axes.labelsize'   : 10,
        'xtick.color'      : TEXT_MUT,
        'ytick.color'      : TEXT_MUT,
        'xtick.labelsize'  : 9,
        'ytick.labelsize'  : 9,
        'text.color'       : TEXT_PRI,
        'grid.color'       : BORDER,
        'grid.alpha'       : 1,
        'grid.linewidth'   : 0.8,
        'font.family'      : 'DejaVu Sans',
    })

def annotate_bars(ax, bars, values, fmt='{:.0f}', color=TEXT_SEC, offset_ratio=0.02):
    y_max = ax.get_ylim()[1]
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + y_max * offset_ratio,
            fmt.format(val),
            ha='center', va='bottom', fontsize=8.5, color=color, fontweight='600',
        )

def make_dashboard_chart(df, model, mae):
    apply_chart_style()
    fig = plt.figure(figsize=(18, 12))
    fig.patch.set_facecolor(CHART_BG)
    gs  = fig.add_gridspec(2, 3, hspace=0.48, wspace=0.36)
    ax1 = fig.add_subplot(gs[0, :2])
    ax2 = fig.add_subplot(gs[0, 2])
    ax3 = fig.add_subplot(gs[1, 0])
    ax4 = fig.add_subplot(gs[1, 1])
    ax5 = fig.add_subplot(gs[1, 2])

    # ── 1. Monthly actual vs prediction ──────────────────────────────────────
    tmp     = df.copy()
    tmp['YearMonth'] = tmp['Tanggal'].dt.to_period('M')
    monthly = (
        tmp.groupby('YearMonth')
           .agg(Aktual=('Pengunjung','sum'), Prediksi=('PrediksiTrain','sum'))
           .reset_index()
    )
    monthly['YM_str'] = monthly['YearMonth'].astype(str)

    ax1.plot(monthly['YM_str'], monthly['Aktual'],   color=CHART1, linewidth=2,   label='Aktual',   alpha=0.95, zorder=3)
    ax1.plot(monthly['YM_str'], monthly['Prediksi'], color=CHART2, linewidth=1.8, label='Prediksi', alpha=0.9,  linestyle='--', zorder=3)
    ax1.fill_between(monthly['YM_str'], monthly['Aktual'], monthly['Prediksi'], alpha=0.08, color=CHART1)

    ticks = [i for i, s in enumerate(monthly['YM_str']) if s.endswith(('-01','-07'))]
    ax1.set_xticks(ticks)
    ax1.set_xticklabels([monthly['YM_str'].iloc[t] for t in ticks], rotation=38, ha='right', fontsize=8)
    ax1.set_title('Aktual vs Prediksi — Bulanan', fontsize=11, fontweight='700', color=TEXT_PRI, pad=10)
    ax1.set_ylabel('Total Pengunjung/Bulan')
    ax1.legend(frameon=False, fontsize=9, labelcolor=TEXT_SEC)
    ax1.grid(True, axis='y')
    ax1.text(0.01, 0.93, f'MAE  {mae:.1f} org/hari', transform=ax1.transAxes,
             fontsize=9, color=ACCENT, fontweight='700',
             bbox=dict(boxstyle='round,pad=0.35', facecolor=ACCENT_LT, edgecolor='none'))

    # ── 2. Feature importance ─────────────────────────────────────────────────
    importances  = model.feature_importances_
    feat_labels  = ['Hari', 'Hari Libur', 'Study Tour']
    colors_fi    = [CHART1, CHART2, CHART3]
    bars = ax2.barh(feat_labels, importances, color=colors_fi, edgecolor='none', height=0.45)
    for bar, val in zip(bars, importances):
        ax2.text(bar.get_width() + 0.008, bar.get_y() + bar.get_height()/2,
                 f'{val:.3f}', va='center', fontsize=10, fontweight='700', color=TEXT_PRI)
    ax2.set_xlim(0, max(importances) * 1.35)
    ax2.set_title('Bobot Fitur Model', fontsize=11, fontweight='700', color=TEXT_PRI, pad=10)
    ax2.set_xlabel('Importance Score')
    ax2.grid(True, axis='x')
    ax2.invert_yaxis()

    # ── 3. MAE per year ───────────────────────────────────────────────────────
    df['Tahun'] = df['Tanggal'].dt.year
    mae_yearly  = (
        df.groupby('Tahun')
          .apply(lambda g: mean_absolute_error(g['Pengunjung'], g['PrediksiTrain']))
          .reset_index(name='MAE')
    )
    bars = ax3.bar(mae_yearly['Tahun'].astype(str), mae_yearly['MAE'],
                   color=CHART2, edgecolor='none', width=0.55, alpha=0.9)
    ax3.set_ylim(0, mae_yearly['MAE'].max() * 1.3)
    annotate_bars(ax3, bars, mae_yearly['MAE'], color=TEXT_SEC)
    ax3.set_title('Rata-rata Error per Tahun (MAE)', fontsize=11, fontweight='700', color=TEXT_PRI, pad=10)
    ax3.set_xlabel('Tahun')
    ax3.set_ylabel('MAE (orang/hari)')
    ax3.grid(True, axis='y')

    # ── 4. Avg visitors per day ───────────────────────────────────────────────
    avg_a = df.groupby('Hari')['Pengunjung'].mean().reindex(ORDER_HARI)
    avg_p = df.groupby('Hari')['PrediksiTrain'].mean().reindex(ORDER_HARI)
    x_pos = np.arange(len(ORDER_HARI))
    w     = 0.38
    ax4.bar(x_pos - w/2, avg_a, w, label='Aktual',   color=CHART1, edgecolor='none', alpha=0.9)
    ax4.bar(x_pos + w/2, avg_p, w, label='Prediksi', color=CHART2, edgecolor='none', alpha=0.9)
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels(ORDER_HARI, rotation=30, ha='right', fontsize=9)
    ax4.set_title('Rata-rata Pengunjung per Hari', fontsize=11, fontweight='700', color=TEXT_PRI, pad=10)
    ax4.set_ylabel('Rata-rata Pengunjung')
    ax4.legend(frameon=False, fontsize=9, labelcolor=TEXT_SEC)
    ax4.grid(True, axis='y')

    # ── 5. Scenario predictions ───────────────────────────────────────────────
    skenario = {
        'Senin\nBiasa'      : {'HariNum':1,'Libur':0,'StudyTour':0},
        'Rabu\n+StudyTour'  : {'HariNum':3,'Libur':0,'StudyTour':1},
        'Jumat\nBiasa'      : {'HariNum':5,'Libur':0,'StudyTour':0},
        'Sabtu\nLibur'      : {'HariNum':6,'Libur':1,'StudyTour':0},
        'Minggu\nLibur'     : {'HariNum':7,'Libur':1,'StudyTour':0},
    }
    preds      = model.predict(pd.DataFrame(list(skenario.values()))).round(0).astype(int)
    bar_colors = [CHART2 if v['Libur'] else CHART1 for v in skenario.values()]
    bars       = ax5.bar(list(skenario.keys()), preds, color=bar_colors, edgecolor='none', width=0.55, alpha=0.9)
    ax5.set_ylim(0, max(preds) * 1.3)
    annotate_bars(ax5, bars, preds, color=TEXT_PRI)
    ax5.set_title('Prediksi per Skenario', fontsize=11, fontweight='700', color=TEXT_PRI, pad=10)
    ax5.set_ylabel('Estimasi Pengunjung')
    ax5.grid(True, axis='y')
    leg_patches = [
        mpatches.Patch(color=CHART1, label='Hari Biasa'),
        mpatches.Patch(color=CHART2, label='Hari Libur'),
    ]
    ax5.legend(handles=leg_patches, frameon=False, fontsize=9, labelcolor=TEXT_SEC)

    plt.suptitle('', y=0)  # suppress default
    return fig

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="margin-bottom:1.5rem;">
        <div style="font-size:18px;font-weight:700;color:#1C1917;">🏛️ Museum Analytics</div>
        <div style="font-size:11px;color:#A8A29E;margin-top:2px;">Prediksi Pengunjung — ML Dashboard</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sidebar-section">Dataset</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader('Upload file CSV', type=['csv'], label_visibility='collapsed')
    st.markdown(f"""
    <div style="font-size:11px;color:{TEXT_MUT};margin-top:0.5rem;line-height:1.6;">
        Format kolom yang diperlukan:<br>
        <code style="background:{BG};padding:1px 4px;border-radius:3px;font-size:10px;">
        Tanggal · Hari · Libur · StudyTour · Pengunjung
        </code>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sidebar-section" style="margin-top:1.75rem;">Tentang Model</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div style="background:{BG};border:1px solid {BORDER};border-radius:8px;padding:12px 14px;font-size:12px;color:{TEXT_SEC};line-height:1.7;">
        <strong style="color:{TEXT_PRI};">Gradient Boosting Regressor</strong><br>
        Estimators: 200<br>
        Learning rate: 0.1<br>
        Max depth: 4<br>
        Fitur: Hari, Libur, StudyTour
    </div>
    """, unsafe_allow_html=True)

# ── Load data ─────────────────────────────────────────────────────────────────
if uploaded_file is not None:
    df_raw = pd.read_csv(uploaded_file)
else:
    df_raw = load_default_dataset()

if df_raw is None:
    st.markdown("""
    <div class="page-header">
        <div class="eyebrow">Museum Analytics</div>
        <h1>Prediksi Pengunjung Museum</h1>
        <p class="subtitle">Unggah dataset untuk memulai analisis prediktif.</p>
    </div>
    """, unsafe_allow_html=True)
    st.info('📂  Unggah file **dataset_museum_2020_2026.csv** melalui panel sebelah kiri untuk menjalankan dashboard.', icon=None)
    st.stop()

df_raw         = validate_dataset(df_raw)
model, df, mae = train_model(df_raw)

# ── Page header ───────────────────────────────────────────────────────────────
year_min = df['Tanggal'].dt.year.min()
year_max = df['Tanggal'].dt.year.max()

st.markdown(f"""
<div class="page-header">
    <div class="eyebrow">Museum Analytics · {year_min}–{year_max}</div>
    <h1>Prediksi Pengunjung Museum</h1>
    <p class="subtitle">
        Analisis dan proyeksi kunjungan berbasis Machine Learning — Gradient Boosting Regressor
    </p>
</div>
""", unsafe_allow_html=True)

# ── KPI cards ─────────────────────────────────────────────────────────────────
avg_visit  = df['Pengunjung'].mean()
total_data = len(df)

st.markdown(f"""
<div class="kpi-grid">
  <div class="kpi-card">
    <div class="label">Total Data</div>
    <div class="value">{total_data:,}</div>
    <div class="sub">hari terekam</div>
  </div>
  <div class="kpi-card teal">
    <div class="label">Error Model (MAE)</div>
    <div class="value">{mae:.1f}</div>
    <div class="sub">orang per hari</div>
  </div>
  <div class="kpi-card">
    <div class="label">Rata-rata Aktual</div>
    <div class="value">{avg_visit:.0f}</div>
    <div class="sub">pengunjung per hari</div>
  </div>
  <div class="kpi-card teal">
    <div class="label">Rentang Data</div>
    <div class="value">{year_max - year_min + 1} thn</div>
    <div class="sub">{year_min} — {year_max}</div>
  </div>
</div>
""", unsafe_allow_html=True)

# ── Prediction + table ────────────────────────────────────────────────────────
col_pred, col_tbl = st.columns([1, 1.6], gap='large')

with col_pred:
    st.markdown('<div class="section-label">Simulasi Prediksi</div>', unsafe_allow_html=True)

    hari_sel   = st.selectbox('Pilih Hari', ORDER_HARI, index=6)
    col_l, col_r = st.columns(2)
    with col_l:
        libur_sel = st.radio('Hari Libur', ['Tidak', 'Ya'], horizontal=False, index=1)
    with col_r:
        tour_sel  = st.radio('Study Tour', ['Tidak', 'Ya'], horizontal=False, index=0)

    input_df = pd.DataFrame([{
        'HariNum'  : HARI_MAP[hari_sel],
        'Libur'    : 1 if libur_sel == 'Ya' else 0,
        'StudyTour': 1 if tour_sel  == 'Ya' else 0,
    }])
    pred_val = model.predict(input_df)[0]

    tags_html = ''
    if libur_sel == 'Ya':
        tags_html += f'<span class="tag tag-amber">Hari Libur</span>'
    if tour_sel == 'Ya':
        tags_html += f'<span class="tag tag-teal">Study Tour</span>'
    if not tags_html:
        tags_html = f'<span class="tag" style="background:{BG};color:{TEXT_MUT};">Hari Biasa</span>'

    st.markdown(f"""
    <div class="pred-card">
        <div class="pred-label">Estimasi Pengunjung</div>
        <div class="pred-value">{pred_val:,.0f}</div>
        <div class="pred-unit">orang · {hari_sel}</div>
        <div style="margin-top:0.75rem;">{tags_html}</div>
    </div>
    """, unsafe_allow_html=True)

with col_tbl:
    st.markdown('<div class="section-label">Sampel Data & Prediksi</div>', unsafe_allow_html=True)
    display_df = (
        df[['Tanggal','Hari','Libur','StudyTour','Pengunjung','PrediksiTrain']]
          .rename(columns={'PrediksiTrain':'Prediksi'})
          .head(10)
    )
    display_df['Prediksi'] = display_df['Prediksi'].round(0).astype(int)
    st.dataframe(display_df, use_container_width=True, hide_index=True)

# ── Chart dashboard ───────────────────────────────────────────────────────────
st.markdown('<hr>', unsafe_allow_html=True)
st.markdown('<div class="section-label">Analisis Visual</div>', unsafe_allow_html=True)
st.markdown('<div class="section-title">Dashboard Grafik Performa Model</div>', unsafe_allow_html=True)

fig = make_dashboard_chart(df, model, mae)
st.pyplot(fig, use_container_width=True)

# ── Download ──────────────────────────────────────────────────────────────────
st.markdown('<hr>', unsafe_allow_html=True)
col_dl, _ = st.columns([1, 3])
with col_dl:
    csv_data = df.to_csv(index=False).encode('utf-8')
    st.download_button(
        '↓  Download Hasil Prediksi (.csv)',
        data=csv_data,
        file_name='hasil_prediksi_museum.csv',
        mime='text/csv',
    )

st.markdown(f"""
<div style="margin-top:2rem;padding-top:1rem;border-top:1px solid {BORDER};
     font-size:11px;color:{TEXT_MUT};display:flex;justify-content:space-between;">
    <span>Museum Analytics · Gradient Boosting Regressor</span>
    <span>Fitur: Hari, Libur, StudyTour</span>
</div>
""", unsafe_allow_html=True)
