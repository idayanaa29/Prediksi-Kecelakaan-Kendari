import streamlit as st
import pandas as pd
import numpy as np
import osmnx as ox
import networkx as nx
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from halaman_data import render_ringkasan_dataset, render_eksplorasi_data
from halaman_ml import render_prediksi_keparahan, render_evaluasi_model
from halaman_peta_astar import render_peta_kecelakaan, render_simulasi_astar
from halaman_akademik import render_metodologi, render_tentang_penelitian

st.set_page_config(
    page_title="Prediksi Keparahan Kecelakaan & Optimasi Jalur Darurat",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)

css_style = (
    "<style>"
    "@import url('https://googleapis.com');"
    "html, body, .stApp { font-family: 'Inter', sans-serif !important; background-color: #EAF6FF; color: #0A1F44; }"
    "h1, h2, h3, h4 { font-family: 'Space Grotesk', sans-serif !important; color: #0D3E7C !important; letter-spacing: -0.02em; }"
    "section[data-testid='stSidebar'] { background-color: #0A1F44 !important; }"
    "section[data-testid='stSidebar'] p, section[data-testid='stSidebar'] label, section[data-testid='stSidebar'] div[data-testid='stMarkdownContainer'] { color: #EAF6FF !important; font-family: 'Inter', sans-serif !important; }"
    "section[data-testid='stSidebar'] h3 { font-family: 'Space Grotesk', sans-serif !important; color: #FFFFFF !important; }"
    ".hero-box { background-color: #FFFFFF; border-top: 6px solid #1579E6; border-bottom: 2px solid #5BAFF9; padding: 28px; border-radius: 12px; margin-bottom: 20px; box-shadow: 0 4px 14px rgba(10,31,68,0.08); }"
    ".stat-card { background-color: #FFFFFF; padding: 18px; border-radius: 12px; border-left: 5px solid #1579E6; border-top: 1px solid #B9DEFF; box-shadow: 0 2px 8px rgba(10,31,68,0.06); margin-bottom: 12px; }"
    ".sys-card { background-color: #FFFFFF; padding: 20px; border-radius: 12px; border-top: 4px solid #1579E6; border-left: 1px solid #B9DEFF; border-right: 1px solid #B9DEFF; border-bottom: 1px solid #B9DEFF; box-shadow: 0 2px 8px rgba(10,31,68,0.06); height: 100%; }"
    "div.stButton > button, div.stFormSubmitButton > button { background-color: #1579E6 !important; color: #FFFFFF !important; font-family: 'Space Grotesk', sans-serif !important; border-radius: 8px !important; border: none !important; font-weight: 600 !important; }"
    "div.stButton > button:hover, div.stFormSubmitButton > button:hover { background-color: #0D3E7C !important; }"
    "</style>"
)
st.markdown(css_style, unsafe_allow_html=True)

@st.cache_resource
def init_system_resources():
    df_kdr = pd.read_csv('kendari_accidents_clean.csv')
    def map_time(h):
        return 'Morning' if 6 <= h < 12 else ('Afternoon' if 12 <= h < 18 else ('Evening' if 18 <= h < 21 else 'Night'))
    df_kdr['Time of Day'] = df_kdr['Hour'].apply(map_time)
    df_kdr['Day of Week'] = pd.to_datetime(df_kdr['Tanggal'], errors='coerce').dt.day_name().fillna('Monday')

    kec_urban = ['KADIA', 'MANDONGA', 'WUA-WUA', 'KAMBU', 'BARUGA', 'POASIA', 'KENDARI', 'KENDARI BARAT', 'ABELI', 'PUUWATU', 'NAMBO']
    df_kdr['Urban/Rural'] = df_kdr['Kecamatan'].apply(lambda x: 'Urban' if any(u in str(x).upper() for u in kec_urban) else 'Rural')
    df_kdr['Road Type'] = df_kdr['Kecamatan'].apply(lambda x: 'Highway' if any(r in str(x).upper() for r in ['RANOMEETO', 'KONDA', 'WOLASI']) else 'Main Road')
    df_kdr['Number of Vehicles Involved'] = df_kdr['Collision_Type'].apply(lambda t: 1 if t == 'Single-vehicle' else (3 if t == 'Multi-vehicle' else 2))
    df_kdr['Pedestrians Involved'] = df_kdr['Collision_Type'].apply(lambda t: 1 if t == 'Pedestrian' else 0)

    map_label = {'Minor': 'Ringan', 'Serious': 'Sedang', 'Fatal': 'Berat'}
    df_kdr['Label_Keparahan'] = df_kdr['Accident_Severity'].map(map_label).fillna('Ringan')

    fitur = ['Time of Day', 'Day of Week', 'Urban/Rural', 'Road Type', 'Number of Vehicles Involved', 'Pedestrians Involved']
    y_train = df_kdr['Accident_Severity'].map({'Minor': 'Minor', 'Serious': 'Moderate', 'Fatal': 'Severe'}).fillna('Minor')
    X_train_enc = pd.get_dummies(df_kdr[fitur], drop_first=False)

    dt_model = DecisionTreeClassifier(max_depth=10, min_samples_split=10, class_weight='balanced', random_state=42).fit(X_train_enc, y_train)
    rf_model = RandomForestClassifier(n_estimators=50, max_depth=8, min_samples_split=10, class_weight='balanced', random_state=42).fit(X_train_enc, y_train)

    G = ox.load_graphml('graf_jalan_kendari.graphml')
    pos_rs = {
        'RSUD Bahteramas (Baruga)': (-4.0309, 122.4952),
        'RSUD Kota Kendari (Kadia)': (-3.9926, 122.5126),
        'RS Bhayangkara Kendari (Mandonga)': (-3.9781, 122.5173),
        'RS Santa Anna (Kendari Barat)': (-3.9678, 122.5484),
        'RS Hermina Kendari (Wua-Wua)': (-3.9981, 122.5028)
    }
    node_pos = {k: {'node_id': ox.distance.nearest_nodes(G, X=lon, Y=lat), 'lat': lat, 'lon': lon} for k, (lat, lon) in pos_rs.items()}
    return df_kdr, dt_model, rf_model, X_train_enc.columns.tolist(), node_pos, G

df_kendari, dt_model, rf_model, feature_cols, node_pos_layanan, G_kendari = init_system_resources()

if 'menu_aktif' not in st.session_state:
    st.session_state.menu_aktif = "Beranda"

menu_list = [
    "Beranda",
    "Ringkasan Dataset",
    "Eksplorasi Data",
    "Prediksi Keparahan",
    "Evaluasi Model",
    "Peta Kecelakaan",
    "Simulasi Jalur Darurat",
    "Metodologi",
    "Tentang Penelitian"
]

with st.sidebar:
    st.markdown("<div style='margin-top: 24px;'></div>", unsafe_allow_html=True)
    st.markdown("<h3 style='margin-bottom: 4px;'>🚦 PREDIKSI & RUTE DARURAT</h3>", unsafe_allow_html=True)
    st.markdown("<p style='font-size:13px; color:#B9DEFF !important; margin-bottom: 10px;'>Prediksi Keparahan Kecelakaan Lalu Lintas dan Optimasi Jalur Darurat</p>", unsafe_allow_html=True)
    st.markdown("<hr style='margin: 10px 0 14px 0; border-color: rgba(234,246,255,0.2);'>", unsafe_allow_html=True)
    
    pilihan_menu = st.radio("NAVIGASI UTAMA", menu_list, index=menu_list.index(st.session_state.menu_aktif))
    st.session_state.menu_aktif = pilihan_menu
    
    st.markdown("<hr style='margin: 10px 0 12px 0; border-color: rgba(234,246,255,0.2);'>", unsafe_allow_html=True)
    st.markdown("<p style='font-weight:700; font-size:14px; margin-bottom: 4px;'>Metode Inti Sistem :</p>", unsafe_allow_html=True)
    st.markdown(
        "<p style='font-size:13px; line-height:1.5; color:#EAF6FF !important; margin-top:0px;'>"
        "Sistem ini mengintegrasikan klasifikasi tingkat keparahan kecelakaan menggunakan algoritma "
        "Decision Tree dan Random Forest dengan pencarian jalur respons darurat tercepat pada jaringan "
        "jalan perkotaan menggunakan algoritma A* berbasis jarak heuristik Haversine."
        "</p>",
        unsafe_allow_html=True
    )

def render_beranda():
    hero_html = (
        '<div class="hero-box">'
        '<h2 style="color:#0D3E7C; margin-bottom:8px;">PREDIKSI KEPARAHAN KECELAKAAN LALU LINTAS DAN OPTIMASI JALUR DARURAT</h2>'
        '<p style="color:#1579E6; font-size:15px; margin:0;">Klasifikasi tingkat keparahan kecelakaan menggunakan <b>Decision Tree</b> dan <b>Random Forest</b> serta simulasi penentuan jalur respons darurat tercepat menuju fasilitas kesehatan menggunakan <b>Algoritma A*</b>.</p>'
        '</div>'
    )
    st.markdown(hero_html, unsafe_allow_html=True)

    btn_col1, btn_col2, _ = st.columns([1.2, 1.2, 4])
    with btn_col1:
        if st.button("Mulai Prediksi", use_container_width=True):
            st.session_state.menu_aktif = "Prediksi Keparahan"
            st.rerun()
    with btn_col2:
        if st.button("Lihat Peta", use_container_width=True):
            st.session_state.menu_aktif = "Peta Kecelakaan"
            st.rerun()

    st.markdown("### Ringkasan Statistik Data Tervalidasi")
    total_kasus = len(df_kendari)
    kasus_ringan = int((df_kendari['Accident_Severity'] == 'Minor').sum())
    kasus_fatal = int((df_kendari['Accident_Severity'] == 'Fatal').sum())

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(f'<div class="stat-card"><small style="color:#1579E6;font-weight:700;">TOTAL KECELAKAAN</small><h2 style="color:#0D3E7C;margin:4px 0;">{total_kasus}</h2><small style="color:#0A1F44;">Insiden unik tervalidasi</small></div>', unsafe_allow_html=True)
    c2.markdown(f'<div class="stat-card"><small style="color:#1579E6;font-weight:700;">KATEGORI RINGAN (LL)</small><h2 style="color:#0D3E7C;margin:4px 0;">{kasus_ringan}</h2><small style="color:#0A1F44;">Insiden luka ringan</small></div>', unsafe_allow_html=True)
    c3.markdown(f'<div class="stat-card"><small style="color:#1579E6;font-weight:700;">KATEGORI BERAT (MD)</small><h2 style="color:#0D3E7C;margin:4px 0;">{kasus_fatal}</h2><small style="color:#0A1F44;">Insiden fatal / meninggal</small></div>', unsafe_allow_html=True)
    c4.markdown('<div class="stat-card"><small style="color:#1579E6;font-weight:700;">PERIODE DATA</small><h2 style="color:#0D3E7C;margin:4px 0;">2023–2026</h2><small style="color:#0A1F44;">Jan 2023 s/d Mei 2026</small></div>', unsafe_allow_html=True)

    st.markdown("### Arsitektur Pilar Sistem")
    s1, s2, s3 = st.columns(3)
    s1.markdown('<div class="sys-card"><h4 style="color:#0D3E7C;">1. Machine Learning</h4><p style="color:#0A1F44;font-size:14px;">Membandingkan algoritma <b>Decision Tree</b> dan <b>Random Forest</b> untuk memprediksi kelas keparahan kecelakaan berdasarkan karakteristik waktu, lokasi, dan keterlibatan kendaraan.</p></div>', unsafe_allow_html=True)
    s2.markdown('<div class="sys-card"><h4 style="color:#0D3E7C;">2. Geographic Visualization</h4><p style="color:#0A1F44;font-size:14px;">Pemetaan spasial interaktif persebaran lokasi kecelakaan tervalidasi di wilayah perkotaan beserta identifikasi titik fasilitas kesehatan rujukan.</p></div>', unsafe_allow_html=True)
    s3.markdown('<div class="sys-card"><h4 style="color:#0D3E7C;">3. A* Pathfinding</h4><p style="color:#0A1F44;font-size:14px;">Penentuan rute respons darurat tercepat pada graf jaringan jalan menggunakan fungsi evaluasi <i>f(n) = g(n) + h(n)</i> yang terintegrasi dengan tingkat keparahan kecelakaan.</p></div>', unsafe_allow_html=True)

    st.markdown("### Relevansi Penelitian & Tujuan Pembangunan Berkelanjutan (SDGs)")
    st.info(
        "Penelitian ini mendukung pencapaian **SDG 3 (Kehidupan Sehat dan Sejahtera — Target 3.6)** untuk menekan "
        "fatalitas kecelakaan lalu lintas melalui percepatan respons darurat, serta **SDG 11 (Kota dan Permukiman "
        "yang Berkelanjutan — Target 11.2)** untuk mewujudkan sistem transportasi perkotaan yang aman dan tanggap darurat."
    )

if st.session_state.menu_aktif == "Beranda":
    render_beranda()
elif st.session_state.menu_aktif == "Ringkasan Dataset":
    render_ringkasan_dataset(df_kendari)
elif st.session_state.menu_aktif == "Eksplorasi Data":
    render_eksplorasi_data(df_kendari)
elif st.session_state.menu_aktif == "Prediksi Keparahan":
    render_prediksi_keparahan(dt_model, rf_model, feature_cols)
elif st.session_state.menu_aktif == "Evaluasi Model":
    render_evaluasi_model(rf_model, feature_cols)
elif st.session_state.menu_aktif == "Peta Kecelakaan":
    render_peta_kecelakaan(df_kendari)
elif st.session_state.menu_aktif == "Simulasi Jalur Darurat":
    render_simulasi_astar(G_kendari, node_pos_layanan)
elif st.session_state.menu_aktif == "Metodologi":
    render_metodologi()
elif st.session_state.menu_aktif == "Tentang Penelitian":
    render_tentang_penelitian()
