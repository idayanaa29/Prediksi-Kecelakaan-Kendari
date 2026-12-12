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
    page_title="Sistem Prediksi Keparahan Kecelakaan & Rute Darurat - Kota Kendari",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)

css_style = (
    "<style>"
    "@import url('https://googleapis.com');"
    "html, body, [class*='css'], .stApp { font-family: 'Inter', sans-serif !important; background-color: #DCE3EF; color: #111522; }"
    "h1, h2, h3, h4 { font-family: 'Space Grotesk', sans-serif !important; color: #1E263B !important; letter-spacing: -0.02em; }"
    "section[data-testid='stSidebar'] { background: linear-gradient(180deg, #111522 0%, #1E263B 100%) !important; }"
    "section[data-testid='stSidebar'] * { color: #DCE3EF !important; font-family: 'Inter', sans-serif !important; }"
    "section[data-testid='stSidebar'] h3 { font-family: 'Space Grotesk', sans-serif !important; color: #FFFFFF !important; }"
    ".hero-box { background-color: #FFFFFF; border-top: 6px solid #1E263B; border-bottom: 2px solid #9BA9C4; padding: 28px; border-radius: 12px; margin-bottom: 20px; box-shadow: 0 4px 12px rgba(17,21,34,0.08); }"
    ".stat-card { background-color: #FFFFFF; padding: 18px; border-radius: 12px; border-left: 5px solid #303D59; border-top: 1px solid #9BA9C4; box-shadow: 0 2px 6px rgba(17,21,34,0.06); margin-bottom: 12px; }"
    ".sys-card { background-color: #FFFFFF; padding: 20px; border-radius: 12px; border-top: 4px solid #536684; border-left: 1px solid #9BA9C4; border-right: 1px solid #9BA9C4; border-bottom: 1px solid #9BA9C4; box-shadow: 0 2px 6px rgba(17,21,34,0.06); height: 100%; }"
    "div.stButton > button, div.stFormSubmitButton > button { background-color: #303D59 !important; color: #FFFFFF !important; font-family: 'Space Grotesk', sans-serif !important; border-radius: 8px !important; border: none !important; font-weight: 600 !important; }"
    "div.stButton > button:hover, div.stFormSubmitButton > button:hover { background-color: #536684 !important; }"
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
    st.markdown("### 🚦 PREDIKSI & RUTE DARURAT")
    st.caption("Sistem Prediksi Keparahan Kecelakaan & Penentuan Jalur Respons Darurat Kota Kendari")
    st.markdown("---")
    pilihan_menu = st.radio("NAVIGASI UTAMA", menu_list, index=menu_list.index(st.session_state.menu_aktif))
    st.session_state.menu_aktif = pilihan_menu
    st.markdown("---")
    st.markdown("**Metode Inti Sistem :**")
    st.markdown(
        "<p style='font-size:13px; line-height:1.6; color:#9BA9C4 !important; margin-top:4px;'>"
        "Sistem ini mengintegrasikan klasifikasi tingkat keparahan kecelakaan menggunakan algoritma "
        "Decision Tree dan Random Forest dengan pencarian jalur respons darurat tercepat pada jaringan "
        "jalan Kota Kendari menggunakan algoritma A* berbasis jarak heuristik Haversine."
        "</p>",
        unsafe_allow_html=True
    )

if st.session_state.menu_aktif == "Beranda":
    hero_html = (
        '<div class="hero-box">'
        '<h2 style="color:#1E263B; margin-bottom:8px;">SISTEM PREDIKSI KEJADIAN KECELAKAAN LALU LINTAS KOTA KENDARI</h2>'
        '<p style="color:#536684; font-size:15px; margin:0;">Klasifikasi tingkat keparahan kecelakaan menggunakan <b>Decision Tree</b> dan <b>Random Forest</b> serta simulasi penentuan jalur respons darurat tercepat menuju fasilitas kesehatan menggunakan <b>Algoritma A*</b>.</p>'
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
    c1.markdown(f'<div class="stat-card"><small style="color:#536684;font-weight:700;">TOTAL KECELAKAAN</small><h2 style="color:#1E263B;margin:4px 0;">{total_kasus}</h2><small style="color:#536684;">Insiden unik tervalidasi</small></div>', unsafe_allow_html=True)
    c2.markdown(f'<div class="stat-card"><small style="color:#536684;font-weight:700;">KATEGORI RINGAN (LL)</small><h2 style="color:#1E263B;margin:4px 0;">{kasus_ringan}</h2><small style="color:#536684;">Insiden luka ringan</small></div>', unsafe_allow_html=True)
    c3.markdown(f'<div class="stat-card"><small style="color:#536684;font-weight:700;">KATEGORI BERAT (MD)</small><h2 style="color:#1E263B;margin:4px 0;">{kasus_fatal}</h2><small style="color:#536684;">Insiden fatal / meninggal</small></div>', unsafe_allow_html=True)
    c4.markdown('<div class="stat-card"><small style="color:#536684;font-weight:700;">PERIODE DATA</small><h2 style="color:#1E263B;margin:4px 0;">2023–2026</h2><small style="color:#536684;">Jan 2023 s/d Mei 2026</small></div>', unsafe_allow_html=True)

    st.markdown("### Arsitektur Pilar Sistem")
    s1, s2, s3 = st.columns(3)
    s1.markdown('<div class="sys-card"><h4 style="color:#1E263B;">1. Machine Learning</h4><p style="color:#303D59;font-size:14px;">Membandingkan algoritma <b>Decision Tree</b> dan <b>Random Forest</b> untuk memprediksi kelas keparahan kecelakaan (Ringan, Sedang, Berat) berdasarkan karakteristik waktu, lokasi, dan keterlibatan kendaraan.</p></div>', unsafe_allow_html=True)
    s2.markdown('<div class="sys-card"><h4 style="color:#1E263B;">2. Geographic Visualization</h4><p style="color:#303D59;font-size:14px;">Pemetaan spasial interaktif persebaran lokasi kecelakaan tervalidasi di wilayah Kota Kendari beserta identifikasi titik fasilitas kesehatan rujukan.</p></div>', unsafe_allow_html=True)
    s3.markdown('<div class="sys-card"><h4 style="color:#1E263B;">3. A* Pathfinding</h4><p style="color:#303D59;font-size:14px;">Penentuan rute respons darurat tercepat pada graf jaringan jalan Kota Kendari menggunakan fungsi evaluasi <i>f(n) = g(n) + h(n)</i> yang terintegrasi dengan tingkat keparahan kecelakaan.</p></div>', unsafe_allow_html=True)

    st.markdown("### Relevansi Penelitian & Tujuan Pembangunan Berkelanjutan (SDGs)")
