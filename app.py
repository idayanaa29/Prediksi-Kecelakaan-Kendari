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

st.set_page_config(page_title="Prediksi Kecelakaan & Jalur Darurat Kendari", page_icon="🚦", layout="wide")

css_style = (
    "<style>"
    "@import url('https://googleapis.com');"
    ".stApp { font-family: 'Inter', sans-serif; background-color: #E8E9E2; color: #141E2B; }"
    "h1, h2, h3, h4 { font-family: 'Space Grotesk', sans-serif !important; color: #141E2B !important; }"
    "section[data-testid='stSidebar'] { background: linear-gradient(180deg, #141E2B 0%, #26394D 100%) !important; }"
    "section[data-testid='stSidebar'] p, section[data-testid='stSidebar'] label, section[data-testid='stSidebar'] small, section[data-testid='stSidebar'] strong { color: #E8E9E2 !important; font-family: 'Inter', sans-serif !important; }"
    "section[data-testid='stSidebar'] h3 { color: #FFFFFF !important; font-family: 'Space Grotesk', sans-serif !important; }"
    ".hero-box { background-color: #FFFFFF; border-top: 6px solid #26394D; border-bottom: 2px solid #B2C1C5; padding: 26px; border-radius: 12px; margin-bottom: 20px; }"
    ".stat-card { background-color: #FFFFFF; padding: 18px; border-radius: 12px; border-left: 5px solid #405B72; border-top: 1px solid #B2C1C5; margin-bottom: 12px; }"
    ".sys-card { background-color: #FFFFFF; padding: 20px; border-radius: 12px; border-top: 4px solid #71899B; border: 1px solid #B2C1C5; height: 100%; }"
    "div.stButton > button, div.stFormSubmitButton > button { background-color: #26394D !important; color: #FFFFFF !important; border-radius: 8px !important; border: none !important; font-weight: 600 !important; }"
    "div.stButton > button:hover, div.stFormSubmitButton > button:hover { background-color: #405B72 !important; }"
    "</style>"
)

st.markdown(css_style, unsafe_allow_html=True)

@st.cache_resource
def init_system_resources():
    df_kdr = pd.read_csv('kendari_accidents_clean.csv')
    df_kdr['Time of Day'] = df_kdr['Hour'].apply(lambda h: 'Morning' if 6 <= h < 12 else ('Afternoon' if 12 <= h < 18 else ('Evening' if 18 <= h < 21 else 'Night')))
    df_kdr['Day of Week'] = pd.to_datetime(df_kdr['Tanggal'], errors='coerce').dt.day_name().fillna('Monday')
    kec_urban = ['KADIA', 'MANDONGA', 'WUA-WUA', 'KAMBU', 'BARUGA', 'POASIA', 'KENDARI', 'KENDARI BARAT', 'ABELI', 'PUUWATU', 'NAMBO']
    df_kdr['Urban/Rural'] = df_kdr['Kecamatan'].apply(lambda x: 'Urban' if any(u in str(x).upper() for u in kec_urban) else 'Rural')
    df_kdr['Road Type'] = df_kdr['Kecamatan'].apply(lambda x: 'Highway' if any(r in str(x).upper() for r in ['RANOMEETO', 'KONDA', 'WOLASI']) else 'Main Road')
    df_kdr['Number of Vehicles Involved'] = df_kdr['Collision_Type'].apply(lambda t: 1 if t == 'Single-vehicle' else (3 if t == 'Multi-vehicle' else 2))
    df_kdr['Pedestrians Involved'] = df_kdr['Collision_Type'].apply(lambda t: 1 if t == 'Pedestrian' else 0)
    df_kdr['Label_Keparahan'] = df_kdr['Accident_Severity'].map({'Minor': 'Ringan', 'Serious': 'Sedang', 'Fatal': 'Berat'}).fillna('Ringan')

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

menu_list = ["Beranda", "Ringkasan Dataset", "Eksplorasi Data", "Prediksi Keparahan", "Evaluasi Model", "Peta Kecelakaan", "Simulasi Jalur Darurat", "Metodologi", "Tentang Penelitian"]

with st.sidebar:
    st.markdown("### 🚦 PREDIKSI & RUTE DARURAT")
    st.markdown("<p style='font-size:13px; color:#B2C1C5 !important; line-height:1.5;'>Sistem Prediksi Keparahan Kecelakaan & Penentuan Jalur Respons Darurat Kota Kendari</p>", unsafe_allow_html=True)
    st.markdown("---")
    st.session_state.menu_aktif = st.radio("NAVIGASI UTAMA", menu_list, index=menu_list.index(st.session_state.menu_aktif))
    st.markdown("---")
    st.markdown("<p style='font-size:14px; font-weight:700; color:#FFFFFF !important; margin-bottom:4px;'>Metode Inti Sistem :</p>", unsafe_allow_html=True)
    st.markdown("<p style='font-size:13px; line-height:1.6; color:#E8E9E2 !important;'>Sistem ini mengintegrasikan klasifikasi tingkat keparahan kecelakaan menggunakan algoritma Decision Tree dan Random Forest dengan pencarian jalur respons darurat tercepat pada jaringan jalan Kota Kendari menggunakan algoritma A* berbasis jarak heuristik Haversine.</p>", unsafe_allow_html=True)


def render_beranda():
    st.markdown('<div class="hero-box"><h2 style="color:#141E2B; margin-bottom:8px;">SISTEM PREDIKSI KEJADIAN KECELAKAAN LALU LINTAS KOTA KENDARI</h2><p style="color:#405B72; font-size:15px; margin:0;">Klasifikasi tingkat keparahan kecelakaan menggunakan <b>Decision Tree</b> dan <b>Random Forest</b> serta simulasi penentuan jalur respons darurat tercepat menuju fasilitas kesehatan menggunakan <b>Algoritma A*</b>.</p></div>', unsafe_allow_html=True)

    b1, b2, _ = st.columns([1.2, 1.2, 4])
    if b1.button("Mulai Prediksi", use_container_width=True):
        st.session_state.menu_aktif = "Prediksi Keparahan"
        st.rerun()
    if b2.button("Lihat Peta", use_container_width=True):
        st.session_state.menu_aktif = "Peta Kecelakaan"
        st.rerun()

    st.markdown("### Ringkasan Statistik Data Tervalidasi")
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(f'<div class="stat-card"><small style="color:#405B72;font-weight:700;">TOTAL KECELAKAAN</small><h2 style="color:#141E2B;margin:4px 0;">{len(df_kendari)}</h2><small style="color:#71899B;">Insiden unik tervalidasi</small></div>', unsafe_allow_html=True)
    c2.markdown(f'<div class="stat-card"><small style="color:#405B72;font-weight:700;">KATEGORI RINGAN (LL)</small><h2 style="color:#141E2B;margin:4px 0;">{int((df_kendari["Accident_Severity"]=="Minor").sum())}</h2><small style="color:#71899B;">Insiden luka ringan</small></div>', unsafe_allow_html=True)
    c3.markdown(f'<div class="stat-card"><small style="color:#405B72;font-weight:700;">KATEGORI BERAT (MD)</small><h2 style="color:#141E2B;margin:4px 0;">{int((df_kendari["Accident_Severity"]=="Fatal").sum())}</h2><small style="color:#71899B;">Insiden fatal / meninggal</small></div>', unsafe_allow_html=True)
    c4.markdown('<div class="stat-card"><small style="color:#405B72;font-weight:700;">PERIODE DATA</small><h2 style="color:#141E2B;margin:4px 0;">2023–2026</h2><small style="color:#71899B;">Jan 2023 s/d Mei 2026</small></div>', unsafe_allow_html=True)

    st.markdown("### Arsitektur Pilar Sistem")
    s1, s2, s3 = st.columns(3)
    s1.markdown('<div class="sys-card"><h4 style="color:#141E2B;">1. Machine Learning</h4><p style="color:#26394D;font-size:14px;">Membandingkan algoritma <b>Decision Tree</b> dan <b>Random Forest</b> untuk memprediksi kelas keparahan kecelakaan berdasarkan karakteristik waktu, lokasi, dan keterlibatan kendaraan.</p></div>', unsafe_allow_html=True)
    s2.markdown('<div class="sys-card"><h4 style="color:#141E2B;">2. Geographic Visualization</h4><p style="color:#26394D;font-size:14px;">Pemetaan spasial interaktif persebaran lokasi kecelakaan tervalidasi di wilayah Kota Kendari beserta identifikasi titik fasilitas kesehatan rujukan.</p></div>', unsafe_allow_html=True)
    s3.markdown('<div class="sys-card"><h4 style="color:#141E2B;">3. A* Pathfinding</h4><p style="color:#26394D;font-size:14px;">Penentuan rute respons darurat tercepat pada graf jaringan jalan Kota Kendari menggunakan fungsi evaluasi <i>f(n) = g(n) + h(n)</i> yang terintegrasi dengan tingkat keparahan kecelakaan.</p></div>', unsafe_allow_html=True)

    st.markdown("### Relevansi Penelitian & Tujuan Pembangunan Berkelanjutan (SDGs)")
    st.info("Penelitian ini mendukung pencapaian **SDG 3 (Kehidupan Sehat dan Sejahtera — Target 3.6)** untuk menekan fatalitas kecelakaan lalu lintas melalui percepatan respons darurat, serta **SDG 11 (Kota dan Permukiman yang Berkelanjutan — Target 11.2)** untuk mewujudkan sistem transportasi perkotaan yang aman dan tanggap darurat di Kota Kendari.")

halaman_map = {
    "Beranda": lambda: render_beranda(),
    "Ringkasan Dataset": lambda: render_ringkasan_dataset(df_kendari),
    "Eksplorasi Data": lambda: render_eksplorasi_data(df_kendari),
    "Prediksi Keparahan": lambda: render_prediksi_keparahan(dt_model, rf_model, feature_cols),
    "Evaluasi Model": lambda: render_evaluasi_model(),
    "Peta Kecelakaan": lambda: render_peta_kecelakaan(df_kendari),
    "Simulasi Jalur Darurat": lambda: render_simulasi_astar(G_kendari, node_pos_layanan),
    "Metodologi": lambda: render_metodologi(),
    "Tentang Penelitian": lambda: render_tentang_penelitian()
}
halaman_map[st.session_state.menu_aktif]()
