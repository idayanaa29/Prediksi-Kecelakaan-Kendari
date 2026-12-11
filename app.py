import streamlit as st
import pandas as pd
import numpy as np
import osmnx as ox
import networkx as nx
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# ==============================================================================
# 1. KONFIGURASI HALAMAN & TEMA HYBRID NAVY - TEAL - WHITE
# ==============================================================================
st.set_page_config(
    page_title="Sistem Prediksi Kecelakaan & Jalur Darurat - Kota Kendari",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
/* Latar Utama Putih Keabu-abuan */
.stApp { background-color: #F4F6F9; color: #0F172A; }

/* Sidebar Navy Gelap */
section[data-testid="stSidebar"] { background-color: #0B1F3A !important; }
section[data-testid="stSidebar"] * { color: #F8FAFC !important; }
section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] label {
    padding: 8px 12px;
    border-radius: 8px;
    margin-bottom: 4px;
    transition: all 0.2s;
}
section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] label:hover {
    background-color: #16325B;
}

/* Hero Banner Navy - Teal */
.hero-box {
    background: linear-gradient(135deg, #0B1F3A 0%, #133B5C 70%, #0D9488 100%);
    padding: 32px 28px;
    border-radius: 14px;
    color: #FFFFFF;
    margin-bottom: 22px;
    box-shadow: 0 4px 12px rgba(11, 31, 58, 0.15);
}
.hero-title { font-size: 26px; font-weight: 800; margin-bottom: 8px; color: #FFFFFF !important; }
.hero-sub { font-size: 15px; color: #E2E8F0; line-height: 1.5; }

/* Kartu Statistik & Informasi Putih dengan Aksen Teal */
.stat-card {
    background-color: #FFFFFF;
    padding: 18px 20px;
    border-radius: 12px;
    border-left: 5px solid #0D9488;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.06);
    margin-bottom: 12px;
}
.stat-label { font-size: 13px; color: #475569; font-weight: 600; text-transform: uppercase; }
.stat-value { font-size: 26px; color: #0B1F3A; font-weight: 800; margin-top: 4px; }
.stat-desc { font-size: 12px; color: #64748B; margin-top: 2px; }

/* Kartu Sistem 3 Kolom */
.sys-card {
    background-color: #FFFFFF;
    padding: 20px;
    border-radius: 12px;
    border-top: 4px solid #0D9488;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.06);
    height: 100%;
}
.sys-card h4 { color: #0B1F3A !important; margin-bottom: 8px; font-weight: 700; }
.sys-card p { color: #334155; font-size: 14px; line-height: 1.5; }

/* Tombol Utama Teal */
div.stButton > button {
    background-color: #0D9488 !important;
    color: #FFFFFF !important;
    border-radius: 8px !important;
    border: none !important;
    font-weight: 600 !important;
    padding: 8px 18px !important;
}
div.stButton > button:hover { background-color: #0F766E !important; }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# 2. PEMUATAN DATASET TERVALIDASI, MODEL ML & GRAF JALAN KENDARI (CACHE)
# ==============================================================================
@st.cache_resource
def init_system_resources():
    df_kdr = pd.read_csv('kendari_accidents_clean.csv')
    
    # Penyelarasan fitur sesuai skema pelatihan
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

# ==============================================================================
# 3. NAVIGASI SIDEBAR NAVY GELAP (9 MENU SESUAI RANCANGAN DESAIN)
# ==============================================================================
if 'menu_aktif' not in st.session_state:
    st.session_state.menu_aktif = "1. Beranda"

menu_list = [
    "1. Beranda",
    "2. Ringkasan Dataset",
    "3. Eksplorasi Data",
    "4. Prediksi Keparahan",
    "5. Evaluasi Model",
    "6. Peta Kecelakaan",
    "7. Simulasi Jalur Darurat",
    "8. Metodologi",
    "9. Tentang Penelitian"
]

with st.sidebar:
    st.markdown("### 🚦 SAFE-ROUTE KENDARI")
    st.caption("Sistem Prediksi Keparahan Kecelakaan & Penentuan Jalur Respons Darurat Kota Kendari")
    st.markdown("---")
    
    pilihan_menu = st.radio(
        "NAVIGASI UTAMA",
        menu_list,
        index=menu_list.index(st.session_state.menu_aktif)
    )
    st.session_state.menu_aktif = pilihan_menu
    
    st.markdown("---")
    st.markdown("**Metode Inti Sistem:**")
    st.caption("• Klasifikasi: Decision Tree & Random Forest")
    st.caption("• Pathfinding: Algoritma A* (Haversine)")
    st.caption("• Wilayah Studi: Kota Kendari, Sultra")

# ==============================================================================
# 4. HALAMAN 1: BERANDA (HERO SECTION, 4 KARTU STATISTIK, 3 KARTU SISTEM & SDGs)
# ==============================================================================
if st.session_state.menu_aktif == "1. Beranda":
    st.markdown("""
    <div class="hero-box">
        <div class="hero-title">SISTEM PREDIKSI KEJADIAN KECELAKAAN LALU LINTAS KOTA KENDARI</div>
        <div class="hero-sub">
            Klasifikasi tingkat keparahan kecelakaan menggunakan <b>Decision Tree</b> dan <b>Random Forest</b> 
            serta simulasi penentuan jalur respons darurat tercepat menuju fasilitas kesehatan menggunakan <b>Algoritma A*</b>.
        </div>
    </div>
    """, unsafe_allow_html=True)

    btn_col1, btn_col2, _ = st.columns([1.2, 1.2, 4])
    with btn_col1:
        if st.button("🔍 Mulai Prediksi", use_container_width=True):
            st.session_state.menu_aktif = "4. Prediksi Keparahan"
            st.rerun()
    with btn_col2:
        if st.button("🗺️ Lihat Peta", use_container_width=True):
            st.session_state.menu_aktif = "6. Peta Kecelakaan"
            st.rerun()

    st.markdown("### Ringkasan Statistik Data Tervalidasi")
    total_kasus = len(df_kendari)
    kasus_ringan = int((df_kendari['Accident_Severity'] == 'Minor').sum())
    kasus_fatal = int((df_kendari['Accident_Severity'] == 'Fatal').sum())

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f'<div class="stat-card"><div class="stat-label">Total Kecelakaan</div><div class="stat-value">{total_kasus}</div><div class="stat-desc">Insiden unik tervalidasi</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="stat-card"><div class="stat-label">Kategori Ringan (LL)</div><div class="stat-value">{kasus_ringan}</div><div class="stat-desc">Insiden luka ringan</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="stat-card"><div class="stat-label">Kategori Berat (MD)</div><div class="stat-value">{kasus_fatal}</div><div class="stat-desc">Insiden fatal / meninggal</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown('<div class="stat-card"><div class="stat-label">Periode Data</div><div class="stat-value">2023–2026</div><div class="stat-desc">Jan 2023 s/d Mei 2026</div></div>', unsafe_allow_html=True)

    st.markdown("### Arsitektur Pilar Sistem")
    s1, s2, s3 = st.columns(3)
    with s1:
        st.markdown("""
        <div class="sys-card">
            <h4>1. Machine Learning</h4>
            <p>Membandingkan algoritma <b>Decision Tree</b> dan <b>Random Forest</b> untuk memprediksi kelas keparahan kecelakaan (Ringan, Sedang, Berat) berdasarkan karakteristik waktu, lokasi, dan keterlibatan kendaraan.</p>
        </div>
        """, unsafe_allow_html=True)
    with s2:
        st.markdown("""
        <div class="sys-card">
            <h4>2. Geographic Visualization</h4>
