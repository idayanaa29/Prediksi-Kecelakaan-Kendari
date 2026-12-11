import streamlit as st
import pandas as pd
import numpy as np
import osmnx as ox
import networkx as nx
import folium
from streamlit_folium import st_folium
from math import radians, sin, cos, sqrt, atan2
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(
    page_title="Sistem Prediksi Kecelakaan & Rute Darurat Kendari",
    page_icon="🚑",
    layout="wide"
)

@st.cache_resource
def load_and_train_assets():
    df_kdr = pd.read_csv('kendari_accidents_clean.csv')
    
    def map_time_of_day(hour):
        if 6 <= hour < 12: return 'Morning'
        elif 12 <= hour < 18: return 'Afternoon'
        elif 18 <= hour < 21: return 'Evening'
        else: return 'Night'
    df_kdr['Time of Day'] = df_kdr['Hour'].apply(map_time_of_day)
    df_kdr['Day of Week'] = pd.to_datetime(df_kdr['Tanggal'], errors='coerce').dt.day_name().fillna('Monday')
    
    kec_urban = ['KADIA', 'MANDONGA', 'WUA-WUA', 'KAMBU', 'BARUGA', 'POASIA', 'KENDARI', 'KENDARI BARAT', 'ABELI', 'PUUWATU', 'NAMBO']
    df_kdr['Urban/Rural'] = df_kdr['Kecamatan'].apply(
        lambda x: 'Urban' if any(u in str(x).upper() for u in kec_urban) else 'Rural'
    )
    df_kdr['Road Type'] = df_kdr['Kecamatan'].apply(
        lambda x: 'Highway' if any(r in str(x).upper() for r in ['RANOMEETO', 'KONDA', 'WOLASI']) else 'Main Road'
    )
    df_kdr['Number of Vehicles Involved'] = df_kdr['Collision_Type'].apply(
        lambda t: 1 if t == 'Single-vehicle' else (3 if t == 'Multi-vehicle' else 2)
    )
    df_kdr['Pedestrians Involved'] = df_kdr['Collision_Type'].apply(
        lambda t: 1 if t == 'Pedestrian' else 0
    )

    fitur_terpilih = [
        'Time of Day', 'Day of Week', 'Urban/Rural',
        'Road Type', 'Number of Vehicles Involved', 'Pedestrians Involved'
    ]
    map_label_target = {'Minor': 'Minor', 'Serious': 'Moderate', 'Fatal': 'Severe'}
    y_train = df_kdr['Accident_Severity'].map(map_label_target).fillna('Minor')
    X_train_enc = pd.get_dummies(df_kdr[fitur_terpilih], drop_first=False)

    best_dt = DecisionTreeClassifier(max_depth=10, min_samples_split=10, class_weight='balanced', random_state=42)
    best_rf = RandomForestClassifier(n_estimators=50, max_depth=8, min_samples_split=10, class_weight='balanced', random_state=42)
    best_dt.fit(X_train_enc, y_train)
    best_rf.fit(X_train_enc, y_train)

    G = ox.load_graphml('graf_jalan_kendari.graphml')

    pos_layanan_kendari = {
        'RSUD Bahteramas (Baruga)': (-4.0309, 122.4952),
        'RSUD Kota Kendari (Kadia)': (-3.9926, 122.5126),
        'RS Bhayangkara Kendari (Mandonga)': (-3.9781, 122.5173),
        'RS Santa Anna (Kendari Barat)': (-3.9678, 122.5484),
        'RS Hermina Kendari (Wua-Wua)': (-3.9981, 122.5028)
    }
    node_pos_layanan = {}
    for nama_pos, (lat, lon) in pos_layanan_kendari.items():
        node_id = ox.distance.nearest_nodes(G, X=lon, Y=lat)
        node_pos_layanan[nama_pos] = {'node_id': node_id, 'lat': lat, 'lon': lon}

    return best_dt, best_rf, X_train_enc.columns.tolist(), node_pos_layanan, G

best_dt, best_rf, feature_cols, node_pos_layanan, G_kendari = load_and_train_assets()

def heuristik_haversine(u, v):
    lat1, lon1 = float(G_kendari.nodes[u]['y']), float(G_kendari.nodes[u]['x'])
    lat2, lon2 = float(G_kendari.nodes[v]['y']), float(G_kendari.nodes[v]['x'])
    R = 6371000.0
    phi1, phi2 = radians(lat1), radians(lat2)
    dphi = radians(lat2 - lat1)
    dlambda = radians(lon2 - lon1)
    a = sin(dphi / 2)**2 + cos(phi1) * cos(phi2) * sin(dlambda / 2)**2
    jarak_meter = 2 * R * atan2(sqrt(a), sqrt(1 - a))
    return jarak_meter / 22.2

def hitung_rute_ke_rs_astar(lat_kejadian, lon_kejadian, prediksi_keparahan):
    start_node = ox.distance.nearest_nodes(G_kendari, X=lon_kejadian, Y=lat_kejadian)
    
    if prediksi_keparahan == 'Severe':
        faktor_penalti = 0.65
        kandidat_rs = {k: v for k, v in node_pos_layanan.items() if 'RSUD' in k or 'Bhayangkara' in k}
    elif prediksi_keparahan == 'Moderate':
        faktor_penalti = 0.85
        kandidat_rs = node_pos_layanan
    else:
        faktor_penalti = 1.00
        kandidat_rs = node_pos_layanan

    def fungsi_biaya_edge(u, v, edge_attr):
        waktu_dasar = min(float(d.get('travel_time', 10.0)) for d in edge_attr.values())
        return waktu_dasar * faktor_penalti

    rute_terbaik = None
    biaya_terkecil = float('inf')
    rs_terpilih = None

    for nama_rs, info_rs in kandidat_rs.items():
        goal_node = int(info_rs['node_id'])
        try:
            jalur = nx.astar_path(
                G_kendari, source=start_node, target=goal_node,
                heuristic=heuristik_haversine, weight=fungsi_biaya_edge
            )
            total_biaya = nx.astar_path_length(
                G_kendari, source=start_node, target=goal_node,
                heuristic=heuristik_haversine, weight=fungsi_biaya_edge
            )
            if total_biaya < biaya_terkecil:
                biaya_terkecil = total_biaya
                rute_terbaik = jalur
                rs_terpilih = nama_rs
        except nx.NetworkXNoPath:
            continue

    total_jarak_km = 0.0
    if rute_terbaik and len(rute_terbaik) > 1:
        for u, v in zip(rute_terbaik[:-1], rute_terbaik[1:]):
            edge_data = G_kendari.get_edge_data(u, v)
            total_jarak_km += min(float(d.get('length', 0.0)) for d in edge_data.values()) / 1000.0

    return {
        'rs_tujuan': rs_terpilih,
        'rute_nodes': rute_terbaik,
        'jarak_km': round(total_jarak_km, 2),
        'estimasi_menit': round(biaya_terkecil / 60.0, 2),
        'faktor_penalti': faktor_penalti
    }

st.title("🚑 Sistem Prediksi Keparahan Kecelakaan & Rute Darurat Kota Kendari")
st.markdown("Implementasi **Decision Tree, Random Forest, dan Algoritma A-Star ($A^*$)** untuk Penentuan Prioritas & Jalur Respons Darurat Menuju Rumah Sakit Rujukan.")

tab1, tab2, tab3 = st.tabs([
    "🗺️ Simulasi Prediksi & Peta Rute A*",
    "📊 Evaluasi Performa Model ML",
    "📘 Ringkasan Metodologi & Arsitektur Sistem"
])

with tab1:
    lokasi_referensi = {
        "Klik Langsung di Peta / Input Koordinat Manual": (None, None),
        "Simpang Bundaran Tank Anduonohu (Poasia)": (-4.0084, 122.5482),
        "Simpang Kampus Baru UHO / Jl. H.E.A. Mokodompit (Kambu)": (-4.0068, 122.5226),
        "Simpang Jl. MT Haryono / Pasar Baru (Wua-Wua)": (-3.9942, 122.5076),
        "Simpang Jl. Ahmad Yani / Wuawua (Kadia)": (-3.9875, 122.5112),
        "Simpang Jl. Sam Ratulangi / Mandonga": (-3.9742, 122.5158),
        "Jl. Poros Bandara Haluoleo (Ranomeeto)": (-4.0725, 122.4410),
        "Jl. By Pass / Teluk Kendari (Kendari Barat)": (-3.9685, 122.5420)
    }

    if 'lat_aktif' not in st.session_state:
        st.session_state.lat_aktif = -4.0084
        st.session_state.lon_aktif = 122.5482

    col_input, col_hasil = st.columns([1, 1.35], gap="large")

    with col_input:
        st.subheader("1. Titik Lokasi Kejadian")
        preset_pilihan = st.selectbox("Pilih Area Referensi Kota Kendari:", list(lokasi_referensi.keys()))
        if preset_pilihan != "Klik Langsung di Peta / Input Koordinat Manual":
            st.session_state.lat_aktif, st.session_state.lon_aktif = lokasi_referensi[preset_pilihan]

        c_lat, c_lon = st.columns(2)
        with c_lat:
            lat_input = st.number_input("Latitude (Lintang)", value=float(st.session_state.lat_aktif), format="%.5f")
        with c_lon:
            lon_input = st.number_input("Longitude (Bujur)", value=float(st.session_state.lon_aktif), format="%.5f")
        st.caption("Tips: Klik titik mana saja secara langsung di atas peta sebelah kanan untuk memindahkan pin lokasi kejadian.")

        st.subheader("2. Parameter Kondisi Kecelakaan")
        waktu_id = st.selectbox("Waktu Kejadian:", [
            "Pagi (06:00 - 11:59)", "Siang (12:00 - 17:59)",
            "Sore / Petang (18:00 - 20:59)", "Malam / Dini Hari (21:00 - 05:59)"
        ], index=3)
        hari_id = st.selectbox("Hari Kejadian:", ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"], index=5)
        tipe_jalan_id = st.selectbox("Tipe Jalan:", [
            "Jalan Lingkungan / Lorong", "Jalan Utama Kota (Arteri)", "Jalan Poros / By Pass"
        ], index=1)
        jml_kendaraan = st.slider("Jumlah Kendaraan Terlibat:", min_value=1, max_value=5, value=2)
        pejalan_kaki_id = st.radio("Melibatkan Pejalan Kaki?", ["Tidak", "Ya (Melibatkan Pejalan Kaki)"], horizontal=True)

    map_waktu = {"Pagi (06:00 - 11:59)": "Morning", "Siang (12:00 - 17:59)": "Afternoon", "Sore / Petang (18:00 - 20:59)": "Evening", "Malam / Dini Hari (21:00 - 05:59)": "Night"}
    map_hari = {"Senin": "Monday", "Selasa": "Tuesday", "Rabu": "Wednesday", "Kamis": "Thursday", "Jumat": "Friday", "Sabtu": "Saturday", "Minggu": "Sunday"}
    map_jalan = {"Jalan Lingkungan / Lorong": "Street", "Jalan Utama Kota (Arteri)": "Main Road", "Jalan Poros / By Pass": "Highway"}
    kawasan_auto = "Rural" if (lat_input < -4.045 or lon_input < 122.465) else "Urban"
    ped_val = 1 if pejalan_kaki_id == "Ya (Melibatkan Pejalan Kaki)" else 0

    input_df = pd.DataFrame([{
        'Time of Day': map_waktu[waktu_id],
        'Day of Week': map_hari[hari_id],
        'Urban/Rural': kawasan_auto,
        'Road Type': map_jalan[tipe_jalan_id],
        'Number of Vehicles Involved': int(jml_kendaraan),
        'Pedestrians Involved': ped_val
    }])
    input_enc = pd.get_dummies(input_df).reindex(columns=feature_cols, fill_value=0)

    pred_dt = best_dt.predict(input_enc)[0]
    pred_rf = best_rf.predict(input_enc)[0]
    hasil_rute = hitung_rute_ke_rs_astar(lat_input, lon_input, pred_rf)

    label_indo = {
        'Minor': 'RINGAN (Minor)',
        'Moderate': 'SEDANG (Moderate)',
        'Severe': 'BERAT / FATAL (Severe)'
    }

    with col_hasil:
        st.subheader("3. Hasil Klasifikasi & Navigasi Darurat")
        m1, m2 = st.columns(2)
