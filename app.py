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

st.set_page_config(page_title="Sistem Prediksi Kecelakaan & Rute Darurat Kendari", page_icon="🚑", layout="wide")

st.markdown("""
    <style>
    .stApp { background-color: #FFFFFF; color: #102A43; }
    h1, h2, h3 { color: #0F2C59 !important; }
    div[data-testid="stMetricValue"] { color: #0F2C59 !important; font-weight: bold; }
    .stTabs [aria-selected="true"] { background-color: #0F2C59 !important; color: #FFFFFF !important; border-radius: 6px 6px 0px 0px; }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_and_train_assets():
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

    fitur = ['Time of Day', 'Day of Week', 'Urban/Rural', 'Road Type', 'Number of Vehicles Involved', 'Pedestrians Involved']
    y_train = df_kdr['Accident_Severity'].map({'Minor': 'Minor', 'Serious': 'Moderate', 'Fatal': 'Severe'}).fillna('Minor')
    X_train_enc = pd.get_dummies(df_kdr[fitur], drop_first=False)

    best_dt = DecisionTreeClassifier(max_depth=10, min_samples_split=10, class_weight='balanced', random_state=42).fit(X_train_enc, y_train)
    best_rf = RandomForestClassifier(n_estimators=50, max_depth=8, min_samples_split=10, class_weight='balanced', random_state=42).fit(X_train_enc, y_train)

    G = ox.load_graphml('graf_jalan_kendari.graphml')
    pos_rs = {
        'RSUD Bahteramas (Baruga)': (-4.0309, 122.4952),
        'RSUD Kota Kendari (Kadia)': (-3.9926, 122.5126),
        'RS Bhayangkara Kendari (Mandonga)': (-3.9781, 122.5173),
        'RS Santa Anna (Kendari Barat)': (-3.9678, 122.5484),
        'RS Hermina Kendari (Wua-Wua)': (-3.9981, 122.5028)
    }
    node_pos = {k: {'node_id': ox.distance.nearest_nodes(G, X=lon, Y=lat), 'lat': lat, 'lon': lon} for k, (lat, lon) in pos_rs.items()}
    return best_dt, best_rf, X_train_enc.columns.tolist(), node_pos, G

best_dt, best_rf, feature_cols, node_pos_layanan, G_kendari = load_and_train_assets()

def heuristik_haversine(u, v):
    lat1, lon1 = float(G_kendari.nodes[u]['y']), float(G_kendari.nodes[u]['x'])
    lat2, lon2 = float(G_kendari.nodes[v]['y']), float(G_kendari.nodes[v]['x'])
    R = 6371000.0
    phi1, phi2 = radians(lat1), radians(lat2)
    a = sin(radians(lat2 - lat1)/2)**2 + cos(phi1)*cos(phi2)*sin(radians(lon2 - lon1)/2)**2
    return (2 * R * atan2(sqrt(a), sqrt(1 - a))) / 22.2

def hitung_rute_astar(lat_k, lon_k, sev):
    start_node = ox.distance.nearest_nodes(G_kendari, X=lon_k, Y=lat_k)
    penalti = 0.65 if sev == 'Severe' else (0.85 if sev == 'Moderate' else 1.00)
    kandidat = {k: v for k, v in node_pos_layanan.items() if 'RSUD' in k or 'Bhayangkara' in k} if sev == 'Severe' else node_pos_layanan
    def biaya_edge(u, v, attr):
        return min(float(d.get('travel_time', 10.0)) for d in attr.values()) * penalti

    rute_best, biaya_min, rs_best = None, float('inf'), None
    for nama_rs, info in kandidat.items():
        try:
            jalur = nx.astar_path(G_kendari, start_node, int(info['node_id']), heuristic=heuristik_haversine, weight=biaya_edge)
            biaya = nx.astar_path_length(G_kendari, start_node, int(info['node_id']), heuristic=heuristik_haversine, weight=biaya_edge)
            if biaya < biaya_min:
                biaya_min, rute_best, rs_best = biaya, jalur, nama_rs
        except nx.NetworkXNoPath:
            continue

    jarak_km = sum(min(float(d.get('length', 0.0)) for d in G_kendari.get_edge_data(u, v).values()) for u, v in zip(rute_best[:-1], rute_best[1:])) / 1000.0 if rute_best else 0.0
    return {'rs_tujuan': rs_best, 'rute_nodes': rute_best, 'jarak_km': round(jarak_km, 2), 'estimasi_menit': round(biaya_min / 60.0, 2)}

st.title("🚑 Sistem Prediksi Keparahan Kecelakaan & Rute Darurat Kota Kendari")
st.markdown("Implementasi **Decision Tree, Random Forest, dan Algoritma A-Star ($A^*$)** untuk Penentuan Prioritas & Jalur Respons Darurat Menuju Rumah Sakit Rujukan.")

tab1, tab2, tab3 = st.tabs(["🗺️ Simulasi Prediksi & Peta Rute A*", "📊 Evaluasi Performa Model ML", "📘 Ringkasan Metodologi & Arsitektur Sistem"])

with tab1:
    lokasi_ref = {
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
        st.session_state.lat_aktif, st.session_state.lon_aktif = -4.0084, 122.5482

    col_in, col_out = st.columns([1, 1.35], gap="large")
    with col_in:
        st.subheader("1. Titik Lokasi Kejadian")
        preset = st.selectbox("Pilih Area Referensi Kota Kendari:", list(lokasi_ref.keys()))
        if preset != "Klik Langsung di Peta / Input Koordinat Manual":
            st.session_state.lat_aktif, st.session_state.lon_aktif = lokasi_ref[preset]
        c1, c2 = st.columns(2)
        lat_in = c1.number_input("Latitude (Lintang)", value=float(st.session_state.lat_aktif), format="%.5f")
        lon_in = c2.number_input("Longitude (Bujur)", value=float(st.session_state.lon_aktif), format="%.5f")
        st.caption("Tips: Klik titik mana saja di atas peta sebelah kanan untuk memindahkan pin lokasi kejadian.")

        st.subheader("2. Parameter Kondisi Kecelakaan")
        w_id = st.selectbox("Waktu Kejadian:", ["Pagi (06:00 - 11:59)", "Siang (12:00 - 17:59)", "Sore / Petang (18:00 - 20:59)", "Malam / Dini Hari (21:00 - 05:59)"], index=3)
        h_id = st.selectbox("Hari Kejadian:", ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"], index=5)
        j_id = st.selectbox("Tipe Jalan:", ["Jalan Lingkungan / Lorong", "Jalan Utama Kota (Arteri)", "Jalan Poros / By Pass"], index=1)
        jml_k = st.slider("Jumlah Kendaraan Terlibat:", 1, 5, 2)
        pej_id = st.radio("Melibatkan Pejalan Kaki?", ["Tidak", "Ya (Melibatkan Pejalan Kaki)"], horizontal=True)

    m_w = {"Pagi (06:00 - 11:59)": "Morning", "Siang (12:00 - 17:59)": "Afternoon", "Sore / Petang (18:00 - 20:59)": "Evening", "Malam / Dini Hari (21:00 - 05:59)": "Night"}
    m_h = {"Senin": "Monday", "Selasa": "Tuesday", "Rabu": "Wednesday", "Kamis": "Thursday", "Jumat": "Friday", "Sabtu": "Saturday", "Minggu": "Sunday"}
    m_j = {"Jalan Lingkungan / Lorong": "Street", "Jalan Utama Kota (Arteri)": "Main Road", "Jalan Poros / By Pass": "Highway"}
    in_df = pd.DataFrame([{'Time of Day': m_w[w_id], 'Day of Week': m_h[h_id], 'Urban/Rural': "Rural" if (lat_in < -4.045 or lon_in < 122.465) else "Urban", 'Road Type': m_j[j_id], 'Number of Vehicles Involved': int(jml_k), 'Pedestrians Involved': 1 if pej_id == "Ya (Melibatkan Pejalan Kaki)" else 0}])
    in_enc = pd.get_dummies(in_df).reindex(columns=feature_cols, fill_value=0)

    pred_dt, pred_rf = best_dt.predict(in_enc)[0], best_rf.predict(in_enc)[0]
    rute = hitung_rute_astar(lat_in, lon_in, pred_rf)
    lbl = {'Minor': 'RINGAN (Minor)', 'Moderate': 'SEDANG (Moderate)', 'Severe': 'BERAT / FATAL (Severe)'}

    with col_out:
        st.subheader("3. Hasil Klasifikasi & Navigasi Darurat")
        m1, m2 = st.columns(2)
        m1.metric("Prediksi Decision Tree", lbl[pred_dt])
        m2.metric("Prediksi Random Forest (Utama)", lbl[pred_rf])
        if pred_rf == 'Severe':
            st.error(f"STATUS DARURAT TINGGI: Prioritas sirene aktif (-35% penalti hambatan). Rujukan IGD trauma terdekat: {rute['rs_tujuan']}.")
        elif pred_rf == 'Moderate':
            st.warning(f"STATUS PRIORITAS MENENGAH: Penalti hambatan -15%. Rujukan terdekat: {rute['rs_tujuan']}.")
        else:
            st.success(f"STATUS PRIORITAS STANDAR: Lalu lintas normal menuju RS terdekat: {rute['rs_tujuan']}.")

        r1, r2, r3 = st.columns(3)
        r1.metric("Jarak Lintasan A*", f"{rute['jarak_km']} km")
        r2.metric("Estimasi Waktu Tiba", f"{rute['estimasi_menit']} menit")
        r3.metric("Simpul Persimpangan", f"{len(rute['rute_nodes'])} titik")

        s = chr(47)
        peta = folium.Map(location=[lat_in, lon_in], zoom_start=14, tiles=f"https:{s}{s}mt1." + "goo" + f"gle.com{s}vt{s}lyrs=m&x=" + "{x}&y={y}&z={z}", attr='Google Maps', control_scale=True)
        folium.TileLayer(tiles=f"https:{s}{s}mt1." + "goo" + f"gle.com{s}vt{s}lyrs=y&x=" + "{x}&y={y}&z={z}", attr='Google Satellite Hybrid', name='Google Satelit (Hybrid)', overlay=False, control=True).add_to(peta)

        if rute['rute_nodes']:
            folium.PolyLine([(float(G_kendari.nodes[n]['y']), float(G_kendari.nodes[n]['x'])) for n in rute['rute_nodes']], color='#0F2C59', weight=6, opacity=0.9, tooltip="Jalur Navigasi A*").add_to(peta)
        folium.Marker([lat_in, lon_in], popup=f"LOKASI KEJADIAN ({lbl[pred_rf]})", tooltip="Titik Lokasi Kejadian", icon=folium.Icon(color='red', icon='exclamation-sign')).add_to(peta)
        info_rs = node_pos_layanan[rute['rs_tujuan']]
        folium.Marker([info_rs['lat'], info_rs['lon']], popup=f"TUJUAN: {rute['rs_tujuan']}", tooltip=rute['rs_tujuan'], icon=folium.Icon(color='blue', icon='plus-sign')).add_to(peta)
        folium.LayerControl().add_to(peta)
        peta.fit_bounds([[lat_in, lon_in], [info_rs['lat'], info_rs['lon']]], padding=(35, 35))

        map_data = st_folium(peta, height=420, use_container_width=True)
        if map_data and map_data.get("last_clicked"):
            clat, clng = map_data["last_clicked"]["lat"], map_data["last_clicked"]["lng"]
            if round(clat, 5) != round(lat_in, 5) or round(clng, 5) != round(lon_in, 5):
                st.session_state.lat_aktif, st.session_state.lon_aktif = clat, clng
                st.rerun()

with tab2:
    st.subheader("Perbandingan Performa Decision Tree vs Random Forest")
    st.markdown("Evaluasi menggunakan pembagian data latih dan data uji **80% : 20%** serta proses *Hyperparameter Tuning* (`GridSearchCV`) dan adaptasi domain wilayah Kota Kendari.")
    df_eval = pd.DataFrame([
        {"Algoritma": "Decision Tree", "Skenario": "Sebelum Tuning (Baseline Global)", "Komposisi Data (Latih : Uji)": "80% Kaggle (105.600) : 100% Kendari (904)", "Accuracy": "29,65%", "Weighted F1-Score": "0,3800"},
        {"Algoritma": "Decision Tree", "Skenario": "Sesudah Tuning (Adaptasi Lokal)", "Komposisi Data (Latih : Uji)": "80% Gabungan (5.723) : 20% Kendari (181)", "Accuracy": "74,59%", "Weighted F1-Score": "0,7815"},
        {"Algoritma": "Random Forest", "Skenario": "Sebelum Tuning (Baseline Global)", "Komposisi Data (Latih : Uji)": "80% Kaggle (105.600) : 100% Kendari (904)", "Accuracy": "28,54%", "Weighted F1-Score": "0,3700"},
        {"Algoritma": "Random Forest", "Skenario": "Sesudah Tuning (Adaptasi Lokal)", "Komposisi Data (Latih : Uji)": "80% Gabungan (5.723) : 20% Kendari (181)", "Accuracy": "81,77%", "Weighted F1-Score": "0,8224"}
    ])
    st.dataframe(df_eval, use_container_width=True, hide_index=True)
    st.info("Kesimpulan Analisis Model: Model Random Forest (Tuned) dengan parameter n_estimators=50, max_depth=8, dan class_weight='balanced' mencapai akurasi tertinggi sebesar 81,77% (Weighted F1-Score: 0,8224) pada data uji murni Polres Kota Kendari (181 insiden).")

with tab3:
    st.subheader("Ringkasan Metodologi & Arsitektur Sistem")
    st.markdown("""
    Sistem ini mengintegrasikan dua pendekatan kecerdasan buatan untuk mendukung pengambilan keputusan respons darurat kecelakaan lalu lintas di Kota Kendari:
    1. **Sumber & Penyelarasan Data:** *Global Road Accidents Dataset* (132.000 insiden) sebagai data latih dasar dan data historis Satlantas Polres Kota Kendari periode 2023–Mei 2026 (904 insiden unik yang telah dianonimkan sesuai UU No. 27 Tahun 2022 tentang PDP).
    2. **Klasifikasi Tingkat Keparahan (Machine Learning):** Membandingkan **Decision Tree** dan **Random Forest** pada 6 fitur selaras (*Time of Day, Day of Week, Urban/Rural, Road Type, Number of Vehicles Involved, Pedestrians Involved*).
    3. **Pencarian Jalur Tercepat Terintegrasi (A-Star Pathfinding):** Jaringan jalan Kota Kendari dimodelkan dari OpenStreetMap (`15.813 simpul persimpangan` dan `36.687 ruas jalan`) menggunakan fungsi evaluasi $f(n) = g(n) + h(n)$ dengan bobot prioritas hasil prediksi Random Forest dan jarak heuristik Haversine.
    """)
