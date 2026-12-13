import streamlit as st
import pandas as pd
import networkx as nx
import osmnx as ox
import folium
from streamlit_folium import st_folium
from math import radians, sin, cos, sqrt, atan2

def render_peta_kecelakaan(df_kendari):
    st.markdown("## 🗺️ Peta Persebaran Lokasi Kecelakaan")
    st.markdown("Visualisasi titik koordinat GPS kejadian kecelakaan lalu lintas tervalidasi (2023–2026) berdasarkan tingkat keparahan.")

    df_valid = df_kendari[df_kendari['Latitude'].notna() & df_kendari['Longitude'].notna()].copy()

    f1, f2, f3 = st.columns(3)
    thn_list = list(('Semua Tahun',)) + sorted(df_valid['Tahun'].astype(str).unique().tolist())
    kec_list = list(('Semua Kecamatan',)) + sorted(df_valid['Kecamatan'].dropna().unique().tolist())
    sev_list = list(('Semua Kategori', 'Ringan', 'Sedang', 'Berat'))

    p_thn = f1.selectbox("Filter Tahun Kejadian:", thn_list, key="peta_thn")
    p_kec = f2.selectbox("Filter Kecamatan:", kec_list, key="peta_kec")
    p_sev = f3.selectbox("Filter Tingkat Keparahan:", sev_list, key="peta_sev")

    if p_thn != 'Semua Tahun':
        df_valid = df_valid[df_valid['Tahun'].astype(str) == p_thn]
    if p_kec != 'Semua Kecamatan':
        df_valid = df_valid[df_valid['Kecamatan'] == p_kec]
    if p_sev != 'Semua Kategori':
        df_valid = df_valid[df_valid['Label_Keparahan'] == p_sev]

    k1, k2, k3 = st.columns(3)
    kec_top = df_valid['Kecamatan'].mode()[0] if len(df_valid) > 0 else "-"
    sev_top = df_valid['Label_Keparahan'].mode()[0] if len(df_valid) > 0 else "-"
    k1.markdown(f'<div class="stat-card"><small style="color:#1579E6;font-weight:700;">TOTAL TITIK VALID</small><h3 style="color:#0D3E7C;margin:4px 0;">{len(df_valid)} Titik</h3></div>', unsafe_allow_html=True)
    k2.markdown(f'<div class="stat-card"><small style="color:#1579E6;font-weight:700;">KECAMATAN TERBANYAK</small><h3 style="color:#0D3E7C;margin:4px 0;">{kec_top}</h3></div>', unsafe_allow_html=True)
    k3.markdown(f'<div class="stat-card"><small style="color:#1579E6;font-weight:700;">KATEGORI DOMINAN</small><h3 style="color:#0D3E7C;margin:4px 0;">{sev_top}</h3></div>', unsafe_allow_html=True)

    st.caption("Legenda Warna Titik: 🟢 Hijau = Ringan (LL) | 🟡 Kuning = Sedang (CT) | 🔴 Merah = Berat/Fatal (MD)")

    s = chr(47)
    g_road = f"https:{s}{s}mt1." + "goo" + f"gle.com{s}vt{s}lyrs=m&x=" + "{x}&y={y}&z={z}"
    g_hybrid = f"https:{s}{s}mt1." + "goo" + f"gle.com{s}vt{s}lyrs=y&x=" + "{x}&y={y}&z={z}"

    m = folium.Map(location=list((-3.9985, 122.5129)), zoom_start=12, tiles=g_road, attr='Google Maps', control_scale=True)
    folium.TileLayer(tiles=g_hybrid, attr='Google Satellite Hybrid', name='Google Satellite Hybrid', overlay=False, control=True).add_to(m)

    color_map = {'Ringan': 'green', 'Sedang': 'orange', 'Berat': 'red'}
    for _, row in df_valid.iterrows():
        warna = color_map.get(row['Label_Keparahan'], 'blue')
        popup_txt = (
            f"<b>ID Kasus:</b> {row['Incident_ID']}<br>"
            f"<b>Tanggal/Jam:</b> {row['Tanggal']} ({row['Jam']})<br>"
            f"<b>Kecamatan:</b> {row['Kecamatan']}<br>"
            f"<b>Keparahan:</b> {row['Label_Keparahan']}<br>"
            f"<b>Pihak Terlibat:</b> {row['Casualties_Count']} orang"
        )
        folium.CircleMarker(
            location=list((row['Latitude'], row['Longitude'])),
            radius=6, color=warna, fill=True, fill_color=warna, fill_opacity=0.8,
            popup=folium.Popup(popup_txt, max_width=250),
            tooltip=f"{row['Incident_ID']} - {row['Label_Keparahan']}"
        ).add_to(m)

    folium.LayerControl().add_to(m)
    st_folium(m, height=500, use_container_width=True)

def render_simulasi_astar(G_kendari, node_pos_layanan):
    st.markdown("## 🚑 Hasil Prediksi & Jalur Respons Darurat (Algoritma A*)")
    st.markdown("Pencarian lintasan tercepat pada graf jaringan jalan perkotaan menggunakan fungsi evaluasi **$f(n) = g(n) + h(n)$** dengan heuristik jarak **Haversine**.")

    def heuristik_haversine(u, v):
        lat1, lon1 = float(G_kendari.nodes[u]['y']), float(G_kendari.nodes[u]['x'])
        lat2, lon2 = float(G_kendari.nodes[v]['y']), float(G_kendari.nodes[v]['x'])
        R = 6371000.0
        a = sin(radians(lat2 - lat1)/2)**2 + cos(radians(lat1))*cos(radians(lat2))*sin(radians(lon2 - lon1)/2)**2
        return (2 * R * atan2(sqrt(a), sqrt(1 - a))) / 22.2

    default_lat = st.session_state.get('last_lat', -3.97146)
    default_lon = st.session_state.get('last_lon', 122.51948)
    default_sev = st.session_state.get('last_pred_rf', 'Severe')
    default_dt = st.session_state.get('last_pred_dt', 'Severe')
    lokasi_teks = st.session_state.get('last_lokasi', 'Jalan Abdullah Silondae, Kec. Mandonga')

    if st.session_state.get('dari_prediksi', False):
        badge_map = {
            'Minor': ('RINGAN (Minor)', '#5BAFF9', 'Prioritas Standar — Penanganan medis standar menuju fasilitas kesehatan terdekat.'),
            'Moderate': ('SEDANG (Moderate)', '#1579E6', 'Prioritas Menengah — Pengurangan bobot penalti hambatan jalan sebesar 15%.'),
            'Severe': ('BERAT / FATAL (Severe)', '#0A1F44', 'DARURAT PRIORITAS TINGGI — Sirene ambulans aktif (-35% penalti hambatan) menuju RS rujukan IGD trauma lengkap.')
        }
        lbl_dt, col_dt, _ = badge_map[default_dt]
        lbl_rf, col_rf, desc_rf = badge_map[default_sev]

        st.markdown("### 1. Hasil Klasifikasi Tingkat Keparahan (Machine Learning)")
        k1, k2 = st.columns(2)
        with k1:
            st.markdown(f'<div style="background:#FFFFFF;padding:16px 20px;border-radius:12px;border-top:5px solid {col_dt};border:1px solid #B9DEFF;"><small style="color:#1579E6;font-weight:700;">MODEL DECISION TREE</small><h3 style="color:{col_dt};margin:4px 0;">{lbl_dt}</h3></div>', unsafe_allow_html=True)
        with k2:
            st.markdown(f'<div style="background:#FFFFFF;padding:16px 20px;border-radius:12px;border-top:5px solid {col_rf};border:1px solid #B9DEFF;"><small style="color:#1579E6;font-weight:700;">MODEL RANDOM FOREST (UTAMA)</small><h3 style="color:{col_rf};margin:4px 0;">{lbl_rf}</h3></div>', unsafe_allow_html=True)

        st.info(f"**Lokasi Kejadian:** {lokasi_teks} (`{default_lat:.5f}, {default_lon:.5f}`) | **Kondisi:** {st.session_state.get('last_ringkasan', '-')}\n\n**Aturan Prioritas A*:** {desc_rf}")
        st.markdown("### 2. Navigasi Jalur Tercepat Menuju Rumah Sakit Rujukan")

    penalti_auto = 0.65 if default_sev == 'Severe' else (0.85 if default_sev == 'Moderate' else 1.00)
    kandidat_rs = {k: v for k, v in node_pos_layanan.items() if 'RSUD' in k or 'Bhayangkara' in k} if default_sev == 'Severe' else node_pos_layanan
    goal_node_auto = ox.distance.nearest_nodes(G_kendari, X=float(default_lon), Y=float(default_lat))

    def biaya_edge_auto(u, v, attr):
        return min(float(d.get('travel_time', 10.0)) for d in attr.values()) * penalti_auto

    rs_rekomendasi, biaya_terkecil = list(node_pos_layanan.keys())[0], float('inf')
    for nama_rs, info_rs in kandidat_rs.items():
        try:
            b = nx.astar_path_length(G_kendari, int(info_rs['node_id']), goal_node_auto, heuristic=heuristik_haversine, weight=biaya_edge_auto)
            if b < biaya_terkecil:
                biaya_terkecil, rs_rekomendasi = b, nama_rs
        except Exception:
            continue

    daftar_rs = list(node_pos_layanan.keys())
    idx_rs_default = daftar_rs.index(rs_rekomendasi) if rs_rekomendasi in daftar_rs else 0

    col_ctrl, col_map = st.columns(list((1, 1.45)), gap="large")
    with col_ctrl:
        st.markdown("#### A. Rumah Sakit Rujukan (Otomatis Terdekat)")
        pilihan_rs = st.selectbox("Pos / Rumah Sakit Rujukan:", daftar_rs, index=idx_rs_default)

        st.markdown("#### B. Titik Koordinat Kejadian")
        lat_tujuan = st.number_input("Latitude Kejadian:", value=float(default_lat), format="%.5f")
        lon_tujuan = st.number_input("Longitude Kejadian:", value=float(default_lon), format="%.5f")

        st.markdown("#### C. Bobot Prioritas Hasil ML")
        opsi_sev = list(('Minor', 'Moderate', 'Severe'))
        idx_sev = opsi_sev.index(default_sev) if default_sev in opsi_sev else 2
        sev_pilih = st.selectbox(
            "Tingkat Keparahan (Acuan Bobot g(n)):",
            opsi_sev,
            index=idx_sev,
            format_func=lambda x: {'Minor': 'Ringan (Minor) - Normal', 'Moderate': 'Sedang (Moderate) - Prioritas -15%', 'Severe': 'Berat/Fatal (Severe) - Sirene -35%'}[x]
        )

        if st.button("⬅️ Input Kejadian Baru", use_container_width=True):
            st.session_state.dari_prediksi = False
            st.session_state.menu_aktif = "Prediksi Keparahan"
            st.rerun()

    penalti = 0.65 if sev_pilih == 'Severe' else (0.85 if sev_pilih == 'Moderate' else 1.00)
    start_node = int(node_pos_layanan[pilihan_rs]['node_id'])
    goal_node = ox.distance.nearest_nodes(G_kendari, X=lon_tujuan, Y=lat_tujuan)

    def biaya_edge(u, v, attr):
        return min(float(d.get('travel_time', 10.0)) for d in attr.values()) * penalti

    try:
        rute_nodes = nx.astar_path(G_kendari, start_node, goal_node, heuristic=heuristik_haversine, weight=biaya_edge)
        total_waktu = nx.astar_path_length(G_kendari, start_node, goal_node, heuristic=heuristik_haversine, weight=biaya_edge)
        total_jarak = sum(min(float(d.get('length', 0.0)) for d in G_kendari.get_edge_data(u, v).values()) for u, v in zip(rute_nodes[:-1], rute_nodes[1:])) / 1000.0
    except Exception:
        rute_nodes, total_waktu, total_jarak = list(()), 0.0, 0.0


    with col_map:
        st.markdown("#### D. Rute Tercepat A* & Estimasi Tiba")
        m1, m2, m3 = st.columns(3)
        m1.markdown(f'<div class="stat-card"><small style="color:#1579E6;font-weight:700;">TOTAL JARAK</small><h3 style="color:#0D3E7C;margin:4px 0;">{total_jarak:.2f} km</h3></div>', unsafe_allow_html=True)
        m2.markdown(f'<div class="stat-card"><small style="color:#1579E6;font-weight:700;">ESTIMASI WAKTU</small><h3 style="color:#0D3E7C;margin:4px 0;">{total_waktu/60.0:.2f} mnt</h3></div>', unsafe_allow_html=True)
        m3.markdown(f'<div class="stat-card"><small style="color:#1579E6;font-weight:700;">SIMPUL DILALUI</small><h3 style="color:#0D3E7C;margin:4px 0;">{len(rute_nodes)} titik</h3></div>', unsafe_allow_html=True)

        s = chr(47)
        g_road = f"https:{s}{s}mt1." + "goo" + f"gle.com{s}vt{s}lyrs=m&x=" + "{x}&y={y}&z={z}"
        g_hybrid = f"https:{s}{s}mt1." + "goo" + f"gle.com{s}vt{s}lyrs=y&x=" + "{x}&y={y}&z={z}"

        peta_a = folium.Map(location=list((lat_tujuan, lon_tujuan)), zoom_start=14, tiles=g_road, attr='Google Maps', control_scale=True)
        folium.TileLayer(tiles=g_hybrid, attr='Google Satellite Hybrid', name='Google Satelit (Hybrid)', overlay=False, control=True).add_to(peta_a)

        if rute_nodes:
            coords = list(((float(G_kendari.nodes[n]['y']), float(G_kendari.nodes[n]['x'])) for n in rute_nodes))
            folium.PolyLine(coords, color='#1579E6', weight=6, opacity=0.95, tooltip=f"Rute Darurat A*: {total_jarak:.2f} km").add_to(peta_a)

        info_start = node_pos_layanan[pilihan_rs]
        folium.Marker(list((info_start['lat'], info_start['lon'])), popup=f"RS RUJUKAN: {pilihan_rs}", tooltip=pilihan_rs, icon=folium.Icon(color='blue', icon='plus-sign')).add_to(peta_a)
        folium.Marker(list((lat_tujuan, lon_tujuan)), popup=f"LOKASI KEJADIAN: {lokasi_teks}", tooltip="Lokasi Kejadian", icon=folium.Icon(color='red', icon='exclamation-sign')).add_to(peta_a)

                folium.LayerControl().add_to(peta_a)
        peta_a.fit_bounds(list((list((info_start['lat'], info_start['lon'])), list((lat_tujuan, lon_tujuan)))), padding=(35, 35))
        st_folium(
            peta_a, 
            height=430, 
            use_container_width=True,
            key=f"peta_astar_{pilihan_rs}_{lat_tujuan:.5f}_{lon_tujuan:.5f}_{sev_pilih}",
            returned_objects=[]
        )

