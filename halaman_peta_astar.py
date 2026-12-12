import streamlit as st
import pandas as pd
import networkx as nx
import osmnx as ox
import folium
from streamlit_folium import st_folium
from math import radians, sin, cos, sqrt, atan2

def render_peta_kecelakaan(df_kendari):
    st.markdown("## 🗺️ Peta Persebaran Lokasi Kecelakaan Kota Kendari")
    st.markdown("Visualisasi titik koordinat GPS kejadian kecelakaan lalu lintas tervalidasi (2023–2026) berdasarkan tingkat keparahan.")

    df_valid = df_kendari[df_kendari['Latitude'].notna() & df_kendari['Longitude'].notna()].copy()

    f1, f2, f3 = st.columns(3)
    thn_list = ['Semua Tahun'] + sorted(df_valid['Tahun'].astype(str).unique().tolist())
    kec_list = ['Semua Kecamatan'] + sorted(df_valid['Kecamatan'].dropna().unique().tolist())
    sev_list = ['Semua Kategori', 'Ringan', 'Sedang', 'Berat']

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
    k1.markdown(f'<div class="stat-card"><small style="color:#71899B;font-weight:700;">TOTAL TITIK VALID</small><h3 style="color:#26394D;margin:4px 0;">{len(df_valid)} Titik</h3></div>', unsafe_allow_html=True)
    k2.markdown(f'<div class="stat-card"><small style="color:#71899B;font-weight:700;">KECAMATAN TERBANYAK</small><h3 style="color:#26394D;margin:4px 0;">{kec_top}</h3></div>', unsafe_allow_html=True)
    k3.markdown(f'<div class="stat-card"><small style="color:#71899B;font-weight:700;">KATEGORI DOMINAN</small><h3 style="color:#26394D;margin:4px 0;">{sev_top}</h3></div>', unsafe_allow_html=True)

    st.caption("Legenda Warna Titik: 🟢 Hijau = Ringan (LL) | 🟡 Kuning = Sedang (CT) | 🔴 Merah = Berat/Fatal (MD)")

    s = chr(47)
    g_road = f"https:{s}{s}mt1." + "goo" + f"gle.com{s}vt{s}lyrs=m&x=" + "{x}&y={y}&z={z}"
    g_hybrid = f"https:{s}{s}mt1." + "goo" + f"gle.com{s}vt{s}lyrs=y&x=" + "{x}&y={y}&z={z}"

    m = folium.Map(location=[-3.9985, 122.5129], zoom_start=12, tiles=g_road, attr='Google Maps', control_scale=True)
    folium.TileLayer(tiles=g_hybrid, attr='Google Satellite Hybrid', name='Google Satelit (Hybrid)', overlay=False, control=True).add_to(m)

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
            location=[row['Latitude'], row['Longitude']],
            radius=6, color=warna, fill=True, fill_color=warna, fill_opacity=0.8,
            popup=folium.Popup(popup_txt, max_width=250),
            tooltip=f"{row['Incident_ID']} - {row['Label_Keparahan']}"
        ).add_to(m)

    folium.LayerControl().add_to(m)
    st_folium(m, height=500, use_container_width=True)

def render_simulasi_astar(G_kendari, node_pos_layanan):
    st.markdown("## 🚑 Simulasi Jalur Respons Darurat (Algoritma A*)")
    st.markdown("Pencarian lintasan tercepat pada graf jaringan jalan Kota Kendari menggunakan fungsi evaluasi **$f(n) = g(n) + h(n)$** dengan heuristik jarak **Haversine**.")

    def heuristik_haversine(u, v):
        lat1, lon1 = float(G_kendari.nodes[u]['y']), float(G_kendari.nodes[u]['x'])
        lat2, lon2 = float(G_kendari.nodes[v]['y']), float(G_kendari.nodes[v]['x'])
        R = 6371000.0
        a = sin(radians(lat2 - lat1)/2)**2 + cos(radians(lat1))*cos(radians(lat2))*sin(radians(lon2 - lon1)/2)**2
        return (2 * R * atan2(sqrt(a), sqrt(1 - a))) / 22.2

    default_lat = st.session_state.get('last_lat', -3.97146)
    default_lon = st.session_state.get('last_lon', 122.51948)
    default_sev = st.session_state.get('last_pred_rf', 'Severe')

    col_ctrl, col_map = st.columns([1, 1.45], gap="large")
    with col_ctrl:
        st.markdown("### A. Titik Awal (Fasilitas Darurat)")
        pilihan_rs = st.selectbox("Pilih Pos / Rumah Sakit Rujukan:", list(node_pos_layanan.keys()))

        st.markdown("### B. Titik Tujuan (Lokasi Kejadian)")
        lat_tujuan = st.number_input("Latitude Kejadian:", value=float(default_lat), format="%.5f")
        lon_tujuan = st.number_input("Longitude Kejadian:", value=float(default_lon), format="%.5f")

        st.markdown("### C. Bobot Prioritas Hasil ML")
        opsi_sev = ['Minor', 'Moderate', 'Severe']
        idx_sev = opsi_sev.index(default_sev) if default_sev in opsi_sev else 2
        sev_pilih = st.selectbox("Tingkat Keparahan (Acuan Bobot g(n)):", opsi_sev, index=idx_sev, format_func=lambda x: {'Minor': 'Ringan (Minor) - Normal', 'Moderate': 'Sedang (Moderate) - Prioritas -15%', 'Severe': 'Berat/Fatal (Severe) - Sirene -35%'}[x])

        st.info("**Rumus Evaluasi A*:**\n- **$g(n)$**: Waktu tempuh aktual ruas jalan $\\times$ bobot prioritas\n- **$h(n)$**: Estimasi jarak garis lurus Haversine menuju tujuan")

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
        rute_nodes, total_waktu, total_jarak = [], 0.0, 0.0

    with col_map:
        st.markdown("### D. Hasil Simulasi Rute Tercepat A*")
        m1, m2, m3 = st.columns(3)
        m1.markdown(f'<div class="stat-card"><small style="color:#71899B;font-weight:700;">TOTAL JARAK</small><h3 style="color:#26394D;margin:4px 0;">{total_jarak:.2f} km</h3></div>', unsafe_allow_html=True)
        m2.markdown(f'<div class="stat-card"><small style="color:#71899B;font-weight:700;">ESTIMASI WAKTU</small><h3 style="color:#26394D;margin:4px 0;">{total_waktu/60.0:.2f} mnt</h3></div>', unsafe_allow_html=True)
        m3.markdown(f'<div class="stat-card"><small style="color:#71899B;font-weight:700;">SIMPUL DILALUI</small><h3 style="color:#26394D;margin:4px 0;">{len(rute_nodes)} titik</h3></div>', unsafe_allow_html=True)

        s = chr(47)
        g_road = f"https:{s}{s}mt1." + "goo" + f"gle.com{s}vt{s}lyrs=m&x=" + "{x}&y={y}&z={z}"
        g_hybrid = f"https:{s}{s}mt1." + "goo" + f"gle.com{s}vt{s}lyrs=y&x=" + "{x}&y={y}&z={z}"

        peta_a = folium.Map(location=[lat_tujuan, lon_tujuan], zoom_start=14, tiles=g_road, attr='Google Maps', control_scale=True)
        folium.TileLayer(tiles=g_hybrid, attr='Google Satellite Hybrid', name='Google Satelit (Hybrid)', overlay=False, control=True).add_to(peta_a)

        if rute_nodes:
            coords = [(float(G_kendari.nodes[n]['y']), float(G_kendari.nodes[n]['x'])) for n in rute_nodes]
            folium.PolyLine(coords, color='#26394D', weight=6, opacity=0.95, tooltip="Jalur Optimal A*").add_to(peta_a)

        info_start = node_pos_layanan[pilihan_rs]
        folium.Marker([info_start['lat'], info_start['lon']], popup=f"START: {pilihan_rs}", tooltip=pilihan_rs, icon=folium.Icon(color='blue', icon='plus-sign')).add_to(peta_a)
        folium.Marker([lat_tujuan, lon_tujuan], popup="GOAL: Lokasi Kejadian", tooltip="Lokasi Kejadian", icon=folium.Icon(color='red', icon='exclamation-sign')).add_to(peta_a)

        folium.LayerControl().add_to(peta_a)
        peta_a.fit_bounds([[info_start['lat'], info_start['lon']], [lat_tujuan, lon_tujuan]], padding=(35, 35))
        st_folium(peta_a, height=430, use_container_width=True)
