import streamlit as st
import pandas as pd
import numpy as np
import datetime
import osmnx as ox
import plotly.express as px

@st.cache_data(show_spinner=False)
def cari_koordinat_kendari(nama_jalan, kecamatan):
    # 1. Coba cari koordinat presisi jalan/lokasi di Kota Kendari via OpenStreetMap
    query_lengkap = f"{nama_jalan}, {kecamatan}, Kendari, Sulawesi Tenggara, Indonesia"
    try:
        lat, lon = ox.geocode(query_lengkap)
        if -4.25 <= lat <= -3.85 and 122.35 <= lon <= 122.70:
            return round(float(lat), 5), round(float(lon), 5), "Koordinat Jalan Ditemukan"
    except Exception:
        pass

    # 2. Fallback koordinat pusat tiap kecamatan di Kota Kendari & sekitarnya
    koordinat_kecamatan = {
        "MANDONGA": (-3.97420, 122.51580),
        "KADIA": (-3.98750, 122.51120),
        "WUA-WUA": (-3.99420, 122.50760),
        "WUAWUA": (-3.99420, 122.50760),
        "KAMBU": (-4.00680, 122.52260),
        "POASIA": (-4.00840, 122.54820),
        "BARUGA": (-4.03090, 122.49520),
        "KENDARI BARAT": (-3.96850, 122.54200),
        "KENDARI": (-3.96650, 122.57500),
        "ABELI": (-3.99150, 122.58300),
        "NAMBO": (-4.01500, 122.61200),
        "PUUWATU": (-3.96300, 122.48200),
        "RANOMEETO": (-4.07250, 122.44100),
        "KONDA": (-4.10560, 122.51430),
        "WOLASI": (-4.16500, 122.47800)
    }
    kec_upper = str(kecamatan).upper().strip()
    for key_kec, (lat_k, lon_k) in koordinat_kecamatan.items():
        if key_kec in kec_upper:
            return lat_k, lon_k, f"Koordinat Pusat Kec. {kecamatan.title()}"

    return -3.99850, 122.51290, "Koordinat Pusat Kota Kendari"

def render_prediksi_keparahan(dt_model, rf_model, feature_cols):
    st.markdown("## 🔍 Prediksi Tingkat Keparahan Kecelakaan")
    st.markdown("Masukkan parameter lokasi, waktu, dan kondisi kecelakaan. Setelah tombol ditekan, sistem akan memprediksi tingkat keparahan dan **otomatis mengarahkan ke peta rute darurat A***.")

    st.markdown("### A. Informasi Lokasi Kejadian")
    c_lok1, c_lok2 = st.columns(2)
    with c_lok1:
        nama_lokasi = st.text_input("Nama Lokasi / Jalan:", value="Jalan Abdullah Silondae")
    with c_lok2:
        kecamatan_in = st.text_input("Kecamatan:", value="Mandonga")

    # Deteksi otomatis perubahan teks jalan/kecamatan untuk memperbarui Latitude & Longitude
    kunci_lokasi_sekarang = f"{nama_lokasi.strip()}|{kecamatan_in.strip()}"
    if st.session_state.get('kunci_lokasi_terakhir') != kunci_lokasi_sekarang:
        lat_auto, lon_auto, status_geo = cari_koordinat_kendari(nama_lokasi, kecamatan_in)
        st.session_state.kunci_lokasi_terakhir = kunci_lokasi_sekarang
        st.session_state.input_lat_val = lat_auto
        st.session_state.input_lon_val = lon_auto
        st.session_state.status_geo = status_geo

    c_koor1, c_koor2 = st.columns(2)
    with c_koor1:
        lat_in = st.number_input("Latitude (Lintang):", key="input_lat_val", format="%.5f")
    with c_koor2:
        lon_in = st.number_input("Longitude (Bujur):", key="input_lon_val", format="%.5f")
    st.caption(f"📍 Status Koordinat: **{st.session_state.get('status_geo', 'Koordinat Aktif')}** (Otomatis diperbarui saat nama jalan/kecamatan diubah, atau dapat disesuaikan manual).")

    st.markdown("---")
    st.markdown("### B. Informasi Waktu Kejadian")
    c_w1, c_w2, c_w3 = st.columns(3)
    with c_w1:
        tgl_kejadian = st.date_input("Tanggal Kejadian:", value=datetime.date(2026, 12, 12))
    with c_w2:
        nama_hari_id = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]
        nama_hari_en = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        idx_hari = tgl_kejadian.weekday()
        st.text_input("Hari Kejadian (Otomatis dari Tanggal):", value=nama_hari_id[idx_hari], disabled=True)
    with c_w3:
        jam_kejadian = st.time_input("Jam Kejadian:", value=datetime.time(21, 35))

    st.markdown("---")
    st.markdown("### C. Parameter Kondisi Kecelakaan")
    c_p1, c_p2, c_p3 = st.columns(3)
    with c_p1:
        tipe_jalan_id = st.selectbox("Tipe Jalan:", ["Jalan Lingkungan / Lorong", "Jalan Utama Kota (Arteri)", "Jalan Poros / By Pass"], index=1)
    with c_p2:
        jml_kendaraan = st.number_input("Jumlah Kendaraan Terlibat:", min_value=1, max_value=10, value=2, step=1)
    with c_p3:
        pejalan_kaki = st.selectbox("Melibatkan Pejalan Kaki?", ["Tidak", "Ya (Melibatkan Pejalan Kaki)"])

    st.markdown("")
    submitted = st.button("PREDIKSI KEPARAHAN & TAMPILKAN RUTE DARURAT KE RS", use_container_width=True)

    if submitted:
        jam_int = jam_kejadian.hour
        time_of_day = 'Morning' if 6 <= jam_int < 12 else ('Afternoon' if 12 <= jam_int < 18 else ('Evening' if 18 <= jam_int < 21 else 'Night'))
        kec_urban = ['KADIA', 'MANDONGA', 'WUA-WUA', 'KAMBU', 'BARUGA', 'POASIA', 'KENDARI', 'KENDARI BARAT', 'ABELI', 'PUUWATU', 'NAMBO']
        urban_rural = 'Urban' if any(u in kecamatan_in.upper() for u in kec_urban) else 'Rural'
        map_jalan = {"Jalan Lingkungan / Lorong": "Street", "Jalan Utama Kota (Arteri)": "Main Road", "Jalan Poros / By Pass": "Highway"}

        df_input = pd.DataFrame([{
            'Time of Day': time_of_day,
            'Day of Week': nama_hari_en[idx_hari],
            'Urban/Rural': urban_rural,
            'Road Type': map_jalan[tipe_jalan_id],
            'Number of Vehicles Involved': int(jml_kendaraan),
            'Pedestrians Involved': 1 if "Ya" in pejalan_kaki else 0
        }])
        X_in_enc = pd.get_dummies(df_input).reindex(columns=feature_cols, fill_value=0)

        pred_dt = dt_model.predict(X_in_enc)[0]
        pred_rf = rf_model.predict(X_in_enc)[0]

        # Simpan hasil prediksi ke session_state lalu pindah otomatis ke halaman peta rute darurat
        st.session_state.dari_prediksi = True
        st.session_state.last_pred_dt = pred_dt
        st.session_state.last_pred_rf = pred_rf
        st.session_state.last_lat = float(lat_in)
        st.session_state.last_lon = float(lon_in)
        st.session_state.last_lokasi = f"{nama_lokasi}, Kec. {kecamatan_in}"
        st.session_state.last_ringkasan = f"{nama_hari_id[idx_hari]}, {tgl_kejadian} pukul {jam_kejadian.strftime('%H:%M')} | {tipe_jalan_id} ({jml_kendaraan} kendaraan)"

        st.session_state.menu_aktif = "Simulasi Jalur Darurat"
        st.rerun()


def render_evaluasi_model():
    st.markdown("## 📈 Evaluasi & Perbandingan Performa Model")
    st.markdown("Hasil pengujian empiris algoritma **Decision Tree** dan **Random Forest** menggunakan skema pembagian data **80% Latih : 20% Uji** serta eksperimen *Hyperparameter Tuning* (`GridSearchCV`).")

    st.markdown("### A. Perbandingan Performa Model Terbaik (Data Uji Kendari — 20% / 181 Kasus)")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            '<div class="sys-card">'
            '<h4 style="color:#141E2B;">Decision Tree (Tuned)</h4>'
            '<p style="color:#405B72;font-size:13px;">Parameter: <code>max_depth=10, min_samples_split=10, class_weight=balanced</code></p>'
            '<ul style="color:#26394D;font-size:15px;line-height:1.8;">'
            '<li><b>Accuracy:</b> 74,59%</li>'
            '<li><b>Precision (Weighted):</b> 84,12%</li>'
            '<li><b>Recall (Weighted):</b> 74,59%</li>'
            '<li><b>F1-Score (Weighted):</b> 78,15%</li>'
            '</ul></div>', unsafe_allow_html=True
        )
    with c2:
        st.markdown(
            '<div class="sys-card">'
            '<h4 style="color:#26394D;">Random Forest (Tuned — Model Terbaik)</h4>'
            '<p style="color:#405B72;font-size:13px;">Parameter: <code>n_estimators=50, max_depth=8, class_weight=balanced</code></p>'
            '<ul style="color:#26394D;font-size:15px;line-height:1.8;">'
            '<li><b>Accuracy:</b> 81,77%</li>'
            '<li><b>Precision (Weighted):</b> 83,45%</li>'
            '<li><b>Recall (Weighted):</b> 81,77%</li>'
            '<li><b>F1-Score (Weighted):</b> 82,24%</li>'
            '</ul></div>', unsafe_allow_html=True
        )

    st.markdown("### B. Grafik Perbandingan Metrik & Dampak Hyperparameter Tuning")
    g1, g2 = st.columns(2)
    with g1:
        df_bar = pd.DataFrame({
            'Metrik': ['Accuracy', 'Precision', 'Recall', 'F1-Score'] * 2,
            'Skor (%)': [74.59, 84.12, 74.59, 78.15, 81.77, 83.45, 81.77, 82.24],
            'Model': ['Decision Tree'] * 4 + ['Random Forest'] * 4
        })
        fig_bar = px.bar(
            df_bar, x='Metrik', y='Skor (%)', color='Model', barmode='group', text='Skor (%)',
            title="Perbandingan Metrik Evaluasi (Sesudah Tuning)",
            color_discrete_map={'Decision Tree': '#71899B', 'Random Forest': '#26394D'}
        )
        fig_bar.update_traces(textposition='outside')
        fig_bar.update_layout(yaxis_range=[0, 100], paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_bar, use_container_width=True)

    with g2:
        df_tune = pd.DataFrame({
            'Tahap': ['Sebelum Tuning (Baseline)', 'Sesudah Tuning (Adaptasi Lokal)'] * 2,
            'Akurasi (%)': [29.65, 74.59, 28.54, 81.77],
            'Model': ['Decision Tree', 'Decision Tree', 'Random Forest', 'Random Forest']
        })
        fig_tune = px.bar(
            df_tune, x='Tahap', y='Akurasi (%)', color='Model', barmode='group', text='Akurasi (%)',
            title="Lonjakan Akurasi Sebelum vs Sesudah Tuning",
            color_discrete_map={'Decision Tree': '#71899B', 'Random Forest': '#26394D'}
        )
        fig_tune.update_traces(textposition='outside')
        fig_tune.update_layout(yaxis_range=[0, 100], paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_tune, use_container_width=True)

    st.markdown("### C. Perbandingan 4 Confusion Matrix (Sebelum vs Sesudah Tuning)")
    labels = ['Ringan (Minor)', 'Sedang (Moderate)', 'Berat (Severe)']
    skala_warna = [[0, '#E8E9E2'], [0.5, '#71899B'], [1, '#141E2B']]

    st.markdown("#### 1. Sebelum Tuning (Baseline Global — Data Uji Kendari: 904 Insiden)")
    cm1, cm2 = st.columns(2)
    with cm1:
        z_dt_base = [[206, 179, 405], [0, 2, 1], [23, 28, 60]]
        fig_cm_dt_base = px.imshow(
            z_dt_base, x=labels, y=labels, text_auto=True,
            color_continuous_scale=skala_warna,
            title="Decision Tree (Sebelum Tuning - Akurasi 29,65%)"
        )
        fig_cm_dt_base.update_layout(xaxis_title="Prediksi Model", yaxis_title="Label Aktual", paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_cm_dt_base, use_container_width=True)
    with cm2:
        z_rf_base = [[206, 198, 386], [0, 2, 1], [29, 33, 49]]
        fig_cm_rf_base = px.imshow(
            z_rf_base, x=labels, y=labels, text_auto=True,
            color_continuous_scale=skala_warna,
            title="Random Forest (Sebelum Tuning - Akurasi 28,54%)"
        )
        fig_cm_rf_base.update_layout(xaxis_title="Prediksi Model", yaxis_title="Label Aktual", paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_cm_rf_base, use_container_width=True)

    st.markdown("#### 2. Sesudah Tuning (Adaptasi Lokal — Data Uji Kendari: 181 Insiden)")
    cm3, cm4 = st.columns(2)
    with cm3:
        z_dt_tuned = [[124, 1, 33], [0, 0, 1], [11, 0, 11]]
        fig_cm_dt_tuned = px.imshow(
            z_dt_tuned, x=labels, y=labels, text_auto=True,
            color_continuous_scale=skala_warna,
            title="Decision Tree (Sesudah Tuning - Akurasi 74,59%)"
        )
        fig_cm_dt_tuned.update_layout(xaxis_title="Prediksi Model", yaxis_title="Label Aktual", paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_cm_dt_tuned, use_container_width=True)
    with cm4:
        z_rf_tuned = [[140, 0, 18], [0, 0, 1], [14, 0, 8]]
        fig_cm_rf_tuned = px.imshow(
            z_rf_tuned, x=labels, y=labels, text_auto=True,
            color_continuous_scale=skala_warna,
            title="Random Forest (Sesudah Tuning - Akurasi 81,77%)"
        )
        fig_cm_rf_tuned.update_layout(xaxis_title="Prediksi Model", yaxis_title="Label Aktual", paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_cm_rf_tuned, use_container_width=True)
