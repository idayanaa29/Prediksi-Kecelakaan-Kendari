import streamlit as st
import pandas as pd
import numpy as np
import datetime
import osmnx as ox
import plotly.express as px

@st.cache_data(show_spinner=False)
def cari_koordinat_kendari(nama_jalan, kecamatan):
    query_lengkap = f"{nama_jalan}, {kecamatan}, Kendari, Sulawesi Tenggara, Indonesia"
    try:
        lat, lon = ox.geocode(query_lengkap)
        if -4.25 <= lat <= -3.85 and 122.35 <= lon <= 122.70:
            return round(float(lat), 5), round(float(lon), 5), "Koordinat Jalan Ditemukan"
    except Exception:
        pass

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
        nama_hari_id = list(("Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"))
        nama_hari_en = list(("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"))
        idx_hari = tgl_kejadian.weekday()
        st.text_input("Hari Kejadian (Otomatis dari Tanggal):", value=nama_hari_id[idx_hari], disabled=True)
    with c_w3:
        jam_kejadian = st.time_input("Jam Kejadian:", value=datetime.time(21, 35))

    st.markdown("---")
    st.markdown("### C. Parameter Kondisi Kecelakaan")
    c_p1, c_p2, c_p3 = st.columns(3)
    with c_p1:
        tipe_jalan_id = st.selectbox("Tipe Jalan:", list(("Jalan Lingkungan / Lorong", "Jalan Utama Kota (Arteri)", "Jalan Poros / By Pass")), index=1)
    with c_p2:
        jml_kendaraan = st.number_input("Jumlah Kendaraan Terlibat:", min_value=1, max_value=10, value=2, step=1)
    with c_p3:
        pejalan_kaki = st.selectbox("Melibatkan Pejalan Kaki?", list(("Tidak", "Ya (Melibatkan Pejalan Kaki)")))

    st.markdown("")
    submitted = st.button("PREDIKSI KEPARAHAN & TAMPILKAN RUTE DARURAT KE RS", use_container_width=True)

    if submitted:
        jam_int = jam_kejadian.hour
        time_of_day = 'Morning' if 6 <= jam_int < 12 else ('Afternoon' if 12 <= jam_int < 18 else ('Evening' if 18 <= jam_int < 21 else 'Night'))
        kec_urban = list(('KADIA', 'MANDONGA', 'WUA-WUA', 'KAMBU', 'BARUGA', 'POASIA', 'KENDARI', 'KENDARI BARAT', 'ABELI', 'PUUWATU', 'NAMBO'))
        urban_rural = 'Urban' if any(u in kecamatan_in.upper() for u in kec_urban) else 'Rural'
        map_jalan = {"Jalan Lingkungan / Lorong": "Street", "Jalan Utama Kota (Arteri)": "Main Road", "Jalan Poros / By Pass": "Highway"}

        df_input = pd.DataFrame(list(({
            'Time of Day': time_of_day,
            'Day of Week': nama_hari_en[idx_hari],
            'Urban/Rural': urban_rural,
            'Road Type': map_jalan[tipe_jalan_id],
            'Number of Vehicles Involved': int(jml_kendaraan),
            'Pedestrians Involved': 1 if "Ya" in pejalan_kaki else 0
        },)))
        X_in_enc = pd.get_dummies(df_input).reindex(columns=feature_cols, fill_value=0)

        pred_dt = dt_model.predict(X_in_enc)[0]
        pred_rf = rf_model.predict(X_in_enc)[0]

        st.session_state.dari_prediksi = True
        st.session_state.last_pred_dt = pred_dt
        st.session_state.last_pred_rf = pred_rf
        st.session_state.last_lat = float(lat_in)
        st.session_state.last_lon = float(lon_in)
        st.session_state.last_lokasi = f"{nama_lokasi}, Kec. {kecamatan_in}"
        st.session_state.last_ringkasan = f"{nama_hari_id[idx_hari]}, {tgl_kejadian} pukul {jam_kejadian.strftime('%H:%M')} | {tipe_jalan_id} ({jml_kendaraan} kendaraan)"

        st.session_state.menu_aktif = "Simulasi Jalur Darurat"
        st.rerun()

def render_evaluasi_model(rf_model=None, feature_cols=None):
    st.markdown("## 📈 Evaluasi & Perbandingan Performa Model")
    st.markdown("Hasil pengujian empiris algoritma **Decision Tree** dan **Random Forest** menggunakan skema pembagian data **80% Latih : 20% Uji** serta eksperimen *Hyperparameter Tuning* (`GridSearchCV`).")

    st.markdown("### A. Perbandingan Performa Model Terbaik (Data Uji Kendari — 20% / 181 Kasus)")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            '<div class="sys-card">'
            '<h4 style="color:#0D3E7C;">Decision Tree (Tuned)</h4>'
            '<p style="color:#1579E6;font-size:13px;">Parameter: <code>max_depth=10, min_samples_split=10, class_weight=balanced</code></p>'
            '<ul style="color:#0A1F44;font-size:15px;line-height:1.8;">'
            '<li><b>Accuracy:</b> 74,59%</li>'
            '<li><b>Precision (Weighted):</b> 84,12%</li>'
            '<li><b>Recall (Weighted):</b> 74,59%</li>'
            '<li><b>F1-Score (Weighted):</b> 78,15%</li>'
            '</ul></div>', unsafe_allow_html=True
        )
    with c2:
        st.markdown(
            '<div class="sys-card">'
            '<h4 style="color:#0D3E7C;">Random Forest (Tuned — Model Terbaik)</h4>'
            '<p style="color:#1579E6;font-size:13px;">Parameter: <code>n_estimators=50, max_depth=8, class_weight=balanced</code></p>'
            '<ul style="color:#0A1F44;font-size:15px;line-height:1.8;">'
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
            'Metrik': list(('Accuracy', 'Precision', 'Recall', 'F1-Score')) * 2,
            'Skor (%)': list((74.59, 84.12, 74.59, 78.15, 81.77, 83.45, 81.77, 82.24)),
            'Model': list(('Decision Tree',)) * 4 + list(('Random Forest',)) * 4
        })
        fig_bar = px.bar(
            df_bar, x='Metrik', y='Skor (%)', color='Model', barmode='group', text='Skor (%)',
            title="Perbandingan Metrik Evaluasi (Sesudah Tuning)",
            color_discrete_map={'Decision Tree': '#5BAFF9', 'Random Forest': '#0D3E7C'}
        )
        fig_bar.update_traces(textposition='outside')
        fig_bar.update_layout(yaxis_range=list((0, 100)), paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_bar, use_container_width=True)

    with g2:
        df_tune = pd.DataFrame({
            'Tahap': list(('Sebelum Tuning (Baseline)', 'Sesudah Tuning (Adaptasi Lokal)')) * 2,
            'Akurasi (%)': list((29.65, 74.59, 28.54, 81.77)),
            'Model': list(('Decision Tree', 'Decision Tree', 'Random Forest', 'Random Forest'))
        })
        fig_tune = px.bar(
            df_tune, x='Tahap', y='Akurasi (%)', color='Model', barmode='group', text='Akurasi (%)',
            title="Lonjakan Akurasi Sebelum vs Sesudah Tuning",
            color_discrete_map={'Decision Tree': '#5BAFF9', 'Random Forest': '#0D3E7C'}
        )
        fig_tune.update_traces(textposition='outside')
        fig_tune.update_layout(yaxis_range=list((0, 100)), paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_tune, use_container_width=True)

    st.markdown("### C. Distribusi Kelas Data & Feature Importance")
    import plotly.graph_objects as go
    fi1, fi2 = st.columns(2)
    with fi1:
        df_dist = pd.DataFrame({
            'Kelas Keparahan': list(('Ringan (Minor)', 'Berat / Fatal (Severe)', 'Sedang (Moderate)')),
            'Jumlah Insiden': list((790, 111, 3)),
            'Persentase': list(('790 (87.4%)', '111 (12.3%)', '3 (0.3%)'))
        })
        fig_dist = px.bar(
            df_dist, x='Kelas Keparahan', y='Jumlah Insiden', text='Persentase',
            title="Distribusi Kelas Data Kecelakaan (n = 904)",
            color='Kelas Keparahan',
            color_discrete_map={'Ringan (Minor)': '#1579E6', 'Berat / Fatal (Severe)': '#0A1F44', 'Sedang (Moderate)': '#5BAFF9'}
        )
        fig_dist.update_traces(textposition='outside')
        fig_dist.update_layout(yaxis_range=list((0, 920)), paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', showlegend=False)
        st.plotly_chart(fig_dist, use_container_width=True)

    with fi2:
        if rf_model is not None and feature_cols is not None:
            imp = pd.Series(rf_model.feature_importances_, index=feature_cols).sort_values(ascending=True).tail(8)
            df_imp = pd.DataFrame({'Fitur': imp.index, 'Kepentingan (%)': (imp.values * 100).round(1)})
        else:
            df_imp = pd.DataFrame({
                'Fitur': list(('Time of Day_Night', 'Time of Day_Afternoon', 'Time of Day_Morning', 'Road Type_Main Road', 'Urban/Rural_Urban', 'Urban/Rural_Rural', 'Pedestrians Involved', 'Number of Vehicles Involved')),
                'Kepentingan (%)': list((5.2, 5.4, 5.6, 5.7, 6.2, 6.4, 21.8, 30.2))
            })
        fig_imp = px.bar(
            df_imp, x='Kepentingan (%)', y='Fitur', orientation='h', text='Kepentingan (%)',
            title="8 Fitur Paling Berpengaruh (Random Forest)",
            color_discrete_sequence=list(('#0D3E7C',))
        )
        fig_imp.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
        fig_imp.update_layout(xaxis_range=list((0, max(df_imp['Kepentingan (%)']) + 7)), paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_imp, use_container_width=True)

    st.markdown("### D. Perbandingan 4 Confusion Matrix")
    labels = list(('Minor', 'Moderate', 'Severe'))

    def buat_cm(z_data, judul, warna_skala):
        fig = go.Figure(data=go.Heatmap(
            z=z_data, x=labels, y=labels,
            colorscale=warna_skala,
            text=z_data, texttemplate="%{text}"
        ))
        fig.update_layout(
            title=judul,
            xaxis_title="Prediksi Model",
            yaxis_title="Label Aktual",
            yaxis=dict(autorange="reversed"),
            height=380,
            paper_bgcolor='rgba(0,0,0,0)'
        )
        return fig

    st.markdown("#### 1. Sebelum Tuning (Baseline Global — Data Uji Kaggle: 26.400 Insiden)")
    cm1, cm2 = st.columns(2)
    with cm1:
        z_dt_kgl = list((list((2950, 2990, 2873)), list((2954, 2979, 2867)), list((2869, 2994, 2924))))
        st.plotly_chart(buat_cm(z_dt_kgl, "Decision Tree - Data Uji Kaggle (26.400)", "Blues"), use_container_width=True)
    with cm2:
        z_rf_kgl = list((list((2956, 2816, 3041)), list((2945, 2835, 3020)), list((2889, 2758, 3140))))
        st.plotly_chart(buat_cm(z_rf_kgl, "Random Forest - Data Uji Kaggle (26.400)", "Greens"), use_container_width=True)

    st.markdown("#### 2. Sebelum Tuning pada Data Lokal (Data Polres Kendari: 904 Insiden)")
    cm3, cm4 = st.columns(2)
    with cm3:
        z_dt_base = list((list((206, 179, 405)), list((0, 2, 1)), list((23, 28, 60))))
        st.plotly_chart(buat_cm(z_dt_base, "Decision Tree - Data Polres Kendari (904)", "Oranges"), use_container_width=True)
    with cm4:
        z_rf_base = list((list((206, 198, 386)), list((0, 2, 1)), list((29, 33, 49))))
        st.plotly_chart(buat_cm(z_rf_base, "Random Forest - Data Polres Kendari (904)", "Purples"), use_container_width=True)

