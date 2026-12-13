import streamlit as st
import pandas as pd
import plotly.express as px

def render_ringkasan_dataset(df_kendari):
    st.markdown("## 📊 Ringkasan Dataset Penelitian")
    st.markdown("Informasi sumber, struktur, dan distribusi data yang digunakan dalam pelatihan serta pengujian sistem.")

    col_kgl, col_kdr = st.columns(2, gap="large")
    with col_kgl:
        st.markdown(
            '<div class="sys-card">'
            '<h4 style="color:#0D3E7C;">1. Dataset Global (Kaggle)</h4>'
            '<ul style="color:#0A1F44; font-size:14px; line-height:1.7;">'
            '<li><b>Nama Dataset:</b> Global Road Accidents Dataset</li>'
            '<li><b>Sumber:</b> Kaggle Public Repository (ankushpanday1)</li>'
            '<li><b>Ukuran Data:</b> 132.000 baris &times; 30 kolom (0 duplikat)</li>'
            '<li><b>Peran dalam Sistem:</b> Data latih dasar (<i>baseline</i>) pola umum kecelakaan</li>'
            '<li><b>Variabel Selaras:</b> Time of Day, Day of Week, Urban/Rural, Road Type, Vehicles, Pedestrians</li>'
            '<li><b>Target Kelas:</b> Minor, Moderate, Severe</li>'
            '</ul></div>',
            unsafe_allow_html=True
        )
    with col_kdr:
        jml_gps = int(df_kendari['Latitude'].notna().sum())
        st.markdown(
            '<div class="sys-card">'
            '<h4 style="color:#0D3E7C;">2. Dataset Lokal (Polres Kota Kendari)</h4>'
            '<ul style="color:#0A1F44; font-size:14px; line-height:1.7;">'
            '<li><b>Sumber Data:</b> Satlantas Polres Kota Kendari (Data Dinas)</li>'
            '<li><b>Periode Data:</b> Januari 2023 &ndash; Mei 2026</li>'
            f'<li><b>Jumlah Kejadian Tervalidasi:</b> {len(df_kendari)} insiden unik (dari 1.370 catatan korban)</li>'
            '<li><b>Kepatuhan Privasi:</b> Dianonimkan sesuai UU No. 27 Tahun 2022 (UU PDP)</li>'
            f'<li><b>Ketersediaan Koordinat GPS:</b> {jml_gps} titik koordinat valid (Sep 2025 &ndash; Mei 2026)</li>'
            '<li><b>Target Kelas:</b> Ringan (LL), Sedang (CT), Berat/Fatal (MD)</li>'
            '</ul></div>',
            unsafe_allow_html=True
        )

    st.markdown("---")
    st.markdown("### Statistik Skema Pemodelan")
    s1, s2, s3, s4, s5 = st.columns(5)
    s1.markdown(f'<div class="stat-card"><small style="color:#1579E6;font-weight:700;">TOTAL DATA LOKAL</small><h3 style="color:#0D3E7C;margin:4px 0;">{len(df_kendari)}</h3><small style="color:#0A1F44;">Insiden unik</small></div>', unsafe_allow_html=True)
    s2.markdown('<div class="stat-card"><small style="color:#1579E6;font-weight:700;">KELAS TARGET</small><h3 style="color:#0D3E7C;margin:4px 0;">3 Kelas</h3><small style="color:#0A1F44;">Ringan, Sedang, Berat</small></div>', unsafe_allow_html=True)
    s3.markdown('<div class="stat-card"><small style="color:#1579E6;font-weight:700;">JUMLAH FITUR</small><h3 style="color:#0D3E7C;margin:4px 0;">6 Fitur</h3><small style="color:#0A1F44;">18 fitur hasil encoding</small></div>', unsafe_allow_html=True)
    s4.markdown('<div class="stat-card"><small style="color:#1579E6;font-weight:700;">DATA LATIH (80%)</small><h3 style="color:#0D3E7C;margin:4px 0;">5.723</h3><small style="color:#0A1F44;">5.000 Kaggle + 723 Kdr</small></div>', unsafe_allow_html=True)
    s5.markdown('<div class="stat-card"><small style="color:#1579E6;font-weight:700;">DATA UJI (20%)</small><h3 style="color:#0D3E7C;margin:4px 0;">181</h3><small style="color:#0A1F44;">Data uji murni Kendari</small></div>', unsafe_allow_html=True)

    st.markdown("### Distribusi Data Kecelakaan (2023–2026)")
    g1, g2 = st.columns(2)
    with g1:
        df_sev = df_kendari['Label_Keparahan'].value_counts().reset_index()
        df_sev.columns = ['Tingkat Keparahan', 'Jumlah']
        fig_sev = px.pie(
            df_sev, names='Tingkat Keparahan', values='Jumlah', hole=0.45,
            title="1. Proporsi Tingkat Keparahan Kecelakaan",
            color='Tingkat Keparahan',
            color_discrete_map={'Ringan': '#1579E6', 'Sedang': '#5BAFF9', 'Berat': '#0A1F44'}
        )
        fig_sev.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_sev, use_container_width=True)

    with g2:
        df_thn = df_kendari.groupby('Tahun').size().reset_index(name='Jumlah Kejadian')
        df_thn['Tahun'] = df_thn['Tahun'].astype(str)
        fig_thn = px.bar(
            df_thn, x='Tahun', y='Jumlah Kejadian', text='Jumlah Kejadian',
            title="2. Jumlah Kecelakaan Berdasarkan Tahun",
            color_discrete_sequence=['#1579E6']
        )
        fig_thn.update_traces(textposition='outside')
        fig_thn.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_thn, use_container_width=True)

    g3, g4 = st.columns(2)
    with g3:
        df_korban = df_kendari.groupby('Label_Keparahan')['Casualties_Count'].sum().reset_index()
        df_korban.columns = ['Kategori Korban', 'Total Pihak Terlibat']
        fig_korban = px.bar(
            df_korban, x='Kategori Korban', y='Total Pihak Terlibat', text='Total Pihak Terlibat',
            title="3. Distribusi Total Korban / Pihak Terlibat",
            color='Kategori Korban',
            color_discrete_map={'Ringan': '#1579E6', 'Sedang': '#5BAFF9', 'Berat': '#0A1F44'}
        )
        fig_korban.update_traces(textposition='outside')
        fig_korban.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', showlegend=False)
        st.plotly_chart(fig_korban, use_container_width=True)

    with g4:
        top_kec = df_kendari['Kecamatan'].value_counts().head(10).reset_index()
        top_kec.columns = ['Kecamatan', 'Jumlah']
        fig_kec = px.bar(
            top_kec.sort_values('Jumlah'), x='Jumlah', y='Kecamatan', orientation='h', text='Jumlah',
            title="4. 10 Kecamatan dengan Kejadian Terbanyak",
            color_discrete_sequence=['#0D3E7C']
        )
        fig_kec.update_traces(textposition='outside')
        fig_kec.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_kec, use_container_width=True)

def render_eksplorasi_data(df_kendari):
    st.markdown("## 🔍 Eksplorasi Data Kecelakaan (EDA)")
    st.markdown("Gunakan panel penyaring di bawah ini untuk menganalisis pola kecelakaan berdasarkan tahun, wilayah kecamatan, dan tingkat keparahan.")

    f1, f2, f3 = st.columns(3)
    tahun_opsi = ['Semua Tahun'] + sorted(df_kendari['Tahun'].astype(str).unique().tolist())
    kec_opsi = ['Semua Kecamatan'] + sorted(df_kendari['Kecamatan'].dropna().unique().tolist())
    sev_opsi = ['Semua Kategori', 'Ringan', 'Sedang', 'Berat']

    pil_tahun = f1.selectbox("Filter Tahun:", tahun_opsi)
    pil_kec = f2.selectbox("Filter Kecamatan:", kec_opsi)
    pil_sev = f3.selectbox("Filter Tingkat Keparahan:", sev_opsi)

    df_filt = df_kendari.copy()
    if pil_tahun != 'Semua Tahun':
        df_filt = df_filt[df_filt['Tahun'].astype(str) == pil_tahun]
    if pil_kec != 'Semua Kecamatan':
        df_filt = df_filt[df_filt['Kecamatan'] == pil_kec]
    if pil_sev != 'Semua Kategori':
        df_filt = df_filt[df_filt['Label_Keparahan'] == pil_sev]

    st.info(f"Menampilkan **{len(df_filt)} insiden** sesuai kriteria filter yang dipilih.")

    if len(df_filt) == 0:
        st.warning("Tidak ada data yang cocok dengan kombinasi filter tersebut. Silakan ubah pilihan filter.")
        return

    c1, c2 = st.columns(2)
    with c1:
        df_jam = df_filt.groupby('Hour').size().reset_index(name='Jumlah')
        fig_jam = px.area(
            df_jam, x='Hour', y='Jumlah', markers=True,
            title="Pola Waktu Kejadian Berdasarkan Jam (00:00 - 23:00)",
            labels={'Hour': 'Jam Kejadian', 'Jumlah': 'Jumlah Insiden'},
            color_discrete_sequence=['#1579E6']
        )
        fig_jam.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_jam, use_container_width=True)

    with c2:
        map_jln_id = {'Street': 'Jalan Lingkungan', 'Main Road': 'Jalan Utama Kota', 'Highway': 'Jalan Poros / Arteri'}
        df_jln = df_filt['Road Type'].map(map_jln_id).value_counts().reset_index()
        df_jln.columns = ['Jenis Jalan', 'Jumlah']
        fig_jln = px.bar(
            df_jln, x='Jenis Jalan', y='Jumlah', text='Jumlah',
            title="Distribusi Kecelakaan Berdasarkan Jenis Jalan",
            color_discrete_sequence=['#0D3E7C']
        )
        fig_jln.update_traces(textposition='outside')
        fig_jln.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_jln, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        top_k = df_filt['Kecamatan'].value_counts().head(8).index
        df_sub_k = df_filt[df_filt['Kecamatan'].isin(top_k)]
        fig_stack = px.histogram(
            df_sub_k, y='Kecamatan', color='Label_Keparahan', barmode='stack',
            title="Perbandingan Tingkat Keparahan pada Kecamatan Utama",
            color_discrete_map={'Ringan': '#1579E6', 'Sedang': '#5BAFF9', 'Berat': '#0A1F44'}
        )
        fig_stack.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', yaxis={'categoryorder': 'total ascending'})
        st.plotly_chart(fig_stack, use_container_width=True)

    with c4:
        df_col = df_filt['Collision_Type'].value_counts().reset_index()
        df_col.columns = ['Pola Tabrakan', 'Jumlah']
        fig_col = px.bar(
            df_col, x='Pola Tabrakan', y='Jumlah', text='Jumlah',
            title="Distribusi Pola Tabrakan (Collision Type)",
            color_discrete_sequence=['#5BAFF9']
        )
        fig_col.update_traces(textposition='outside')
        fig_col.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_col, use_container_width=True)

    st.markdown("### Matriks Korelasi Spearman antar Variabel")
    import plotly.graph_objects as go
    col_corr1, col_corr2 = st.columns([1.3, 1])
    with col_corr1:
        vars_corr = list(('Time of Day', 'Day of Week', 'Urban/Rural', 'Road Type', 'Number of Vehicles Involved', 'Pedestrians Involved', 'Accident_Severity'))
        z_corr = list((
            list((1.00, 0.05, -0.10, -0.02, -0.05, 0.00, 0.07)),
            list((0.05, 1.00, 0.06, 0.03, 0.03, 0.03, -0.01)),
            list((-0.10, 0.06, 1.00, 0.35, 0.01, -0.01, 0.03)),
            list((-0.02, 0.03, 0.35, 1.00, 0.04, 0.02, 0.05)),
            list((-0.05, 0.03, 0.01, 0.04, 1.00, -0.01, -0.01)),
            list((0.00, 0.03, -0.01, 0.02, -0.01, 1.00, -0.08)),
            list((0.07, -0.01, 0.03, 0.05, -0.01, -0.08, 1.00))
        ))
        fig_corr = go.Figure(data=go.Heatmap(
            z=z_corr, x=vars_corr, y=vars_corr,
            colorscale='RdBu_r', zmin=-1, zmax=1,
            text=z_corr, texttemplate="%{text:.2f}"
        ))
        fig_corr.update_layout(
            title=f"Korelasi Spearman antar Variabel (n = {len(df_kendari)})",
            yaxis=dict(autorange="reversed"),
            height=540,
            paper_bgcolor='rgba(0,0,0,0)'
        )
        st.plotly_chart(fig_corr, use_container_width=True)
    with col_corr2:
        st.markdown(
            '<div class="sys-card" style="margin-top:40px;">'
            '<h4 style="color:#0D3E7C;">Interpretasi Hasil Korelasi</h4>'
            '<ul style="color:#0A1F44; font-size:14px; line-height:1.7;">'
            '<li><b>Bebas Multikolinearitas:</b> Seluruh pasangan variabel independen memiliki nilai korelasi di bawah ambang kritis (|&rho;| &lt; 0,70).</li>'
            '<li><b>Korelasi Tertinggi (0,35):</b> Terjadi antara <i>Urban/Rural</i> dan <i>Road Type</i> yang mencerminkan perbedaan struktur jalan arteri perkotaan dibandingkan koridor pinggiran.</li>'
            '<li><b>Kelayakan Fitur:</b> Keenam fitur dinyatakan independen dan layak digunakan seluruhnya pada pelatihan model.</li>'
            '</ul></div>',
            unsafe_allow_html=True
        )
