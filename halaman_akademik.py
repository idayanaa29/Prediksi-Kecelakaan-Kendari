import streamlit as st

def render_metodologi():
    st.markdown("## 📘 Metodologi & Arsitektur Sistem")
    st.markdown("Tahapan sistematis penelitian yang mengintegrasikan pemodelan klasifikasi *Machine Learning* dengan pencarian jalur tercepat berbasis graf.")

    st.markdown("### A. Alur Tahapan Penelitian")
    alur_steps = [
        ("1. Pengumpulan Dataset", "Mengumpulkan data global dari Kaggle (132.000 insiden) dan data historis Satlantas Polres Kota Kendari periode Januari 2023–Mei 2026."),
        ("2. Pemeriksaan & Pembersihan Data", "Menyatukan catatan multi-baris, menghapus duplikat, mengagregasi per insiden unik (904 kasus), memvalidasi 202 koordinat GPS, serta menganonimkan Nomor LP sesuai UU No. 27 Tahun 2022 (UU PDP)."),
        ("3. Preprocessing & Feature Alignment", "Menyelaraskan 6 fitur utama (Time of Day, Day of Week, Urban/Rural, Road Type, Vehicles Involved, Pedestrians Involved) dan melakukan One-Hot Encoding (18 fitur)."),
        ("4. Pembagian Data Latih & Uji (80:20)", "Membagi data menjadi 80% data latih (5.723 data gabungan) dan 20% data uji murni wilayah Kota Kendari (181 insiden)."),
        ("5. Pelatihan & Tuning Model ML", "Melatih algoritma Decision Tree dan Random Forest menggunakan GridSearchCV serta penyeimbangan bobot kelas (class_weight='balanced')."),
        ("6. Evaluasi Model", "Mengukur dan membandingkan performa kedua model menggunakan metrik Accuracy, Precision, Recall, F1-Score, dan Confusion Matrix."),
        ("7. Pemodelan Graf & Algoritma A*", "Membangun graf berarah jaringan jalan Kota Kendari dari OpenStreetMap (15.813 simpul & 36.687 ruas jalan) dengan heuristik Haversine."),
        ("8. Integrasi & Visualisasi Streamlit", "Menghubungkan keluaran tingkat keparahan model terbaik (Random Forest) ke dalam bobot biaya jalan A* pada aplikasi web interaktif.")
    ]
    for judul, desk in alur_steps:
        st.markdown(f'<div class="stat-card" style="padding:12px 18px;"><b style="color:#324F7B;">{judul}</b><br><span style="color:#334155;font-size:14px;">{desk}</span></div>', unsafe_allow_html=True)

    st.markdown("### B. Penjelasan Tiga Algoritma Inti")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            '<div class="sys-card">'
            '<h4 style="color:#324F7B;">1. Decision Tree</h4>'
            '<p style="color:#334155;font-size:14px;"><b>Pengertian:</b> Algoritma pembelajaran terawasi berbentuk struktur pohon keputusan hierarkis.<br>'
            '<b>Cara Kerja:</b> Memecah dataset berdasarkan fitur paling informatif menggunakan kriteria Gini/Entropy hingga mencapai simpul daun kelas.<br>'
            '<b>Peran:</b> Model <i>baseline</i> yang cepat dan mudah diinterpretasikan aturannya.</p>'
            '</div>', unsafe_allow_html=True
        )
    with c2:
        st.markdown(
            '<div class="sys-card">'
            '<h4 style="color:#324F7B;">2. Random Forest</h4>'
            '<p style="color:#334155;font-size:14px;"><b>Pengertian:</b> Metode <i>ensemble learning</i> yang menggabungkan banyak pohon keputusan (50 pohon).<br>'
            '<b>Cara Kerja:</b> Melatih setiap pohon pada sampel acak (<i>bagging</i>) dan menentukan kelas akhir melalui pemungutan suara mayoritas.<br>'
            '<b>Peran:</b> Model utama penentu tingkat keparahan dengan akurasi tertinggi (81,77%).</p>'
            '</div>', unsafe_allow_html=True
        )
    with c3:
        st.markdown(
            '<div class="sys-card">'
            '<h4 style="color:#324F7B;">3. A* Pathfinding</h4>'
            '<p style="color:#334155;font-size:14px;"><b>Pengertian:</b> Algoritma pencarian jalur terpendek berbasis heuristik pada struktur graf.<br>'
            '<b>Fungsi Heuristik:</b> Menggunakan jarak garis lurus permukaan bumi (<i>Haversine</i>) sebagai estimasi biaya <i>h(n)</i> yang bersifat <i>admissible</i>.<br>'
            '<b>Peran:</b> Menghitung rute respons darurat optimal <i>f(n) = g(n) + h(n)</i>.</p>'
            '</div>', unsafe_allow_html=True
        )

    st.markdown("### C. Diagram Arsitektur Integrasi Sistem")
    st.markdown(
        '<div style="background:#FFFFFF;padding:18px;border-radius:12px;border:2px solid #86A6DE;text-align:center;font-weight:700;color:#324F7B;font-size:15px;">'
        'Dataset (Kaggle + Polres Kendari) &nbsp;➔&nbsp; Preprocessing & Encoding &nbsp;➔&nbsp; '
        'Model ML (DT & RF) &nbsp;➔&nbsp; Prediksi Keparahan &nbsp;➔&nbsp; '
        'Bobot Prioritas A* &nbsp;➔&nbsp; Visualisasi Peta Rute Darurat'
        '</div>', unsafe_allow_html=True
    )

def render_tentang_penelitian():
    st.markdown("## 🎓 Tentang Penelitian")
    st.markdown("Informasi identitas akademik, latar belakang, tujuan penelitian, serta kontribusi terhadap pembangunan berkelanjutan di Kota Kendari.")

    st.markdown(
        '<div class="sys-card" style="margin-bottom:16px;">'
        '<h3 style="color:#324F7B;margin-bottom:6px;">Sistem Prediksi Keparahan Kecelakaan Lalu Lintas dan Penentuan Jalur Respons Darurat Kota Kendari Menggunakan Decision Tree, Random Forest, dan Algoritma A*</h3>'
        '<p style="color:#5067AA;font-weight:600;margin:0;">Program Studi Ilmu Komputer / Teknik Informatika &bull; Universitas Halu Oleo (Kendari)</p>'
        '</div>', unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            '<div class="sys-card">'
            '<h4 style="color:#324F7B;">Latar Belakang & Rumusan Masalah</h4>'
            '<p style="color:#334155;font-size:14px;line-height:1.6;">'
            'Pertumbuhan volume kendaraan di Kota Kendari meningkatkan risiko kecelakaan lalu lintas dengan tingkat keparahan yang beragam. '
            'Keterlambatan identifikasi tingkat keparahan insiden dan pemilihan rute menuju fasilitas kesehatan dapat memperbesar risiko fatalitas korban. '
            'Penelitian ini merumuskan bagaimana mengintegrasikan klasifikasi tingkat keparahan kecelakaan (<i>Decision Tree</i> & <i>Random Forest</i>) '
            'dengan pencarian rute tercepat berbasis graf (<i>Algoritma A*</i>) pada jaringan jalan Kota Kendari.'
            '</p></div>', unsafe_allow_html=True
        )
    with col2:
        st.markdown(
            '<div class="sys-card">'
            '<h4 style="color:#324F7B;">Tujuan & Manfaat Penelitian</h4>'
            '<ul style="color:#334155;font-size:14px;line-height:1.6;">'
            '<li>Membangun model klasifikasi tingkat keparahan kecelakaan yang tervalidasi pada karakteristik lalu lintas Kota Kendari.</li>'
            '<li>Membandingkan kinerja empiris algoritma <i>Decision Tree</i> dan <i>Random Forest</i>.</li>'
            '<li>Mengintegrasikan hasil prediksi keparahan sebagai bobot prioritas jalur respons darurat menggunakan algoritma <i>A*</i>.</li>'
            '<li>Menyediakan prototipe sistem pendukung keputusan berbasis web interaktif bagi pemangku kepentingan terkait.</li>'
            '</ul></div>', unsafe_allow_html=True
        )

    st.markdown("### Keterkaitan dengan Sustainable Development Goals (SDGs)")
    s1, s2 = st.columns(2)
    with s1:
        st.markdown(
            '<div class="stat-card">'
            '<h4 style="color:#324F7B;margin:0 0 6px 0;">SDG 3: Kehidupan Sehat dan Sejahtera</h4>'
            '<p style="color:#334155;font-size:14px;margin:0;">Mendukung <b>Target 3.6</b> untuk mengurangi jumlah kematian dan cedera akibat kecelakaan lalu lintas jalan raya melalui percepatan estimasi tingkat keparahan dan navigasi medis darurat.</p>'
            '</div>', unsafe_allow_html=True
        )
    with s2:
        st.markdown(
            '<div class="stat-card">'
            '<h4 style="color:#324F7B;margin:0 0 6px 0;">SDG 11: Kota dan Permukiman Berkelanjutan</h4>'
            '<p style="color:#334155;font-size:14px;margin:0;">Mendukung <b>Target 11.2</b> dalam menciptakan sistem transportasi perkotaan yang aman, tanggap darurat, dan berbasis analisis data spasial di wilayah Kota Kendari.</p>'
            '</div>', unsafe_allow_html=True
        )

    st.caption("Disclaimer Akademik: Seluruh data kepolisian yang digunakan telah melalui proses anonimisasi sesuai UU No. 27 Tahun 2022 tentang Pelindungan Data Pribadi (UU PDP) dan sistem ini ditujukan murni sebagai simulasi penelitian akademik.")
