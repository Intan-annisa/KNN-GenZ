# =====================================================================
# APLIKASI PREDIKSI KARIER GEN Z (KNN NATIVE) - versi dua kolom
# Pertanyaan: apakah responden MAU bekerja di perusahaan yang misinya
# tidak jelas? Jawabannya Yes atau No.
# File yang dibutuhkan di folder yang sama: model_knn_native.pkl
# =====================================================================
import pickle
import numpy as np
import pandas as pd
import streamlit as st

# set_page_config harus jadi perintah Streamlit yang PERTAMA
st.set_page_config(page_title="Prediksi Karier Gen Z", page_icon="🎯", layout="wide")


# ---------- 1. Fungsi jarak ----------
def euclidean_distance(xi, yi):
    # Jarak Euclidean = akar dari jumlah kuadrat selisih tiap fitur
    return np.sqrt(np.sum((xi - yi) ** 2))


# ---------- 2. Fungsi KNN ----------
def knn_prediksi(X_train, y_train, x_baru, k):
    # a. hitung jarak responden baru ke SEMUA data latih
    daftar = []
    for i in range(len(X_train)):
        jarak = float(euclidean_distance(x_baru, X_train[i]))
        daftar.append((jarak, i, y_train[i]))   # (jarak, nomor data, label)

    # b. urutkan dari jarak terkecil (paling mirip).
    # key=(jarak, nomor): kalau jarak sama, nomor lebih kecil didahulukan.
    daftar.sort(key=lambda item: (item[0], item[1]))

    # c. ambil K tetangga terdekat
    tetangga = daftar[:k]

    # d. voting: hitung berapa tetangga berlabel No dan berapa Yes
    suara = {}
    for jarak, nomor, label in tetangga:
        suara[label] = suara.get(label, 0) + 1   # .get(label, 0): mulai dari 0 kalau belum ada

    # e. label dengan suara terbanyak jadi prediksi
    prediksi = max(suara, key=suara.get)
    return prediksi, suara, tetangga


# ---------- 3. Baca model ----------
# Model KNN = seluruh data latih + nilai K + nilai min/max untuk normalisasi.
try:
    with open("model_knn_native.pkl", "rb") as f:
        model = pickle.load(f)
except FileNotFoundError:
    st.error("File model_knn_native.pkl tidak ditemukan. Taruh di folder yang sama dengan app.py.")
    st.stop()   # hentikan aplikasi karena tanpa model tidak bisa memprediksi

X_train = np.asarray(model["X_train"], dtype=float)   # fitur data latih (skala 0-1)
y_train = np.asarray(model["y_train"])                # label data latih (Yes/No)
data_min = np.asarray(model["min"], dtype=float)      # nilai terkecil tiap fitur
data_max = np.asarray(model["max"], dtype=float)      # nilai terbesar tiap fitur

# Pilihan jawaban dan kode angkanya (sama dengan Tabel Kategori di Excel)
pilihan_gender = {"Male": 0, "Female": 1}
pilihan_studi = {"Tidak mau kuliah di luar negeri": 0,
                 "Tidak, tapi mau kalau ada yang membiayai": 1,
                 "Mau, dengan biaya sendiri": 2}
pilihan_bertahan = {"Tidak mau bertahan 3 tahun": 0,
                    "Sulit, tapi dicoba kalau perusahaannya cocok": 1,
                    "Mau bertahan 3 tahun atau lebih": 2}
pilihan_misi = {"Tidak mau": 0, "Mau": 1}


# ---------- 4. Tampilan ----------
st.title("🎯 Prediksi Karier Gen Z (KNN)")
st.write("Apakah responden **mau bekerja di perusahaan yang misinya tidak jelas**? "
         "Isi profil di kiri, lalu klik **Prediksi**.")

# Panel samping: pengaturan K dan info singkat
with st.sidebar:
    st.header("Pengaturan")
    # K dibatasi 1-15 dan ganjil (step=2) supaya voting tidak seri
    k = st.slider("K = jumlah tetangga terdekat", 1, 15, 3, step=2)
    st.metric("Jumlah data acuan", len(X_train))
    st.caption("Pengujian di Colab (188 latih / 47 uji, K=3): akurasi 76,60%.")
    st.caption("Data: Kaggle 'Your Career Aspirations of GenZ' (survei di India).")

# Bagi layar jadi dua kolom: kiri untuk form, kanan untuk hasil
kolom_kiri, kolom_kanan = st.columns(2, gap="large")

with kolom_kiri:
    st.subheader("Profil Responden")
    # selectbox menampilkan teks pilihan; kita ubah kembali ke kode angkanya
    x1 = pilihan_gender[st.selectbox("Gender", list(pilihan_gender))]
    x2 = pilihan_studi[st.selectbox("Mau kuliah di luar negeri?", list(pilihan_studi))]
    x3 = pilihan_bertahan[st.selectbox("Mau bertahan 3 tahun di satu perusahaan?", list(pilihan_bertahan))]
    x4 = pilihan_misi[st.selectbox("Mau bekerja di perusahaan yang misinya tidak sesuai tindakannya?", list(pilihan_misi))]
    x5 = st.slider("Kesediaan bekerja di perusahaan yang misinya tidak membawa dampak sosial (1 = sangat tidak mau, 10 = sangat mau)", 1, 10, 5)
    diklik = st.button("Prediksi", type="primary")

with kolom_kanan:
    st.subheader("Hasil")
    if not diklik:
        st.info("Isi profil di kiri, lalu klik **Prediksi**.")
    else:
        # Kumpulkan jawaban jadi satu baris angka
        x_mentah = np.array([x1, x2, x3, x4, x5], dtype=float)

        # Normalisasi min-max: (x - min) / (max - min) -> hasilnya 0 sampai 1.
        # Harus memakai min dan max yang SAMA dengan data latih supaya skalanya cocok.
        x_norm = (x_mentah - data_min) / (data_max - data_min)

        prediksi, suara, tetangga = knn_prediksi(X_train, y_train, x_norm, k)

        # Dua kotak angka besar
        besar1, besar2 = st.columns(2)
        with besar1:
            st.metric("Prediksi", prediksi.upper())
        with besar2:
            st.metric("Menang voting", f"{suara[prediksi]} dari {k}")

        if prediksi == "Yes":
            st.warning("Kemungkinan **MAU** bekerja di perusahaan yang misinya tidak jelas.")
        else:
            st.success("Kemungkinan **TIDAK mau** bekerja di perusahaan yang misinya tidak jelas.")

        st.write(f"Suara dari {k} tetangga terdekat: **No = {suara.get('No', 0)}**, **Yes = {suara.get('Yes', 0)}**")

        # Tabel tetangga: rank 1 = paling mirip dengan responden yang diinput
        st.caption("Responden paling mirip (jarak makin kecil = makin mirip):")
        tabel = pd.DataFrame([
            {"Rank": urutan, "Nomor data": nomor, "Jarak": round(jarak, 4), "Label": label}
            for urutan, (jarak, nomor, label) in enumerate(tetangga, start=1)
        ])
        st.dataframe(tabel, hide_index=True)
