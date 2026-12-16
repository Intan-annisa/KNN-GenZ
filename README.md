# Klasifikasi Kesediaan Gen Z Bekerja di Perusahaan dengan Misi Tidak Jelas (KNN)

Final proyek MK Sistem Pendukung Keputusan - UAS Praktikum. KNN ditulis sendiri (native), K = 3.

## Isi
- `KNN_GenZ.ipynb` : notebook (KNN native, evaluasi, 5-Fold, pemilihan K, simpan model)
- `app.py` : aplikasi Streamlit
- `model_knn_native.pkl` : model (data latih ternormalisasi, K, min, max)
- `requirements.txt`

## Data
Kaggle: *Your Career Aspirations of GenZ* (https://www.kaggle.com/datasets/kulturehire/understanding-career-aspirations-of-genz).
Unduh CSV-nya dan taruh di folder yang sama dengan notebook (`Your Career Aspirations of GenZ.csv`). Aplikasi tidak memerlukan CSV.

## Menjalankan aplikasi
```
pip install -r requirements.txt
streamlit run app.py
```

## Hasil utama (K=3)
- Pembagian 188 latih / 47 uji: akurasi 76,60% (baseline 65,96%)
- 5-Fold CV: akurasi 77,02% (baseline 66,81%)

## Pembuat
[Nama] - [NIM] - [Kelas]
