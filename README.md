# Hotel Booking Demand Analysis

## Deskripsi Proyek
Proyek ini bertujuan untuk menganalisis data pemesanan hotel menggunakan pendekatan Data Mining dan Machine Learning. Analisis dilakukan untuk memahami pola pemesanan, faktor-faktor yang berkaitan dengan pembatalan reservasi, serta membangun model prediksi pembatalan hotel.

## Dataset
Dataset yang digunakan adalah Hotel Booking Demand yang berisi informasi pemesanan pada City Hotel dan Resort Hotel.

## Metode yang Digunakan
- Data Cleaning untuk membersihkan dan mempersiapkan data.
- Exploratory Data Analysis (EDA) untuk memahami karakteristik data.
- Analisis pola pemesanan dan pembatalan hotel.
- Random Forest untuk memprediksi kemungkinan pembatalan reservasi.

## Teknologi
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit

## Struktur Folder
```text
ML_Oktari_Ramadhani/
├── dashboard.py
├── hotel_bookings.csv
├── ML_Oktari_Ramadhani.ipynb
├── requirements.txt
└── README.md
```

## Cara Menjalankan Dashboard

1. Pastikan Python sudah terinstal.
2. Instal library yang dibutuhkan:

```bash
pip install -r requirements.txt
```

3. Jalankan dashboard menggunakan perintah:

```bash
streamlit run dashboard.py
```

4. Dashboard akan terbuka melalui browser.

## Hasil Proyek
Proyek ini menghasilkan dashboard interaktif yang menampilkan hasil analisis data pemesanan hotel, visualisasi data, serta evaluasi model Machine Learning menggunakan Random Forest.
