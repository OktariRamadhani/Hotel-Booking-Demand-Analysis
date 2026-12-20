# Hotel Booking Demand Analysis

**Nama:** Oktari Ramadhani

## Deskripsi Proyek
Proyek ini menganalisis data pemesanan hotel dengan pendekatan Exploratory Data Analysis (EDA) untuk memahami pola pemesanan, faktor-faktor yang berkaitan dengan pembatalan reservasi, serta pola permintaan dan harga kamar. Machine Learning (Random Forest) digunakan sebagai analisis lanjutan untuk memverifikasi temuan EDA.

## Link
- Dashboard Streamlit: https://hotel-booking-demand-analysis-q87ovf9vddejjdduyscvgj.streamlit.app/
- Notebook analisis: [ML_Oktari_Ramadhani.ipynb](ML_Oktari_Ramadhani.ipynb)

## Dataset
Dataset yang digunakan adalah Hotel Booking Demand yang berisi informasi pemesanan pada City Hotel dan Resort Hotel di Portugal (119.390 baris, 32 kolom, periode kedatangan Juli 2015 sampai Agustus 2017).

- Sumber: [Kaggle - Hotel Booking Demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand)
- Referensi: Antonio, N., de Almeida, A., & Nunes, L. (2019). Hotel booking demand datasets. *Data in Brief, 22*, 41-49.

## Pertanyaan Bisnis
1. Faktor apa yang paling berkaitan dengan pembatalan booking, dan segmen mana yang paling berisiko tinggi?
2. Bagaimana pola permintaan dan rata-rata ADR per bulan, dan apa perbedaannya antara City Hotel dan Resort Hotel?

## Metode yang Digunakan
- Data wrangling: pemeriksaan dan pembersihan data (duplikat, missing value, nilai tidak logis, inkonsistensi kategori). Data berkurang dari 119.390 menjadi 87.209 baris.
- Exploratory Data Analysis (EDA) untuk memahami karakteristik data.
- Analisis pola pemesanan dan pembatalan hotel.
- Klasifikasi biner dengan Random Forest untuk memprediksi pembatalan reservasi.

## Temuan Utama
- Tingkat pembatalan naik seiring lead time: dari sekitar 8% (0-7 hari) menjadi sekitar 41% (lebih dari 365 hari).
- Segmen Online TA tertinggi (sekitar 35%); City Hotel (30,1%) lebih tinggi daripada Resort Hotel (23,5%).
- Booking dengan harga (ADR) lebih tinggi lebih sering dibatalkan: 18,8% pada kelompok termurah dan 34,5% pada kelompok termahal.
- Deposit Non Refund menunjukkan pembatalan 94,7%, tetapi hanya sekitar 1.000 booking dan sekitar 95% berasal dari Portugal, sehingga ditafsirkan hati-hati.
- Pada 2016, City Hotel memuncak di Agustus, sedangkan Resort Hotel relatif stabil. ADR Resort Hotel sangat musiman (sekitar 47 di Januari hingga sekitar 190 di Agustus).
- Random Forest: akurasi 77,5% (baseline 72,5%) dan recall kelas batal 52%. Fitur paling berpengaruh: `adr` dan `lead_time`.

## Tampilan Dashboard
Dashboard dapat diakses melalui link Streamlit di bagian Link.

(<img width="958" height="468" alt="image" src="https://github.com/user-attachments/assets/a230b83e-665b-40dd-ae71-f3ecfb0aad5a" />
)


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
Hotel-Booking-Demand-Analysis/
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

4. Dashboard akan terbuka melalui browser. Pastikan `hotel_bookings.csv` berada di folder yang sama dengan `dashboard.py`.

## Keterbatasan
- Analisis bulanan memakai data 2016 karena hanya tahun itu yang lengkap Januari-Desember.
- Dataset tidak memiliki ID booking, sehingga sebagian baris duplikat yang dihapus mungkin booking berbeda yang kebetulan identik.
- Seluruh temuan menunjukkan keterkaitan, bukan hubungan sebab-akibat.
- Model dievaluasi dengan satu kali pembagian data dan tanpa tuning parameter.
