
from pathlib import Path
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

st.set_page_config(
    page_title="Hotel Booking Demand Analysis",
    page_icon="🏨",
    layout="wide"
)

sns.set_theme(style="whitegrid")

st.title("🏨 Hotel Booking Demand Analysis")

st.write(
    "Dashboard ini menyajikan analisis data Hotel Booking Demand "
    "untuk memahami karakteristik pemesanan, faktor pembatalan booking, "
    "pola permintaan hotel, serta perubahan harga kamar."
)

st.caption("Proyek Analisis Data | Oktari Ramadhani")

@st.cache_data
def load_data():
    return pd.read_csv(Path(__file__).parent / "hotel_bookings.csv")

df = load_data()

df_clean = df.copy()

jumlah_data_awal = len(df_clean)
jumlah_kolom_awal = len(df_clean.columns)
jumlah_duplikat_awal = df_clean.duplicated().sum()
missing_awal = df_clean.isnull().sum().sum()
cancellation_awal = df_clean["is_canceled"].mean() * 100

df_clean = df_clean.drop_duplicates()

df_clean = df_clean.drop(columns=["company"])

df_clean["agent"] = df_clean["agent"].fillna(0).astype(int)
df_clean["children"] = df_clean["children"].fillna(0).astype(int)
df_clean["country"] = df_clean["country"].fillna("Unknown")

df_clean["meal"] = df_clean["meal"].replace("Undefined", "SC")

tamu = (
    df_clean["adults"]
    + df_clean["children"]
    + df_clean["babies"]
)

df_clean = df_clean[tamu > 0]

df_clean = df_clean[df_clean["adults"] <= 10]

df_clean = df_clean[
    (df_clean["adr"] >= 0) &
    (df_clean["adr"] < 5000)
]

df_clean["reservation_status_date"] = pd.to_datetime(
    df_clean["reservation_status_date"]
)

df_clean["arrival_date"] = pd.to_datetime(
    df_clean["arrival_date_year"].astype(str)
    + "-"
    + df_clean["arrival_date_month"]
    + "-"
    + df_clean["arrival_date_day_of_month"].astype(str),
    format="%Y-%B-%d"
)

df_clean["total_nights"] = (
    df_clean["stays_in_weekend_nights"]
    + df_clean["stays_in_week_nights"]
)

df_clean = (
    df_clean.drop_duplicates()
    .reset_index(drop=True)
)

jumlah_data_bersih = len(df_clean)
jumlah_kolom_bersih = len(df_clean.columns)
jumlah_data_dihapus = jumlah_data_awal - jumlah_data_bersih
missing_akhir = df_clean.isnull().sum().sum()
duplikat_akhir = df_clean.duplicated().sum()

cancellation_rate = df_clean["is_canceled"].mean() * 100
average_adr = df_clean["adr"].mean()
jumlah_hotel = df_clean["hotel"].nunique()

df_clean["lead_group"] = pd.cut(
    df_clean["lead_time"],
    bins=[-1, 7, 30, 90, 180, 365, 800],
    labels=["0-7", "8-30", "31-90", "91-180", "181-365", ">365"]
)

st.header("1. Informasi Dataset")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Data Awal", f"{jumlah_data_awal:,}")

with col2:
    st.metric("Data Setelah Cleaning", f"{jumlah_data_bersih:,}")

with col3:
    st.metric("Data Dihapus", f"{jumlah_data_dihapus:,}")

st.caption(
    f"Jumlah kolom awal: {jumlah_kolom_awal} | "
    f"Jumlah kolom setelah cleaning: {jumlah_kolom_bersih}"
)

with st.expander("Detail Pemeriksaan Data"):
    col1, col2 = st.columns(2)

    with col1:
        st.write("Sebelum Cleaning")
        st.write(f"Duplikasi: {jumlah_duplikat_awal:,}")
        st.write(f"Missing Value: {missing_awal:,}")
        st.write(f"Cancellation Rate: {cancellation_awal:.2f}%")

    with col2:
        st.write("Setelah Cleaning")
        st.write(f"Duplikasi: {duplikat_akhir:,}")
        st.write(f"Missing Value: {missing_akhir:,}")
        st.write(f"Cancellation Rate: {cancellation_rate:.2f}%")

st.subheader("Preview Dataset")

st.dataframe(
    df_clean.head(10),
    use_container_width=True
)

st.header("2. Ringkasan Statistik Booking")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Total Booking", f"{jumlah_data_bersih:,}")

with col2:
    st.metric("Cancellation Rate", f"{cancellation_rate:.2f}%")

with col3:
    st.metric("Jumlah Tipe Hotel", jumlah_hotel)

with col4:
    st.metric("Average ADR", f"${average_adr:.2f}")

st.divider()

st.header("3. Exploratory Data Analysis")

st.subheader("3.1 Tingkat Pembatalan berdasarkan Lead Time")

lead_cancel = (
    df_clean.groupby("lead_group", observed=True)["is_canceled"]
    .mean() * 100
)

fig, ax = plt.subplots(figsize=(10, 5))

sns.barplot(
    x=lead_cancel.index,
    y=lead_cancel.values,
    color="steelblue",
    ax=ax
)

ax.set_title("Tingkat Pembatalan berdasarkan Lead Time")
ax.set_xlabel("Lead Time (Hari)")
ax.set_ylabel("Tingkat Pembatalan (%)")

plt.tight_layout()
st.pyplot(fig)
plt.close(fig)

st.info(
    f"Tingkat pembatalan terendah terjadi pada kelompok "
    f"0-7 hari sebesar {lead_cancel.loc['0-7']:.2f}%, "
    f"sedangkan tertinggi pada kelompok lebih dari 365 hari "
    f"sebesar {lead_cancel.loc['>365']:.2f}%."
)

st.subheader("3.2 Tingkat Pembatalan berdasarkan Market Segment")

data_seg = df_clean[
    df_clean["market_segment"] != "Undefined"
]

segment_cancel = (
    data_seg.groupby("market_segment")["is_canceled"]
    .mean() * 100
).sort_values()

fig, ax = plt.subplots(figsize=(10, 5))

sns.barplot(
    x=segment_cancel.values,
    y=segment_cancel.index,
    color="coral",
    ax=ax
)

ax.set_title("Tingkat Pembatalan berdasarkan Market Segment")
ax.set_xlabel("Tingkat Pembatalan (%)")
ax.set_ylabel("Market Segment")

plt.tight_layout()
st.pyplot(fig)
plt.close(fig)

st.info(
    f"Market segment dengan tingkat pembatalan tertinggi "
    f"adalah {segment_cancel.idxmax()} sebesar "
    f"{segment_cancel.max():.2f}%. Kategori Undefined "
    f"dikeluarkan karena hanya memiliki "
    f"{(df_clean['market_segment'] == 'Undefined').sum()} booking."
)

st.subheader("3.3 Tingkat Pembatalan berdasarkan Deposit Type")

deposit_cancel = (
    df_clean.groupby("deposit_type")["is_canceled"]
    .mean() * 100
)

deposit_count = df_clean["deposit_type"].value_counts()

fig, ax = plt.subplots(figsize=(9, 5))

sns.barplot(
    x=deposit_cancel.index,
    y=deposit_cancel.values,
    color="darkorange",
    ax=ax
)

ax.set_title("Tingkat Pembatalan berdasarkan Deposit Type")
ax.set_xlabel("Deposit Type")
ax.set_ylabel("Tingkat Pembatalan (%)")

plt.tight_layout()
st.pyplot(fig)
plt.close(fig)

deposit_summary = pd.DataFrame({
    "Jumlah Booking": deposit_count,
    "Tingkat Pembatalan (%)": deposit_cancel
})

st.dataframe(
    deposit_summary.round(2),
    use_container_width=True
)

nr = df_clean[
    df_clean["deposit_type"] == "Non Refund"
]

negara_nr = nr["country"].value_counts()
persentase_prt = (
    negara_nr.get("PRT", 0) / len(nr) * 100
)

st.info(
    f"Non Refund memiliki tingkat pembatalan "
    f"{deposit_cancel.loc['Non Refund']:.2f}% "
    f"dari {len(nr):,} booking. Sebanyak "
    f"{negara_nr.get('PRT', 0):,} booking "
    f"({persentase_prt:.2f}%) berasal dari Portugal (PRT)."
)

st.write("Lima negara dengan jumlah booking Non Refund terbanyak:")

negara_summary = (
    nr.groupby("country")["is_canceled"]
    .agg(["count", "mean"])
    .sort_values("count", ascending=False)
    .head(5)
    .rename(columns={
        "count": "Jumlah Booking",
        "mean": "Tingkat Pembatalan"
    })
)

negara_summary["Tingkat Pembatalan"] *= 100

st.dataframe(
    negara_summary.round(2),
    use_container_width=True
)

st.subheader("3.4 Tingkat Pembatalan berdasarkan Hotel Type")

hotel_cancel = (
    df_clean.groupby("hotel")["is_canceled"]
    .mean() * 100
)

fig, ax = plt.subplots(figsize=(8, 5))

sns.barplot(
    x=hotel_cancel.index,
    y=hotel_cancel.values,
    color="seagreen",
    ax=ax
)

ax.set_title("Tingkat Pembatalan berdasarkan Hotel Type")
ax.set_xlabel("Hotel Type")
ax.set_ylabel("Tingkat Pembatalan (%)")

plt.tight_layout()
st.pyplot(fig)
plt.close(fig)

st.info(
    f"{hotel_cancel.idxmax()} memiliki tingkat pembatalan "
    f"tertinggi sebesar {hotel_cancel.max():.2f}%, "
    f"sedangkan {hotel_cancel.idxmin()} sebesar "
    f"{hotel_cancel.min():.2f}%."
)

st.subheader("3.5 Tingkat Pembatalan berdasarkan Customer Type")

customer_cancel = (
    df_clean.groupby("customer_type")["is_canceled"]
    .mean() * 100
).sort_values()

fig, ax = plt.subplots(figsize=(9, 5))

sns.barplot(
    x=customer_cancel.values,
    y=customer_cancel.index,
    color="teal",
    ax=ax
)

ax.set_title("Tingkat Pembatalan berdasarkan Customer Type")
ax.set_xlabel("Tingkat Pembatalan (%)")
ax.set_ylabel("Customer Type")

plt.tight_layout()
st.pyplot(fig)
plt.close(fig)

st.info(
    f"Customer type dengan tingkat pembatalan tertinggi "
    f"adalah {customer_cancel.idxmax()} sebesar "
    f"{customer_cancel.max():.2f}%."
)

st.subheader("3.6 Tingkat Pembatalan berdasarkan Kelompok ADR")

adr_tmp = df_clean[
    df_clean["adr"] > 0
].copy()

adr_tmp["adr_group"] = pd.qcut(
    adr_tmp["adr"],
    4,
    labels=[
        "Q1 (termurah)",
        "Q2",
        "Q3",
        "Q4 (termahal)"
    ]
)

adr_rate = (
    adr_tmp.groupby("adr_group", observed=True)["is_canceled"]
    .mean() * 100
)

fig, ax = plt.subplots(figsize=(10, 5))

sns.barplot(
    x=adr_rate.index,
    y=adr_rate.values,
    color="mediumpurple",
    ax=ax
)

ax.set_title("Tingkat Pembatalan berdasarkan Kelompok ADR")
ax.set_xlabel("Kelompok ADR")
ax.set_ylabel("Tingkat Pembatalan (%)")

plt.tight_layout()
st.pyplot(fig)
plt.close(fig)

st.info(
    f"Tingkat pembatalan tertinggi terdapat pada "
    f"{adr_rate.idxmax()} sebesar {adr_rate.max():.2f}%, "
    f"sedangkan terendah pada {adr_rate.idxmin()} "
    f"sebesar {adr_rate.min():.2f}%."
)

st.divider()

st.header("4. Analisis Pola Booking dan ADR Bulanan")

st.write(
    "Analisis menggunakan data tahun 2016 dengan memisahkan "
    "City Hotel dan Resort Hotel. Booking yang dihitung adalah "
    "booking yang tidak dibatalkan."
)

bulan = [
    "January", "February", "March", "April",
    "May", "June", "July", "August",
    "September", "October", "November", "December"
]

d16 = df_clean[
    (df_clean["arrival_date_year"] == 2016) &
    (df_clean["is_canceled"] == 0)
].copy()

booking = (
    d16.groupby(
        ["arrival_date_month", "hotel"]
    )
    .size()
    .unstack()
    .reindex(bulan)
)

valid = d16[
    (d16["adr"] > 0) &
    (d16["total_nights"] > 0)
]

adr_monthly = (
    valid.groupby(
        ["arrival_date_month", "hotel"]
    )["adr"]
    .mean()
    .unstack()
    .reindex(bulan)
)

st.subheader("4.1 Jumlah Booking Tidak Dibatalkan per Bulan Tahun 2016")

fig, ax = plt.subplots(figsize=(12, 5))

booking.plot(
    ax=ax,
    marker="o"
)

ax.set_title(
    "Jumlah Booking Tidak Dibatalkan per Bulan (2016)"
)
ax.set_xlabel("Bulan")
ax.set_ylabel("Jumlah Booking")
ax.set_xticks(range(12))
ax.set_xticklabels([b[:3] for b in bulan])
ax.legend(title="Hotel Type")

plt.tight_layout()
st.pyplot(fig)
plt.close(fig)

st.subheader("4.2 Rata-rata ADR per Bulan Tahun 2016")

fig, ax = plt.subplots(figsize=(12, 5))

adr_monthly.plot(
    ax=ax,
    marker="o"
)

ax.set_title("Rata-rata ADR per Bulan (2016)")
ax.set_xlabel("Bulan")
ax.set_ylabel("Rata-rata ADR")
ax.set_xticks(range(12))
ax.set_xticklabels([b[:3] for b in bulan])
ax.legend(title="Hotel Type")

plt.tight_layout()
st.pyplot(fig)
plt.close(fig)

st.subheader("Ringkasan Data Bulanan")

st.write("Jumlah booking tidak dibatalkan:")

st.dataframe(
    booking,
    use_container_width=True
)

st.write("Rata-rata ADR:")

st.dataframe(
    adr_monthly.round(2),
    use_container_width=True
)

st.subheader("Insight Booking dan ADR Bulanan")

for hotel in ["City Hotel", "Resort Hotel"]:
    booking_hotel = booking[hotel].dropna()
    adr_hotel = adr_monthly[hotel].dropna()

    st.info(
        f"{hotel}: jumlah booking tertinggi terjadi pada "
        f"{booking_hotel.idxmax()} sebanyak "
        f"{booking_hotel.max():,.0f} booking dan terendah "
        f"pada {booking_hotel.idxmin()} sebanyak "
        f"{booking_hotel.min():,.0f} booking."
    )

    st.info(
        f"{hotel}: ADR tertinggi terjadi pada "
        f"{adr_hotel.idxmax()} sebesar "
        f"${adr_hotel.max():.2f} dan terendah pada "
        f"{adr_hotel.idxmin()} sebesar "
        f"${adr_hotel.min():.2f}."
    )

st.divider()

st.header("5. Analisis Lanjutan: Prediksi Pembatalan dengan Random Forest")

st.write(
    "Random Forest digunakan untuk memprediksi pembatalan booking "
    "berdasarkan sembilan fitur yang telah ditentukan dalam notebook."
)

fitur = [
    "lead_time",
    "hotel",
    "deposit_type",
    "market_segment",
    "previous_cancellations",
    "adr",
    "total_of_special_requests",
    "required_car_parking_spaces",
    "customer_type"
]

ml = df_clean[
    df_clean["market_segment"] != "Undefined"
].copy()

X = pd.get_dummies(
    ml[fitur],
    drop_first=True
)

y = ml["is_canceled"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

@st.cache_resource
def train_model(X_train, y_train):
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    return model

rf = train_model(
    X_train,
    y_train
)

y_pred = rf.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(
    y_test,
    y_pred,
    zero_division=0
)
recall = recall_score(
    y_test,
    y_pred,
    zero_division=0
)
f1 = f1_score(
    y_test,
    y_pred,
    zero_division=0
)

baseline = max(
    y_test.mean(),
    1 - y_test.mean()
)

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Accuracy", f"{accuracy * 100:.2f}%")

with col2:
    st.metric("Precision", f"{precision * 100:.2f}%")

with col3:
    st.metric("Recall", f"{recall * 100:.2f}%")

with col4:
    st.metric("F1-Score", f"{f1 * 100:.2f}%")

st.write(f"Akurasi baseline: {baseline * 100:.2f}%")
st.write(f"Akurasi Random Forest: {accuracy * 100:.2f}%")

st.subheader("5.1 Classification Report")

report = classification_report(
    y_test,
    y_pred,
    target_names=["Tidak Batal", "Batal"],
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).transpose()

st.dataframe(
    report_df.round(3),
    use_container_width=True
)

st.subheader("5.2 Confusion Matrix")

cm = confusion_matrix(
    y_test,
    y_pred
)

fig, ax = plt.subplots(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Tidak Batal", "Batal"],
    yticklabels=["Tidak Batal", "Batal"],
    ax=ax
)

ax.set_xlabel("Prediksi Model")
ax.set_ylabel("Data Aktual")
ax.set_title("Confusion Matrix Random Forest")

plt.tight_layout()
st.pyplot(fig)
plt.close(fig)

st.subheader("5.3 Sepuluh Fitur Paling Berpengaruh")

importance = (
    pd.Series(
        rf.feature_importances_,
        index=X.columns
    )
    .sort_values(ascending=False)
    .head(10)
    .sort_values()
)

fig, ax = plt.subplots(figsize=(10, 6))

sns.barplot(
    x=importance.values,
    y=importance.index,
    color="steelblue",
    ax=ax
)

ax.set_title(
    "10 Fitur Paling Berpengaruh terhadap Pembatalan"
)
ax.set_xlabel("Feature Importance")
ax.set_ylabel("Fitur")

plt.tight_layout()
st.pyplot(fig)
plt.close(fig)

fitur_teratas = importance.sort_values(ascending=False)

st.info(
    f"Dua fitur dengan feature importance tertinggi adalah "
    f"{fitur_teratas.index[0]} ({fitur_teratas.iloc[0]:.3f}) "
    f"dan {fitur_teratas.index[1]} ({fitur_teratas.iloc[1]:.3f}). "
    f"Model menghasilkan accuracy {accuracy * 100:.2f}% dan "
    f"recall kelas pembatalan {recall * 100:.2f}%. "
    "Feature importance menunjukkan kontribusi fitur terhadap "
    "prediksi, bukan hubungan sebab-akibat."
)

st.warning(
    "Nilai recall menunjukkan bahwa model masih belum "
    "mendeteksi seluruh booking yang sebenarnya dibatalkan."
)

st.divider()

st.header("6. Kesimpulan")

st.write(
    f"""
    Berdasarkan hasil analisis data Hotel Booking Demand,
    diperoleh beberapa temuan utama:

    1. Tingkat pembatalan meningkat seiring dengan semakin
       panjangnya lead time pemesanan. Kelompok lead time
       lebih dari 365 hari memiliki tingkat pembatalan
       {lead_cancel.loc['>365']:.2f}%, sedangkan kelompok
       0-7 hari sebesar {lead_cancel.loc['0-7']:.2f}%.

    2. Online TA merupakan market segment dengan tingkat
       pembatalan tertinggi setelah kategori Undefined
       dikeluarkan dari analisis, yaitu sebesar
       {segment_cancel.max():.2f}%.

    3. City Hotel memiliki tingkat pembatalan lebih tinggi
       dibandingkan Resort Hotel, masing-masing sebesar
       {hotel_cancel.loc['City Hotel']:.2f}% dan
       {hotel_cancel.loc['Resort Hotel']:.2f}%.

    4. Deposit Non Refund memiliki tingkat pembatalan
       {deposit_cancel.loc['Non Refund']:.2f}%. Sebagian besar
       booking Non Refund berasal dari Portugal, sehingga
       karakteristik data kategori ini perlu diperhatikan.

    5. Kelompok ADR Q4 (termahal) memiliki tingkat pembatalan
       {adr_rate.loc['Q4 (termahal)']:.2f}%, lebih tinggi
       dibandingkan Q1 (termurah) sebesar
       {adr_rate.loc['Q1 (termurah)']:.2f}%.

    6. Pada tahun 2016, jumlah booking City Hotel tertinggi
       terjadi pada Agustus sebanyak
       {booking.loc['August', 'City Hotel']:,.0f} booking.
       ADR Resort Hotel tertinggi terjadi pada Agustus sebesar
       ${adr_monthly.loc['August', 'Resort Hotel']:.2f},
       sedangkan ADR City Hotel tertinggi terjadi pada
       September sebesar
       ${adr_monthly.loc['September', 'City Hotel']:.2f}.

    7. Random Forest menghasilkan accuracy sebesar
       {accuracy * 100:.2f}% dan recall kelas pembatalan
       sebesar {recall * 100:.2f}%. Hasil feature importance
       menunjukkan bahwa ADR dan lead time merupakan dua
       fitur yang paling berpengaruh dalam prediksi model.
    """
)

st.divider()

st.caption(
    "Hotel Booking Demand Analysis | Oktari Ramadhani"
)
