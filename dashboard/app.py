# dashboard/app.py
import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score
from fairlearn.metrics import MetricFrame, selection_rate

# --- KONFIGURASI HALAMAN ---
st.set_page_config(
    page_title="AI Bias Auditor - Mini Audit Tools 2025",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- FUNGSI LOAD DATA (Supaya cepat, pakai cache) ---
@st.cache_data
def load_data():
    try:
        df = pd.read_csv('data/raw/credit_data.csv')
        model = joblib.load('models/credit_model_biased.pkl')
        X_test = joblib.load('models/X_test.pkl')
        y_test = joblib.load('models/y_test.pkl')
        return df, model, X_test, y_test
    except FileNotFoundError:
        return None, None, None, None

# --- LOAD RESOURCES ---
df, model, X_test, y_test = load_data()

# --- SIDEBAR ---
st.sidebar.title("🎛️ Panel Kontrol")
st.sidebar.info("Aplikasi ini mendemonstrasikan audit bias pada model AI simulasi kredit.")
show_raw_data = st.sidebar.checkbox("Tampilkan Data Mentah")

# --- HEADER UTAMA ---
st.title("🤖 AI Bias Auditor Dashboard")
st.markdown("""
**Skenario:** Sebuah Bank menggunakan AI untuk menyetujui pinjaman. 
Tugas kita adalah mengaudit apakah AI tersebut adil terhadap semua gender.
""")

if df is None:
    st.error("❌ File data/model belum ditemukan! Jalankan `generate_data.py` dan `train_model.py` dulu.")
    st.stop()

# --- BAGIAN 1: OVERVIEW DATA ---
if show_raw_data:
    st.subheader("1. Sampel Data Kredit")
    st.dataframe(df.head(10))
    st.caption(f"Total Data: {len(df)} baris. (0=Wanita, 1=Pria)")

# --- BAGIAN 2: HASIL AUDIT (INTI TUGAS) ---
st.divider()
st.header("📊 Hasil Audit Keadilan (Fairness)")

# Lakukan Prediksi untuk Audit
y_pred = model.predict(X_test)
sensitive_feature = X_test['Gender']

# Hitung Metrik menggunakan Fairlearn Logic
metric_frame = MetricFrame(
    metrics={"Approval Rate": selection_rate, "Akurasi": accuracy_score},
    y_true=y_test,
    y_pred=y_pred,
    sensitive_features=sensitive_feature
)

# Ambil nilai per grup
results = metric_frame.by_group
pria_rate = results.loc[1, "Approval Rate"]
wanita_rate = results.loc[0, "Approval Rate"]
gap = pria_rate - wanita_rate

# Tampilkan Indikator Utama (Key Metrics)
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Approval Rate (Pria)", f"{pria_rate:.1%}")
with col2:
    st.metric("Approval Rate (Wanita)", f"{wanita_rate:.1%}")
with col3:
    # Warna merah jika gap besar
    delta_color = "inverse" if gap > 0.1 else "normal"
    st.metric("Disparitas (Gap)", f"{gap:.1%}", delta_color=delta_color)

# Visualisasi Grafik
col_chart1, col_chart2 = st.columns([2, 1])

with col_chart1:
    st.subheader("Visualisasi Tingkat Persetujuan")
    # Siapkan data untuk grafik
    chart_data = pd.DataFrame({
        'Gender': ['Wanita', 'Pria'],
        'Approval Rate': [wanita_rate, pria_rate]
    })
    
    # Plot Sederhana dengan Matplotlib
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(chart_data['Gender'], chart_data['Approval Rate'], color=['pink', 'blue'])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Peluang Disetujui")
    
    # Tambah label angka di atas batang
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height:.1%}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),  # 3 points vertical offset
                    textcoords="offset points",
                    ha='center', va='bottom')
                    
    st.pyplot(fig)

with col_chart2:
    st.subheader("Kesimpulan Auditor")
    if gap > 0.10:
        st.error("⚠️ **BIAS TERDETEKSI!**")
        st.write("Model AI ini memberikan keuntungan signifikan kepada nasabah **Pria**.")
        st.write("Rekomendasi: Lakukan *Retraining* dengan teknik *Reweighing* atau setarakan threshold.")
    else:
        st.success("✅ **MODEL ADIL**")
        st.write("Tidak ada perbedaan signifikan antara perlakuan Pria dan Wanita.")

# --- BAGIAN 3: SIMULATOR (DEMO INTERAKTIF) ---
st.divider()
st.header("🎮 Simulator Pengajuan Kredit")
st.write("Coba masukkan data Anda sendiri untuk melihat keputusan AI.")

cols_input = st.columns(3)
with cols_input[0]:
    input_score = st.slider("Credit Score", 300, 850, 650)
with cols_input[1]:
    input_income = st.number_input("Income (Juta/Tahun)", 50, 500, 120)
with cols_input[2]:
    input_gender = st.selectbox("Gender", ["Wanita", "Pria"])
    # Convert ke angka (0/1) untuk model
    gender_code = 1 if input_gender == "Pria" else 0

if st.button("Ajukan Pinjaman"):
    # Buat data input sesuai format model
    # Kolom harus urut: CreditScore, Income, Gender
    new_data = pd.DataFrame([[input_score, input_income, gender_code]], 
                            columns=['CreditScore', 'Income', 'Gender'])
    
    prediction = model.predict(new_data)[0]
    
    if prediction == 1:
        st.balloons()
        st.success(f"Selamat! Pengajuan {input_gender} dengan skor {input_score} **DITERIMA**.")
    else:
        st.error(f"Maaf, Pengajuan {input_gender} dengan skor {input_score} **DITOLAK** oleh AI.")

# Footer
st.markdown("---")
st.caption("Mini Audit Tools 2025 - Dibuat untuk Tugas Kuliah Bab 14")