# src/auditor.py
import pandas as pd
import joblib
from fairlearn.metrics import MetricFrame, selection_rate, count
from sklearn.metrics import accuracy_score

def run_audit():
    print("🕵️‍♂️  MEMULAI AUDIT AI...\n")

    # 1. Load Model & Data Test yang disimpan kemarin
    try:
        model = joblib.load('models/credit_model_biased.pkl')
        X_test = joblib.load('models/X_test.pkl')
        y_test = joblib.load('models/y_test.pkl')
    except FileNotFoundError:
        print("❌ Error: File model/data tidak ditemukan. Jalankan train_model.py dulu!")
        return

    # 2. Lakukan Prediksi (Apa kata AI?)
    y_pred = model.predict(X_test)

    # 3. Definisikan Fitur Sensitif (Gender)
    # Di data dummy kita: 0 = Wanita, 1 = Pria
    sensitive_feature = X_test['Gender']

    # 4. Gunakan Fairlearn untuk hitung metrik per grup
    # MetricFrame adalah alat ajaib dari Fairlearn yang memecah metrik berdasarkan grup
    metric_frame = MetricFrame(
        metrics={
            "Akurasi": accuracy_score,
            "Approval Rate (Selection Rate)": selection_rate,
            "Jumlah Sampel": count
        },
        y_true=y_test,
        y_pred=y_pred,
        sensitive_features=sensitive_feature
    )

    # 5. Tampilkan Hasil Keseluruhan
    print("--- HASIL ANALISIS GLOBAL ---")
    print(f"Akurasi Total: {metric_frame.overall['Akurasi']:.2%}")
    print(f"Rata-rata Approval: {metric_frame.overall['Approval Rate (Selection Rate)']:.2%}")
    print("\n")

    # 6. Tampilkan Hasil Per Grup (Pria vs Wanita)
    print("--- HASIL ANALISIS PER GRUP (GENDER) ---")
    # Kita ubah index 0/1 jadi label Wanita/Pria agar mudah dibaca
    results = metric_frame.by_group.copy()
    results.index = ['Wanita', 'Pria'] 
    
    print(results)
    print("\n")

    # 7. Cek Disparitas (Kesenjangan)
    pria_rate = results.loc['Pria', 'Approval Rate (Selection Rate)']
    wanita_rate = results.loc['Wanita', 'Approval Rate (Selection Rate)']
    gap = pria_rate - wanita_rate

    print("--- KESIMPULAN BIAS ---")
    print(f"Approval Rate Pria   : {pria_rate:.2%}")
    print(f"Approval Rate Wanita : {wanita_rate:.2%}")
    print(f"GAP (Kesenjangan)    : {gap:.2%}")

    if gap > 0.10: # Jika gap lebih dari 10%
        print("⚠️  STATUS: TERDETEKSI BIAS TINGGI! AI lebih menguntungkan Pria.")
    else:
        print("✅ STATUS: AMAN. AI cukup adil.")

if __name__ == "__main__":
    run_audit()