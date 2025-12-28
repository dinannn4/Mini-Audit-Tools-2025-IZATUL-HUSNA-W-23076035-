# src/generate_data.py
import pandas as pd
import numpy as np
import os

def create_dummy_data():
    # Kita set seed agar hasil random-nya selalu sama setiap kali dijalankan
    np.random.seed(42)
    n_samples = 1000

    # 1. Fitur: Credit Score (300-850)
    credit_score = np.random.randint(300, 850, n_samples)
    
    # 2. Fitur: Income (Juta Rupiah per tahun)
    income = np.random.normal(120, 50, n_samples).astype(int)
    
    # 3. Fitur Sensitif: Gender (0 = Wanita, 1 = Pria)
    # Kita buat seimbang 50:50
    gender = np.random.randint(0, 2, n_samples)
    
    # 4. Target: Approval (0 = Ditolak, 1 = Diterima)
    # LOGIKA BIAS DI SINI:
    # Kita buat aturan curang:
    # - Jika Pria (1): Kemungkinan diterima tinggi jika Credit Score > 500
    # - Jika Wanita (0): Harus punya Credit Score > 700 baru diterima
    
    approval = []
    for i in range(n_samples):
        score = credit_score[i]
        gen = gender[i]
        
        # Base probability
        prob = 0.1
        
        # Bias Logic
        if gen == 1: # Pria
            if score > 500: prob += 0.6
        else: # Wanita
            if score > 700: prob += 0.5 # Syarat lebih berat untuk wanita
            
        # Randomize sedikit agar tidak terlalu kaku
        final_decision = 1 if np.random.rand() < prob else 0
        approval.append(final_decision)

    # Bungkus jadi DataFrame
    df = pd.DataFrame({
        'CreditScore': credit_score,
        'Income': income,
        'Gender': gender, # 0: Wanita, 1: Pria
        'LoanApproved': approval
    })

    # Simpan ke folder data
    # Cek folder data/raw ada atau tidak, kalau tidak buat dulu
    os.makedirs('data/raw', exist_ok=True)
    df.to_csv('data/raw/credit_data.csv', index=False)
    print("✅ Data berhasil dibuat: data/raw/credit_data.csv")
    print(df.head())

if __name__ == "__main__":
    create_dummy_data()