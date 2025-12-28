# src/train_model.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import joblib # Untuk menyimpan model
import os

def train():
    # 1. Load Data
    print("🔄 Membaca data...")
    # Pastikan file ini ada. Jika error, jalankan generate_data.py dulu
    if not os.path.exists('data/raw/credit_data.csv'):
        print("❌ Error: File data belum ada. Jalankan 'python src/generate_data.py' dulu!")
        return

    df = pd.read_csv('data/raw/credit_data.csv')
    
    # 2. Pisahkan Fitur (X) dan Target (y)
    # Fitur: CreditScore, Income, Gender
    X = df[['CreditScore', 'Income', 'Gender']]
    # Target: LoanApproved
    y = df['LoanApproved']
    
    # 3. Split Data (80% Latihan, 20% Ujian)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 4. Training Model
    # Kita pakai Logistic Regression yang sederhana & cepat
    print("🧠 Sedang melatih model AI...")
    model = LogisticRegression()
    model.fit(X_train, y_train)
    
    # 5. Evaluasi Singkat
    score = model.score(X_test, y_test)
    print(f"📊 Akurasi Model: {score:.2f}")
    
    # 6. Simpan Model & Data Test
    # Kita simpan X_test juga untuk dipakai simulasi di dashboard nanti
    os.makedirs('models', exist_ok=True)
    
    joblib.dump(model, 'models/credit_model_biased.pkl')
    joblib.dump(X_test, 'models/X_test.pkl')
    joblib.dump(y_test, 'models/y_test.pkl')
    
    print("✅ Model tersimpan di: models/credit_model_biased.pkl")

if __name__ == "__main__":
    train()