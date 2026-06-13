import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import random

# Library Preprocessing & Evaluasi (Scikit-Learn)
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# Library Deep Learning (TensorFlow Keras)
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.optimizers import Adam

# --- Konfigurasi Awal Halaman Dashboard ---
st.set_page_config(page_title="Smart Sprinkler Kangkung", layout="wide")

st.title("🌱 Komparasi Machine Learning: ANN vs KNN")
st.subheader("Klasifikasi Status Pompa Penyiraman Tanaman Ipomoea reptans Poir.")

# --- SIDEBAR: MANAJEMEN DATA & CONTROL ---
st.sidebar.header("📁 Manajemen Dataset")
uploaded_file = st.sidebar.file_uploader("Unggah file csv", type=["csv"])

# --- Fungsi untuk Menetapkan Seed agar Reproduksibel (Sesuai Colab) ---
def set_reproducibility_seeds(seed_value=42):
    os.environ['PYTHONHASHSEED'] = str(seed_value)
    random.seed(seed_value)
    np.random.seed(seed_value)
    tf.random.set_seed(seed_value)

required_columns = {'soil_moisture', 'temperature', 'air_humidity', 'pump_data'}

if uploaded_file is not None:
    # Memanggil penetapan seed sebelum proses modeling
    set_reproducibility_seeds(42)
    
    # 1. Membaca Data dengan pemisah Semicolon (;)
    try:
        df = pd.read_csv(uploaded_file, sep=';')
    except Exception:
        st.sidebar.error("Gagal membaca file CSV. Pastikan file Anda menggunakan pemisah ';' atau format CSV yang valid.")
        st.stop()
    
    # 2. Standarisasi nama kolom menjadi lowercase & underscore
    df.columns = df.columns.str.lower().str.replace(" ", "_")
    
    if not required_columns.issubset(set(df.columns)):
        missing = required_columns - set(df.columns)
        st.sidebar.error(f"Kolom yang dibutuhkan tidak ditemukan: {', '.join(sorted(missing))}.")
        st.stop()
    
    # Simpan statistik sebelum pembersihan untuk info dashboard
    total_awal = len(df)
    
    # 3. Prapemrosesan Angka (Sesuai Persis dengan Skrip Google Colab Anda)
    # Menghapus titik teks dan langsung mengubahnya menjadi format angka numerik
    df['soil_moisture'] = pd.to_numeric(df['soil_moisture'].astype(str).str.replace('.', '', regex=False), errors='coerce')
    df['temperature'] = pd.to_numeric(df['temperature'].astype(str).str.replace('.', '', regex=False), errors='coerce')
    df['air_humidity'] = pd.to_numeric(df['air_humidity'].astype(str).str.replace('.', '', regex=False), errors='coerce')
    
    # 4. Pembersihan Data Hilang (Missing Value) & Duplikasi (Sesuai Skrip Colab)
    df.dropna(inplace=True)
    df.drop_duplicates(inplace=True)
    total_akhir = len(df)

    # Proteksi berlapis jika data kosong agar tidak memicu error internal kembar
    if total_akhir == 0:
        st.error("❌ **Error Utama:** Data kosong setelah dibersihkan. Pastikan file yang Anda masukkan adalah berkas CSV asli yang belum dimodifikasi oleh software Excel luar.")
        st.stop()

    # ==================== TAMPILAN UTAMA: EKSPLORASI DATA ====================
    st.header("📊 Analisis Eksplorasi Data & Sensor")
    
    col_preview, col_metrics = st.columns([4, 3])
    with col_preview:
        st.write("### 📝 Pratinjau Dataset (20 Baris)")
        display_df = df.head(20).copy()
        display_df.index = range(1, len(display_df) + 1)
        st.dataframe(display_df)
        
    with col_metrics:
        st.write("### 📈 Ringkasan Informasi Data")
        st.info(f"**Total Data Berhasil Dimuat:** {total_akhir} Baris (Dibersihkan dari {total_awal - total_akhir} baris duplikat/kosong).")
        st.write(f"- **Fitur Input (X):** `soil_moisture`, `temperature`, `air_humidity`")
        st.write(f"- **Target Label (Y):** `pump_data` (0: Pompa Mati, 1: Pompa Menyala)")

    # Grafik Visualisasi EDA
    st.markdown("---")
    col_graph1, col_graph2 = st.columns(2)
    with col_graph1:
        st.write("### 📉 Distribusi Kelas Status Pompa")
        fig_pump, ax_pump = plt.subplots(figsize=(6, 3.5))
        sns.countplot(x='pump_data', data=df, ax=ax_pump, palette='Set2')
        ax_pump.set_xticklabels(['Mati (0)', 'Siram (1)'])
        ax_pump.set_ylabel("Jumlah Baris")
        st.pyplot(fig_pump)
        
    with col_graph2:
        st.write("### 🌡️ Peta Korelasi Matriks Sensor")
        fig_corr, ax_corr = plt.subplots(figsize=(6, 3.5))
        sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt='.2f', ax=ax_corr)
        st.pyplot(fig_corr)

    # ==================== PERSIAPAN DAN PEMBAGIAN DATASET ====================
    X = df[['soil_moisture', 'temperature', 'air_humidity']]
    y = df['pump_data']
    
    # Normalisasi Menggunakan MinMaxScaler (Sesuai Colab)
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Split Data Uji 20% & Latih 80% dengan Random State 42 (Sesuai Colab)
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

    # Tombol Aksi di Sidebar
    st.sidebar.markdown("---")
    st.sidebar.markdown("💡 **Konfigurasi Tetap (Fixed Hyperparameters):**")
    st.sidebar.text("- KNN: K=20, Weights=Distance")
    st.sidebar.text("- ANN: Epochs=100, Batch=16")
    st.sidebar.text("- ANN Layer: Input(3) -> 44 -> 30 -> Sigmoid(1)")
    
    run_button = st.sidebar.button("🚀 Jalankan Pemodelan ML")

    if run_button:
        with st.spinner("Sedang melatih model KNN & ANN TensorFlow. Silakan tunggu beberapa detik..."):
            
            # ==================== 1. MODEL KNN (Sesuai Parameter Colab) ====================
            knn_model = KNeighborsClassifier(n_neighbors=20, weights='distance')
            knn_model.fit(X_train, y_train)
            y_pred_knn = knn_model.predict(X_test)
            
            # Metrik KNN
            acc_knn = accuracy_score(y_test, y_pred_knn)
            prec_knn = precision_score(y_test, y_pred_knn, zero_division=0)
            rec_knn = recall_score(y_test, y_pred_knn, zero_division=0)
            f1_knn = f1_score(y_test, y_pred_knn, zero_division=0)
            
            # ==================== 2. MODEL ANN TENSORFLOW (Sesuai Struktur Colab) ====================
            def create_ann_model():
                model = Sequential([
                    Input(shape=(3,)),
                    Dense(units=44, activation='relu'),
                    Dense(units=30, activation='relu'),
                    Dense(1, activation='sigmoid')
                ])
                optimizer = Adam(learning_rate=0.01)
                model.compile(optimizer=optimizer, loss='binary_crossentropy', metrics=['accuracy'])
                return model
            
            ann_model = create_ann_model()
            
            # Pelatihan ANN
            ann_model.fit(
                X_train, y_train,
                epochs=100,
                batch_size=16,
                validation_data=(X_test, y_test),
                verbose=0,
                shuffle=False
            )
            
            # Prediksi ANN dengan ambang batas probabilitas 0.5
            y_pred_ann_prob = ann_model.predict(X_test)
            y_pred_ann = (y_pred_ann_prob > 0.5).astype(int).flatten()
            
            # Metrik ANN
            acc_ann = accuracy_score(y_test, y_pred_ann)
            prec_ann = precision_score(y_test, y_pred_ann, zero_division=0)
            rec_ann = recall_score(y_test, y_pred_ann, zero_division=0)
            f1_ann = f1_score(y_test, y_pred_ann, zero_division=0)
            
            # ==================== TAMPILAN EVALUASI PERFORMA ====================
            st.write("---")
            st.header("📉 Hasil Analisis & Perbandingan Kinerja Model")
            
            # Pembuatan Ringkasan Tabel Metrics
            hasil_df = pd.DataFrame({
                'Model': ['KNN', 'ANN'],
                'Accuracy': [acc_knn, acc_ann],
                'Precision': [prec_knn, prec_ann],
                'Recall': [rec_knn, rec_ann],
                'F1 Score': [f1_knn, f1_ann]
            })
            
            col_table, col_bar = st.columns([4, 3])
            with col_table:
                st.write("### 📋 Tabel Metrik Evaluasi")
                st.dataframe(hasil_df.style.format({
                    "Accuracy": "{:.6f}", "Precision": "{:.6f}", "Recall": "{:.6f}", "F1 Score": "{:.6f}"
                }))
                
                # Kesimpulan Pemilihan Model Terbaik
                if acc_knn > acc_ann:
                    st.success(f"🏆 **Kesimpulan:** Model **KNN** memberikan akurasi data uji yang lebih baik yaitu **{acc_knn*100:.4f}%**.")
                else:
                    st.success(f"🏆 **Kesimpulan:** Model **ANN TensorFlow** memberikan akurasi data uji yang lebih baik yaitu **{acc_ann*100:.4f}%**.")
            
            with col_bar:
                st.write("### 📊 Grafik Analisis Performa Model")
                fig_bar, ax_bar = plt.subplots(figsize=(6, 4.2))
                hasil_melted = pd.melt(hasil_df, id_vars="Model", var_name="Metrics", value_name="Score")
                sns.barplot(x="Metrics", y="Score", hue="Model", data=hasil_melted, ax=ax_bar, palette="Set1")
                ax_bar.set_ylim(0, 1.1)
                ax_bar.set_ylabel("Score Value")
                ax_bar.grid(True, linestyle='--', alpha=0.5)
                st.pyplot(fig_bar)
                
            # ==================== VISUALISASI CONFUSION MATRIX ====================
            st.write("---")
            st.write("### 🧩 Visualisasi Confusion Matrix")
            col_cm_knn, col_cm_ann = st.columns(2)
            
            with col_cm_knn:
                st.write("#### 🔍 Confusion Matrix: KNN")
                cm_knn = confusion_matrix(y_test, y_pred_knn)
                
                fig_cm_knn, ax_cm_knn = plt.subplots(figsize=(4.5, 3.5))
                sns.heatmap(cm_knn, annot=True, fmt='d', cmap='Oranges', cbar=True, ax=ax_cm_knn)
                
                ax_cm_knn.set_title("Confusion Matrix KNN")
                ax_cm_knn.set_xlabel("Predicted")
                ax_cm_knn.set_ylabel("Actual")
                st.pyplot(fig_cm_knn)
                
            with col_cm_ann:
                st.write("#### 🧠 Confusion Matrix: ANN")
                cm_ann = confusion_matrix(y_test, y_pred_ann)
                
                fig_cm_ann, ax_cm_ann = plt.subplots(figsize=(4.5, 3.5))
                sns.heatmap(cm_ann, annot=True, fmt='d', cmap='Blues', cbar=True, ax=ax_cm_ann)
                
                ax_cm_ann.set_title("Confusion Matrix ANN")
                ax_cm_ann.set_xlabel("Predicted")
                ax_cm_ann.set_ylabel("Actual")
                st.pyplot(fig_cm_ann)
            
            # ==================== KESIMPULAN & REKOMENDASI ====================
            st.write("---")
            st.header("💡 Kesimpulan & Rekomendasi")
            
            if acc_knn > acc_ann:
                best_model = "K-Nearest Neighbors (KNN)"
                best_accuracy = acc_knn
                second_model = "Artificial Neural Network (ANN)"
                second_accuracy = acc_ann
            else:
                best_model = "Artificial Neural Network (ANN)"
                best_accuracy = acc_ann
                second_model = "K-Nearest Neighbors (KNN)"
                second_accuracy = acc_knn
            
            col_conclusion1, col_conclusion2 = st.columns(2)
            
            with col_conclusion1:
                st.success(f"### ✅ Model Terbaik: {best_model}")
                st.write(f"Model **{best_model}** menunjukkan performa terbaik dengan:")
                st.write(f"- **Akurasi:** {best_accuracy*100:.2f}%")
                st.write(f"- **Presisi:** {(prec_knn if 'KNN' in best_model else prec_ann)*100:.2f}%")
                st.write(f"- **Recall:** {(rec_knn if 'KNN' in best_model else rec_ann)*100:.2f}%")
                st.write(f"- **F1-Score:** {(f1_knn if 'KNN' in best_model else f1_ann)*100:.2f}%")
            
            with col_conclusion2:
                st.info(f"### 📊 Perbandingan dengan {second_model}")
                accuracy_diff = abs(best_accuracy - second_accuracy) * 100
                st.write(f"Selisih akurasi: **{accuracy_diff:.2f}%** (lebih baik {best_model})")
                st.write(f"\n**Rekomendasi:** Gunakan **{best_model}** untuk sistem klasifikasi status pompa penyiraman Kangkung pada dataset ini.")
            
            st.write("---")
            
else:
    st.info("👋 **Selamat Datang di Dashboard Smart Sprinkler Kangkung!**\n\nSilakan unggah file dataset CSV Anda melalui menu 📁 **Manajemen Dataset** di sidebar kiri untuk memulai analisis.")