import streamlit as st
import pandas as pd
import pickle

# =========================================================
# 1. Load model menggunakan pickle
# =========================================================
try:
    model = pickle.load(open('model_mobil.sav', 'rb'))
except FileNotFoundError:
    st.error("❌ File model_mobil.sav tidak ditemukan di folder ini!")
    st.stop()

# =========================================================
# 2. Judul Aplikasi & Konfigurasi Halaman
# =========================================================
st.set_page_config(page_title="Prediksi Harga Mobil", page_icon="🚗")
st.title("Prediksi Harga Mobil")
st.write("Aplikasi ini memprediksi harga mobil berdasarkan spesifikasi mesinnya.")
st.markdown("---")

# =========================================================
# 3. Input Data (Gunakan Float agar fleksibel)
# =========================================================
col1, col2 = st.columns(2)

with col1:
    engine_size = st.number_input(
        "🔧 Ukuran Mesin (Engine Size)", 
        min_value=0.5, max_value=8.0, value=2.0, step=0.1,
        help="Masukkan ukuran mesin dalam Liter"
    )
    
    horsepower = st.number_input(
        "⚡ Tenaga Kuda (Horsepower)", 
        min_value=50.0, max_value=600.0, value=150.0, step=1.0,
        help="Masukkan tenaga mesin dalam HP"
    )

with col2:
    fuel_efficiency = st.number_input(
        "⛽ Efisiensi BBM (Fuel Efficiency)", 
        min_value=5.0, max_value=60.0, value=30.0, step=0.1,
        help="Efisiensi bahan bakar dalam MPG"
    )

st.markdown("---")

# =========================================================
# 4. Tombol Prediksi
# =========================================================
if st.button("💰 Cek Harga Mobil", use_container_width=True):
    # Membuat DataFrame input (Urutan kolom harus sama dengan saat training)
    input_data = pd.DataFrame([[engine_size, horsepower, fuel_efficiency]],
                              columns=['Engine_size', 'Horsepower', 'Fuel_efficiency'])
    
    # Melakukan prediksi
    prediction = model.predict(input_data)
    
    # Menampilkan hasil
    st.markdown("---")
    st.subheader("📊 Hasil Prediksi:")
    
    # Catatan: Jika di dataset kamu harga dalam ribuan (misal 21.5), 
    # kamu bisa tambahkan *1000 jika ingin tampil harga lengkap.
    # Disini saya pakai format standar 2 desimal dulu.
    st.success(f"💰 **Estimasi Harga Jual Mobil: ${prediction[0]:,.2f}**")
    
    with st.expander("📝 Lihat Detail Input"):
        st.write(f"- **Engine Size:** {engine_size} L")
        st.write(f"- **Horsepower:** {horsepower} HP")
        st.write(f"- **Fuel Efficiency:** {fuel_efficiency} MPG")

# =========================================================
# 5. Sidebar (Informasi Pembuat)
# =========================================================
with st.sidebar:
    st.markdown("### 👨‍💻 Identitas Pembuat")
    st.info("**NAMA :** TALITHA RAMADHANI NUR AZIZAH\n\n**NPM  :** 237006071")
    st.markdown("---")
    st.markdown("### 📊 Tentang Model")
    st.write("Dibuat menggunakan algoritma **Linear Regression**.")