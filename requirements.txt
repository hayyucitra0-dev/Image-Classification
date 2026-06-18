import tensorflow as tf
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model
import streamlit as st
import numpy as np
import os
from PIL import Image

# =========================================================
# CONFIGURATION & HEADER UI
# =========================================================
st.set_page_config(page_title="Klasifikasi Buah CNN", page_icon="🍏", layout="centered")

st.title("🍏 Aplikasi Klasifikasi Buah")
st.write("Unggah gambar buah (Mangga atau Buah Naga) untuk diprediksi oleh model CNN.")
st.markdown("---")

# Path model (Sesuaikan jika diletakkan di folder lain)
model_path = "model_buah_cnn.keras"
img_size = (277, 277)

# Pastikan urutan kelas sesuai dengan indeks training Anda [Index 0, Index 1]
class_names = ['BUAH NAGA', 'MANGGA'] 

# =========================================================
# LOAD PRE-TRAINED MODEL (DI-CACHE AGAR CEPAT)
# =========================================================
@st.cache_resource
def load_my_model():
    if os.path.exists(model_path):
        return load_model(model_path, compile=False)
    return None

model = load_my_model()

if model is None:
    st.error(f"❌ File model `{model_path}` tidak ditemukan!")
    st.info("💡 Pastikan Anda sudah memindahkan file `.keras` hasil training ke direktori yang sama dengan skrip ini.")
    st.stop()

# =========================================================
# UI FOR FILE UPLOADER
# =========================================================
uploaded_file = st.file_uploader("Pilih gambar buah...", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    img_display = Image.open(uploaded_file)
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.image(img_display, caption="Gambar yang Diunggah", use_container_width=True)
        
    with col2:
        st.subheader("Hasil Analisis Model")
        
        with st.spinner("Sedang memproses gambar..."):
            try:
                img_resized = img_display.resize(img_size)
                img_array = image.img_to_array(img_resized)
                img_array = np.expand_dims(img_array, axis=0)

                prediction = model.predict(img_array)
                confidence = prediction[0][0]

                if confidence > 0.5:
                    hasil_prediksi = class_names[1]
                    persentase = confidence * 100
                else:
                    hasil_prediksi = class_names[0]
                    persentase = (1 - confidence) * 100

                st.metric(label="Prediksi Kelas", value=hasil_prediksi)
                st.progress(int(persentase))
                st.success(f"Tingkat Keyakinan (Confidence): **{persentase:.2f}%**")
                
                with st.expander("Lihat Nilai Raw Sigmoid"):
                    st.write(f"Raw Output: `{confidence}`")
                    
            except Exception as e:
                st.error(f"Terjadi kesalahan saat memproses gambar: {e}")
