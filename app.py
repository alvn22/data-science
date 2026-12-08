import os
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import preprocess_input

# ==============================================================================
# KONFIGURASI HALAMAN & PATH FILE
# ==============================================================================
st.set_page_config(
    page_title="Pothole Severity Classifier — ResNet50",
    page_icon="🛣️",
    layout="wide"
)

CLASSES = ["Low", "Medium", "Critical"]
MODEL_PATH = os.path.join("models", "resnet50_final_best.keras")
EVAL_CSV_PATH = os.path.join("reports", "tabel_perbandingan_model.csv")
CM_IMG_PATH = os.path.join("reports", "figures", "confusion_matrices_3_models.png")
METRIC_CHART_PATH = os.path.join("reports", "figures", "perbandingan_metrik_dan_waktu.png")

SEVERITY_INFO = {
    "Low": {
        "badge": "🟢 Rendah (Low)",
        "desc": "Kerusakan permukaan jalan tergolong ringan dengan rasio area lubang kecil (< 5% area visual) dan jumlah lubang terbatas.",
        "action": "Jadwalkan pemantauan rutin dan penambalan preventif (sealing / patching ringan) pada siklus pemeliharaan berkala."
    },
    "Medium": {
        "badge": "🟡 Sedang (Medium)",
        "desc": "Kerusakan jalan cukup signifikan (rasio area lubang 5% – 15%) yang mulai mengganggu kenyamanan dan berisiko melebar jika terkena air hujan.",
        "action": "Prioritaskan perbaikan penambalan aspal (hot-mix patching) dalam waktu dekat dan pasang rambu peringatan sementara bila diperlukan."
    },
    "Critical": {
        "badge": "🔴 Parah (Critical)",
        "desc": "Kerusakan jalan berat dengan luas lubang dominan (> 15%) atau konsentrasi lubang tinggi yang membahayakan keselamatan pengendara.",
        "action": "Tindakan darurat segera: pasang pembatas/rambu bahaya dan lakukan rekonstruksi lapisan perkerasan jalan secepatnya."
    }
}

# ==============================================================================
# LOAD MODEL & FUNGSI PREDIKSI
# ==============================================================================
@st.cache_resource
def load_resnet_model(model_path):
    return tf.keras.models.load_model(model_path)

def predict_pothole_severity(image: Image.Image, model):
    img_rgb = image.convert("RGB").resize((224, 224))
    img_array = np.array(img_rgb, dtype=np.float32)
    img_batch = np.expand_dims(img_array, axis=0)
    img_preprocessed = preprocess_input(img_batch)

    probs = model.predict(img_preprocessed, verbose=0)[0]
    pred_idx = int(np.argmax(probs))
    return CLASSES[pred_idx], probs

# ==============================================================================
# SIDEBAR NAVIGASI
# ==============================================================================
st.sidebar.title("🛣️ Navigasi Aplikasi")
menu = st.sidebar.radio(
    "Pilih Halaman:",
    ["🔍 Deteksi & Klasifikasi Gambar", "📊 Evaluasi & Perbandingan Model"]
)

st.sidebar.markdown("---")
st.sidebar.info(
    "**Model Aktif:** ResNet50\n\n"
    "**Input:** Citra Jalan Berlubang\n\n"
    "**Output:** Low / Medium / Critical"
)

# ==============================================================================
# HALAMAN 1: PREDIKSI INTERAKTIF
# ==============================================================================
if menu == "🔍 Deteksi & Klasifikasi Gambar":
    st.title("🛣️ Klasifikasi Tingkat Keparahan Jalan Berlubang")
    st.write(
        "Unggah foto kondisi jalan berlubang untuk mendeteksi tingkat keparahannya "
        "menggunakan model **Deep Learning ResNet50**."
    )

    if not os.path.exists(MODEL_PATH):
        st.error(
            f"File model tidak ditemukan di `{MODEL_PATH}`. "
            "Pastikan file `resnet50_final_best.keras` sudah diletakkan di dalam folder `Models/`."
        )
        st.stop()

    model = load_resnet_model(MODEL_PATH)

    uploaded_file = st.file_uploader(
        "Pilih file gambar jalan (JPG, JPEG, PNG)",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        col1, col2 = st.columns([1, 1.2], gap="large")

        with col1:
            st.subheader("📷 Gambar Input")
            st.image(image, caption=f"File: {uploaded_file.name}", use_container_width=True)

        with col2:
            st.subheader("📋 Hasil Analisis Model")
            with st.spinner("Menganalisis citra dengan ResNet50..."):
                pred_label, probs = predict_pothole_severity(image, model)

            info = SEVERITY_INFO[pred_label]
            confidence = float(np.max(probs)) * 100

            st.markdown(f"### Tingkat Keparahan: {info['badge']}")
            st.metric(label="Tingkat Keyakinan (Confidence)", value=f"{confidence:.2f}%")

            st.markdown("**Deskripsi Kondisi:**")
            st.write(info["desc"])

            st.markdown("**Rekomendasi Tindakan:**")
            if pred_label == "Critical":
                st.error(info["action"])
            elif pred_label == "Medium":
                st.warning(info["action"])
            else:
                st.success(info["action"])

            st.markdown("---")
            st.markdown("**Distribusi Probabilitas Kelas:**")
            prob_df = pd.DataFrame({
                "Tingkat Keparahan": CLASSES,
                "Probabilitas (%)": [round(float(p) * 100, 2) for p in probs]
            }).set_index("Tingkat Keparahan")
            st.bar_chart(prob_df)

# ==============================================================================
# HALAMAN 2: EVALUASI & PERBANDINGAN MODEL
# ==============================================================================
elif menu == "📊 Evaluasi & Perbandingan Model":
    st.title("📊 Evaluasi Performa & Perbandingan Tiga Model")
    st.write(
        "Ringkasan hasil pengujian (*Test Set*) antara dua pendekatan "
        "**Classical Machine Learning** (fitur statistik warna 96 dimensi) dan "
        "**Deep Learning ResNet50** (ekstraksi fitur visual otomatis)."
    )

    if os.path.exists(EVAL_CSV_PATH):
        st.subheader("1. Tabel Perbandingan Metrik & Waktu Komputasi")
        comp_df = pd.read_csv(EVAL_CSV_PATH)
        st.dataframe(comp_df, use_container_width=True)
    else:
        st.warning(f"File `{EVAL_CSV_PATH}` belum ditemukan di folder `reports/`.")

    if os.path.exists(CM_IMG_PATH):
        st.subheader("2. Confusion Matrix Ketiga Model (Test Set)")
        st.image(CM_IMG_PATH, caption="Perbandingan Confusion Matrix pada Test Set", use_container_width=True)

    if os.path.exists(METRIC_CHART_PATH):
        st.subheader("3. Grafik Perbandingan Metrik & Waktu Inferensi")
        st.image(METRIC_CHART_PATH, caption="Perbandingan Metrik Evaluasi dan Kecepatan Inferensi", use_container_width=True)