import streamlit as st
import joblib
import re

# ==================================================
# LOAD MODEL
# ==================================================
model = joblib.load("random_forest.pkl")
tfidf = joblib.load("tfidf.pkl")

# ==================================================
# CONFIG
# ==================================================
st.set_page_config(page_title="ABSA Rumah Sakit", layout="wide")

# ==================================================
# SIDEBAR
# ==================================================
menu = st.sidebar.selectbox("Menu", ["Home", "Prediksi"])

# ==================================================
# PREPROCESSING (HARUS KONSISTEN DENGAN TRAINING)
# ==================================================
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# ==================================================
# RULE-BASED ASPECT DETECTION
# ==================================================
def rule_aspect_detection(text):

    hasil = []

    # Pisahkan kalimat jika ada kata penghubung yang menunjukkan perbedaan sentimen
    bagian_kalimat = re.split(
        r'\b(?:tetapi|tapi|namun|sedangkan)\b',
        text
    )

    # ==========================
    # Kata kunci aspek
    # ==========================
    aspek_dict = {
        "kualitas Pelayanan Medis staf": [
            "dokter", "perawat", "pelayanan", "petugas", "suster"
        ],

        "Fasilitas infrastruktur": [
            "fasilitas", "ruangan", "kamar", "alat", "toilet", "parkir"
        ],

        "Waktu Tunggu": [
            "antri", "antrian", "menunggu", "tunggu", "lama", "lambat", "cepat"
        ]
    }

    # ==========================
    # Kata sentimen positif
    # ==========================
    positif = [
        "ramah",
        "baik",
        "bagus",
        "cepat",
        "sigap",
        "bersih",
        "nyaman",
        "lengkap",
        "memuaskan"
    ]

    # ==========================
    # Kata sentimen negatif
    # ==========================
    negatif = [
        "jelek",
        "buruk",
        "kasar",
        "lambat",
        "lama",
        "kurang",
        "kotor",
        "rusak",
        "mengecewakan"
    ]

    # ==========================
    # Proses setiap bagian kalimat
    # ==========================
    for kalimat in bagian_kalimat:

        kalimat = kalimat.strip()

        for aspek, kata_aspek in aspek_dict.items():

            ditemukan = False

            for kata in kata_aspek:
                if re.search(r'\b' + re.escape(kata) + r'\w*\b', kalimat):
                    ditemukan = True
                    break

            if ditemukan:

                positif_ditemukan = any(k in kalimat for k in positif)
                negatif_ditemukan = any(k in kalimat for k in negatif)

                if positif_ditemukan and not negatif_ditemukan:
                    hasil.append(f"{aspek} (Positif)")

                elif negatif_ditemukan and not positif_ditemukan:
                    hasil.append(f"{aspek} (Negatif)")

                elif positif_ditemukan and negatif_ditemukan:

                    # Khusus waktu tunggu
                    if aspek == "Waktu Tunggu":
                        if "cepat" in kalimat and not any(
                            k in kalimat for k in ["lama", "lambat", "antri", "antrian", "menunggu", "tunggu"]
                        ):
                            hasil.append("Waktu Tunggu (Positif)")
                        else:
                            hasil.append("Waktu Tunggu (Negatif)")
                    else:
                        hasil.append(f"{aspek} (Negatif)")

    return list(dict.fromkeys(hasil))

# ==================================================
# HOME
# ==================================================
if menu == "Home":

    st.title("Prediksi Aspek Ulasan Rumah Sakit (ABSA)")

    col1, col2, col3 = st.columns([1,2,1])
    with col2:
        st.image("gambar pelayanan.jpg", width=400)

    st.markdown("""
    ### Sistem Analisis
    Sistem ini digunakan untuk menganalisis ulasan pasien rumah sakit menggunakan metode **Aspect-Based Sentiment Analysis (ABSA)**
    dengan model **Random Forest + TF-IDF**.

    ### Aspek yang dianalisis:
    - kualitas Pelayanan Medis staf
    - Fasilitas Rumah Sakit
    - Waktu Tunggu
    """)

# ==================================================
# PREDIKSI
# ==================================================
elif menu == "Prediksi":

    st.title("Prediksi Aspek Ulasan")

    ulasan = st.text_area("Masukkan ulasan pasien:")

    if st.button("Prediksi"):

        if ulasan.strip() == "":
            st.warning("Ulasan tidak boleh kosong.")

        else:

            # =========================
            # PREPROCESSING
            # =========================
            clean = clean_text(ulasan)

            st.subheader("Tahapan Preprocessing")

            col1, col2 = st.columns(2)

            with col1:
                st.write("Ulasan Asli")
                st.info(ulasan)

            with col2:
                st.write("Setelah Preprocessing")
                st.success(clean)

            # =========================
            # VECTOR + MODEL
            # =========================
            vector = tfidf.transform([clean])
            pred = model.predict(vector)[0]

            # =========================
            # ASPECT DETECTION
            # =========================
            aspek_rule = rule_aspect_detection(clean)

            hasil_final = list(set(aspek_rule))

            # =========================
            # OUTPUT
            # =========================
            st.subheader("Hasil Analisis Aspek")

            if len(hasil_final) == 0:
                st.info("Tidak terdeteksi aspek yang jelas.")
            else:
                for h in hasil_final:
                    if "Positif" in h:
                        st.success(f"{h}")
                    else:
                        st.error(f"{h}")