import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    roc_curve,
    auc,
    ConfusionMatrixDisplay,
)

st.set_page_config(
    page_title="Prediksi Order Profitable - Superstore",
    layout="wide"
)

st.title("🧮 Aplikasi Prediksi Order Profitable (Superstore)")

st.markdown(
    """
**Fungsi Aplikasi**

Aplikasi ini menggunakan *machine learning* (model **Random Forest Classifier**)  
untuk:

1. **Memprediksi** apakah sebuah transaksi penjualan akan:
   - menghasilkan **profit** (menguntungkan), atau  
   - **rugi / tidak profitable**.
2. **Menampilkan evaluasi model**:
   - Akurasi prediksi
   - Confusion Matrix
   - ROC Curve & nilai AUC

Model dilatih dari dataset **Sample - Superstore**, dengan target:
- `1` = order **profitable** (Profit > 0)  
- `0` = order **tidak profitable / rugi** (Profit ≤ 0)
"""
)

st.sidebar.title("📌 Menu")

def load_model(model_path: str):
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    return model


def load_data(csv_path: str):
    df = pd.read_csv(csv_path, encoding="cp1252")
    df["Profitable"] = (df["Profit"] > 0).astype(int)
    return df


def evaluate_model(model, df):
    features = [
        "Sales",
        "Quantity",
        "Discount",
        "Category",
        "Sub-Category",
        "Segment",
        "Region",
        "Ship Mode",
    ]

    X = df[features]
    y_true = df["Profitable"]

    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)[:, 1]

    acc = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc_score = auc(fpr, tpr)

    return {
        "accuracy": acc,
        "cm": cm,
        "fpr": fpr,
        "tpr": tpr,
        "auc": auc_score,
    }


MODEL_PATH = "rf_profitable.pkl"
DATA_PATH = "Sample - Superstore.csv"

try:
    model = load_model(MODEL_PATH)
except FileNotFoundError:
    st.error(
        f"File model `{MODEL_PATH}` tidak ditemukan.\n"
        f"Pastikan file `.pkl` hasil training ada di folder yang sama dengan `main.py`."
    )
    st.stop()

try:
    df = load_data(DATA_PATH)
except FileNotFoundError:
    st.error(
        f"File data `{DATA_PATH}` tidak ditemukan.\n"
        f"Pastikan file CSV dataset ada di folder yang sama dengan `main.py`."
    )
    st.stop()

# Untuk pilihan di input form: ambil unique dari data
categories = sorted(df["Category"].unique())
subcategories = sorted(df["Sub-Category"].unique())
segments = sorted(df["Segment"].unique())
regions = sorted(df["Region"].unique())
ship_modes = sorted(df["Ship Mode"].unique())

menu = st.sidebar.radio(
    "Pilih tampilan:",
    ["Prediksi Order Baru", "Evaluasi Model Random Forest"]
)

if menu == "Prediksi Order Baru":
    st.subheader("🔮 Prediksi Profitabilitas Order Baru")

    st.markdown(
        """
Masukkan detail order di bawah ini.  
Model akan memprediksi apakah order **potensial menguntungkan (profitable)**  
atau **berisiko rugi** berdasarkan pola historis di dataset Superstore.
"""
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        sales = st.number_input(
            "Sales (nilai penjualan, USD)",
            min_value=0.0,
            value=100.0,
            step=10.0
        )
        quantity = st.number_input(
            "Quantity (jumlah unit)",
            min_value=1,
            value=1,
            step=1
        )

    with col2:
        discount = st.number_input(
            "Discount (0–1)",
            min_value=0.0,
            max_value=1.0,
            value=0.2,
            step=0.05
        )
        category = st.selectbox("Category", categories)

    with col3:
        sub_category = st.selectbox("Sub-Category", subcategories)
        segment = st.selectbox("Segment", segments)
        region = st.selectbox("Region", regions)
        ship_mode = st.selectbox("Ship Mode", ship_modes)

    # Susun input user jadi DataFrame (satu baris)
    input_df = pd.DataFrame([{
        "Sales": sales,
        "Quantity": quantity,
        "Discount": discount,
        "Category": category,
        "Sub-Category": sub_category,
        "Segment": segment,
        "Region": region,
        "Ship Mode": ship_mode,
    }])

    st.write("#### Data yang akan diprediksi")
    st.dataframe(input_df)

    if st.button("🚀 Jalankan Prediksi"):
        pred = model.predict(input_df)[0]
        proba = model.predict_proba(input_df)[0, 1]  # probabilitas profitable

        st.write("---")
        if pred == 1:
            st.success(
                f"**HASIL PREDIKSI: ORDER PROFITABLE ✅**\n\n"
                f"Perkiraan probabilitas order ini **menguntungkan**: **{proba:.2%}**"
            )
        else:
            st.error(
                f"**HASIL PREDIKSI: ORDER TIDAK PROFITABLE / RUGI ❌**\n\n"
                f"Perkiraan probabilitas order ini **menguntungkan** hanya: **{proba:.2%}**"
            )

        st.info(
            "Catatan: Prediksi ini berbasis pola historis di dataset Superstore.\n"
            "Diskon tinggi pada kategori tertentu (misalnya Furniture - Tables) "
            "cenderung membuat order menjadi tidak profitable."
        )

elif menu == "Evaluasi Model Random Forest":
    st.subheader("📊 Evaluasi Model Random Forest")

    st.markdown(
        """
Di bagian ini, model **Random Forest** dievaluasi terhadap seluruh data Superstore  
untuk melihat **seberapa baik model mendeteksi order profitable vs tidak profitable**.
"""
    )

    metrics = evaluate_model(model, df)

    st.write("### 🔎 Ringkasan Performa Model")
    st.write(f"- **Akurasi keseluruhan**: `{metrics['accuracy']:.4f}`")
    st.write(f"- **AUC (Area Under ROC Curve)**: `{metrics['auc']:.4f}`")

    st.write("---")

    st.write("### 🧱 Confusion Matrix (Random Forest)")

    fig_cm, ax_cm = plt.subplots()
    disp = ConfusionMatrixDisplay(
        confusion_matrix=metrics["cm"],
        display_labels=["Tidak Profitable (0)", "Profitable (1)"]
    )
    disp.plot(ax=ax_cm)
    ax_cm.set_title("Confusion Matrix - Random Forest")
    st.pyplot(fig_cm)

    st.markdown(
        """
**Interpretasi singkat:**

- Baris = *label sebenarnya*  
- Kolom = *prediksi model*  

Nilai diagonal menunjukkan prediksi yang **benar**,  
sementara nilai di luar diagonal adalah prediksi **salah**.
"""
    )

    st.write("---")

    # ---- ROC CURVE ----
    st.write("### 📈 ROC Curve - Random Forest")

    fig_roc, ax_roc = plt.subplots()
    ax_roc.plot(metrics["fpr"], metrics["tpr"], label=f"AUC = {metrics['auc']:.3f}")
    ax_roc.plot([0, 1], [0, 1], linestyle="--")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.set_title("ROC Curve - Random Forest")
    ax_roc.legend(loc="lower right")
    st.pyplot(fig_roc)

    st.markdown(
        """
**ROC Curve** menunjukkan trade-off antara:

- **True Positive Rate (TPR)**: seberapa banyak order profitable yang berhasil terdeteksi.
- **False Positive Rate (FPR)**: seberapa banyak order rugi yang **salah** diprediksi profitable.

Semakin kurva mendekati sudut kiri atas, semakin baik model.
"""
    )
