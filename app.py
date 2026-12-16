from __future__ import annotations

import hashlib
import os
import warnings
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    classification_report,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore", category=FutureWarning)

RANDOM_STATE = 42
DATASET_SLUG = "mlg-ulb/creditcardfraud"
TARGET_COLUMN = "Class"

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)


# -----------------------------------------------------------------------------
# Data loading
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_uploaded_csv(file_bytes: bytes) -> pd.DataFrame:
    """Read an uploaded CSV and cache the parsed DataFrame."""
    return pd.read_csv(BytesIO(file_bytes))


def configure_kaggle_token() -> None:
    """Expose a Kaggle API token stored in Streamlit secrets to KaggleHub."""
    try:
        token = st.secrets.get("KAGGLE_API_TOKEN", None)
    except Exception:
        token = None

    if token:
        os.environ["KAGGLE_API_TOKEN"] = str(token)


@st.cache_data(show_spinner=False)
def load_kaggle_dataset() -> tuple[pd.DataFrame, str]:
    """Download the Kaggle dataset with KaggleHub and read its CSV file."""
    configure_kaggle_token()

    try:
        import kagglehub
    except ImportError as exc:
        raise RuntimeError(
            "Library kagglehub belum terpasang. Jalankan: pip install -r requirements.txt"
        ) from exc

    downloaded_path = Path(kagglehub.dataset_download(DATASET_SLUG))
    csv_files = sorted(downloaded_path.rglob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"Tidak ditemukan file CSV pada hasil unduhan dataset {DATASET_SLUG}."
        )

    preferred_csv = [p for p in csv_files if p.name.lower() == "creditcard.csv"]
    csv_path = preferred_csv[0] if preferred_csv else csv_files[0]
    dataframe = pd.read_csv(csv_path)
    return dataframe, f"Kaggle: {DATASET_SLUG} ({csv_path.name})"


# -----------------------------------------------------------------------------
# Validation and preprocessing
# -----------------------------------------------------------------------------
def validate_and_prepare_data(
    raw_data: pd.DataFrame,
    remove_duplicates: bool = True,
) -> tuple[pd.DataFrame, int, list[str]]:
    """Validate schema, convert labels, and prepare numeric model features."""
    if raw_data.empty:
        raise ValueError("Dataset tidak memiliki baris data.")

    if TARGET_COLUMN not in raw_data.columns:
        raise ValueError(f"Kolom target '{TARGET_COLUMN}' tidak ditemukan.")

    data = raw_data.copy()
    target = pd.to_numeric(data[TARGET_COLUMN], errors="coerce")
    if target.isna().any():
        raise ValueError("Kolom Class memiliki nilai kosong atau label non-numerik.")

    target_values = set(target.unique().tolist())
    if target_values != {0, 1}:
        raise ValueError(
            "Kolom Class harus memiliki tepat dua label: 0 (normal) dan 1 (fraud)."
        )
    data[TARGET_COLUMN] = target.astype(int)

    feature_columns = [column for column in data.columns if column != TARGET_COLUMN]
    non_numeric = data[feature_columns].select_dtypes(exclude=[np.number]).columns.tolist()
    if non_numeric:
        raise ValueError(
            "Semua fitur harus numerik. Kolom non-numerik: " + ", ".join(map(str, non_numeric))
        )

    # Treat positive/negative infinity as missing values; imputation occurs
    # inside each model Pipeline after the train/validation/test split.
    data[feature_columns] = data[feature_columns].replace([np.inf, -np.inf], np.nan)

    duplicate_count = int(data.duplicated().sum())
    if remove_duplicates:
        data = data.drop_duplicates().copy()

    if data[feature_columns].shape[1] == 0:
        raise ValueError("Tidak ditemukan kolom fitur selain Class.")

    class_counts = data[TARGET_COLUMN].value_counts()
    if len(class_counts) != 2 or int(class_counts.min()) < 10:
        raise ValueError(
            "Setiap kelas harus memiliki minimal 10 baris agar pembagian data "
            "training, validation, dan testing dapat dilakukan secara stratified."
        )

    return data, duplicate_count, feature_columns


# -----------------------------------------------------------------------------
# Modeling and evaluation
# -----------------------------------------------------------------------------
def build_models() -> dict[str, Pipeline]:
    """Build the same four comparison models used in the companion notebook."""
    return {
        "Dummy Classifier": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("model", DummyClassifier(strategy="most_frequent")),
            ]
        ),
        "Logistic Regression": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=1000,
                        solver="liblinear",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "Decision Tree": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    DecisionTreeClassifier(
                        max_depth=10,
                        min_samples_leaf=5,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=50,
                        max_depth=12,
                        min_samples_leaf=2,
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def positive_class_scores(model: Pipeline, features: pd.DataFrame) -> np.ndarray:
    """Return scores for class 1, independent of the model's class ordering."""
    if hasattr(model, "predict_proba"):
        class_labels = list(model.classes_)
        positive_index = class_labels.index(1)
        return model.predict_proba(features)[:, positive_index]

    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(features)).ravel()

    raise TypeError("Model tidak menyediakan predict_proba atau decision_function.")


def choose_f1_threshold(y_true: pd.Series, scores: np.ndarray) -> tuple[float, float]:
    """Choose a decision threshold by maximizing F1 on validation data only."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    if thresholds.size == 0:
        return 0.5, 0.0

    f1_values = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-12)
    )
    best_index = int(np.nanargmax(f1_values))
    return float(thresholds[best_index]), float(f1_values[best_index])


def calculate_metrics(
    y_true: pd.Series,
    y_pred: np.ndarray,
    y_scores: np.ndarray,
) -> dict[str, float]:
    """Calculate threshold-based and ranking metrics for fraud class 1."""
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1-Score": f1_score(y_true, y_pred, zero_division=0),
        "PR-AUC (AP)": average_precision_score(y_true, y_scores),
        "ROC-AUC": roc_auc_score(y_true, y_scores),
    }


def train_and_evaluate(
    data: pd.DataFrame,
    feature_columns: list[str],
    progress_bar,
    status_box,
) -> dict:
    """Train models, select by validation PR-AUC, tune threshold on validation,
    then evaluate once on the held-out test set.
    """
    X = data[feature_columns].copy()
    y = data[TARGET_COLUMN].astype(int)

    # Stratified split: 70% train, 15% validation, 15% test.
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    X_valid, X_test, y_valid, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=y_temp,
    )

    models = build_models()
    trained_models: dict[str, Pipeline] = {}
    validation_rows: list[dict] = []
    validation_scores: dict[str, np.ndarray] = {}

    for index, (name, model) in enumerate(models.items(), start=1):
        status_box.write(f"Melatih model {index}/{len(models)}: **{name}**")
        model.fit(X_train, y_train)
        trained_models[name] = model

        scores = positive_class_scores(model, X_valid)
        validation_scores[name] = scores
        predictions_at_half = (scores >= 0.50).astype(int)
        row = calculate_metrics(y_valid, predictions_at_half, scores)
        row["Model"] = name
        validation_rows.append(row)
        progress_bar.progress(index / len(models))

    validation_df = (
        pd.DataFrame(validation_rows)
        .set_index("Model")
        .sort_values("PR-AUC (AP)", ascending=False)
    )

    # Select model using ranking performance on validation data only.
    best_name = str(validation_df.index[0])
    best_model = trained_models[best_name]
    best_validation_scores = validation_scores[best_name]

    # Tune the classification threshold on validation data, never on test data.
    best_threshold, validation_best_f1 = choose_f1_threshold(
        y_valid, best_validation_scores
    )

    # The held-out test set is evaluated once with the fixed validation threshold.
    test_scores = positive_class_scores(best_model, X_test)
    test_predictions = (test_scores >= best_threshold).astype(int)
    test_metrics = calculate_metrics(y_test, test_predictions, test_scores)

    return {
        "models": trained_models,
        "validation": validation_df,
        "best_name": best_name,
        "best_model": best_model,
        "best_threshold": best_threshold,
        "validation_best_f1": validation_best_f1,
        "test_metrics": test_metrics,
        "X_test": X_test,
        "y_test": y_test,
        "test_scores": test_scores,
        "test_predictions": test_predictions,
        "feature_names": feature_columns,
        "split_sizes": {
            "train": len(X_train),
            "validation": len(X_valid),
            "test": len(X_test),
        },
        "y_valid": y_valid,
        "validation_scores": best_validation_scores,
    }


# -----------------------------------------------------------------------------
# Streamlit interface
# -----------------------------------------------------------------------------
st.title("💳 Credit Card Fraud Detection")
st.write(
    "Aplikasi data mining untuk mengklasifikasikan transaksi kartu kredit "
    "menjadi transaksi normal dan transaksi yang terindikasi fraud."
)
st.info(
    "**Jenis data mining:** Klasifikasi biner  \n"
    "**Target:** `Class` — 0 = Normal, 1 = Fraud  \n"
    f"**Sumber dataset:** [Kaggle – Credit Card Fraud Detection](https://www.kaggle.com/datasets/{DATASET_SLUG})"
)

with st.sidebar:
    st.header("Sumber Dataset")
    source_option = st.radio(
        "Pilih cara memuat dataset",
        ["Unduh langsung dari Kaggle", "Unggah file CSV (cadangan)"],
        index=0,
    )

    uploaded_file = None
    if source_option == "Unggah file CSV (cadangan)":
        uploaded_file = st.file_uploader(
            "Pilih creditcard.csv",
            type=["csv"],
            help="CSV harus memiliki kolom Class dan fitur numerik.",
        )

    remove_duplicates = st.checkbox(
        "Hapus baris duplikat persis",
        value=True,
        help=(
            "Duplikat persis dihapus sebelum pembagian data. Jumlah baris yang "
            "dihapus akan ditampilkan pada ringkasan dataset."
        ),
    )

    st.divider()
    st.subheader("Pengaturan Eksperimen")
    st.write("Pembagian data: **70% / 15% / 15%**")
    st.write("Pemilihan model: **PR-AUC validasi tertinggi**")
    st.write("Threshold: **F1 terbaik pada validation**")
    st.write("Random state: **42**")


raw_df: pd.DataFrame | None = None
source_label = ""

if source_option == "Unduh langsung dari Kaggle":
    with st.spinner("Mengunduh atau membaca dataset Kaggle melalui KaggleHub..."):
        try:
            raw_df, source_label = load_kaggle_dataset()
            st.success("Dataset berhasil dimuat langsung dari Kaggle.")
        except Exception as exc:
            st.error("Dataset Kaggle tidak berhasil dimuat.")
            st.markdown(
                "**Kemungkinan penyebab:** token Kaggle belum dikonfigurasi, "
                "akses internet tidak tersedia, atau KaggleHub gagal mengunduh dataset."
            )
            st.markdown(
                "Untuk penggunaan lokal, buat file `.streamlit/secrets.toml` "
                "dan isi `KAGGLE_API_TOKEN = \"token_kaggle_anda\"`. "
                "Alternatifnya, pilih opsi **Unggah file CSV (cadangan)** di sidebar."
            )
            with st.expander("Detail kesalahan"):
                st.code(str(exc))
            st.stop()
else:
    if uploaded_file is None:
        st.info("Unggah file `creditcard.csv` melalui panel sebelah kiri.")
        st.stop()
    try:
        raw_df = load_uploaded_csv(uploaded_file.getvalue())
        source_label = f"Upload: {uploaded_file.name}"
    except Exception as exc:
        st.error(f"File CSV gagal dibaca: {exc}")
        st.stop()

try:
    df, duplicate_count, feature_columns = validate_and_prepare_data(
        raw_df,
        remove_duplicates=remove_duplicates,
    )
except Exception as exc:
    st.error(f"Dataset tidak memenuhi persyaratan: {exc}")
    st.stop()

# Clear the stored model result whenever the dataset or preprocessing changes.
data_hash = hashlib.md5(pd.util.hash_pandas_object(df, index=True).values.tobytes()).hexdigest()
dataset_signature = f"{source_label}|{data_hash}|{remove_duplicates}"
if st.session_state.get("dataset_signature") != dataset_signature:
    st.session_state.pop("training_result", None)
    st.session_state["dataset_signature"] = dataset_signature

st.subheader("1. Ringkasan Dataset")
normal_count = int((df[TARGET_COLUMN] == 0).sum())
fraud_count = int((df[TARGET_COLUMN] == 1).sum())
fraud_percentage = fraud_count / len(df) * 100
missing_total = int(df.isna().sum().sum())

metric_columns = st.columns(4)
metric_columns[0].metric("Jumlah Transaksi", f"{len(df):,}")
metric_columns[1].metric("Jumlah Fitur", f"{len(feature_columns):,}")
metric_columns[2].metric("Duplikat Ditemukan", f"{duplicate_count:,}")
metric_columns[3].metric("Missing Value", f"{missing_total:,}")
st.caption(f"Sumber: {source_label}")

left, right = st.columns([1.15, 1])
with left:
    st.markdown("#### Distribusi Kelas")
    counts = pd.Series(
        [normal_count, fraud_count],
        index=["Normal (0)", "Fraud (1)"],
        name="Jumlah transaksi",
    )
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(counts.index, counts.values)
    ax.set_ylabel("Jumlah transaksi")
    ax.set_title("Distribusi Transaksi Normal dan Fraud")
    ax.grid(axis="y", alpha=0.20)
    for bar, value in zip(bars, counts.values):
        ax.annotate(
            f"{value:,}",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            ha="center",
            va="bottom",
        )
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

with right:
    st.markdown("#### Komposisi Kelas")
    st.metric("Transaksi Normal", f"{normal_count:,}")
    st.metric("Transaksi Fraud", f"{fraud_count:,}", f"{fraud_percentage:.4f}%")
    st.warning(
        "Dataset sangat tidak seimbang. Accuracy saja tidak cukup untuk "
        "menilai model; perhatikan Precision, Recall, F1-Score, dan PR-AUC."
    )

with st.expander("Lihat 10 baris pertama"):
    st.dataframe(df.head(10), use_container_width=True)

with st.expander("Statistik deskriptif"):
    st.dataframe(df.describe().T, use_container_width=True)

with st.expander("Missing value per kolom"):
    st.dataframe(df.isna().sum().rename("Jumlah Missing Value").to_frame())

st.divider()
st.subheader("2. Pelatihan dan Pemilihan Model")
st.write(
    "Aplikasi membandingkan Dummy Classifier, Logistic Regression, Decision Tree, "
    "dan Random Forest. Model dipilih berdasarkan PR-AUC pada data validation."
)

if st.button("🚀 Mulai Pelatihan Model", type="primary", use_container_width=True):
    progress_bar = st.progress(0)
    status_box = st.status("Menyiapkan data dan melatih model...", expanded=True)
    try:
        result = train_and_evaluate(
            df,
            feature_columns,
            progress_bar,
            status_box,
        )
        st.session_state["training_result"] = result
        status_box.update(
            label="Pelatihan dan evaluasi selesai.",
            state="complete",
        )
        progress_bar.empty()
    except Exception as exc:
        status_box.update(label="Pelatihan gagal.", state="error")
        st.exception(exc)

result = st.session_state.get("training_result")
if result is None:
    st.info("Klik **Mulai Pelatihan Model** untuk melihat hasil eksperimen.")
    st.stop()

st.success(f"Model terbaik berdasarkan PR-AUC validation: **{result['best_name']}**")

st.markdown("#### Perbandingan Model pada Data Validation")
validation_table = result["validation"].copy()
st.dataframe(validation_table.style.format("{:.4f}"), use_container_width=True)

fig, ax = plt.subplots(figsize=(9, 4))
validation_table["PR-AUC (AP)"].sort_values().plot(kind="barh", ax=ax)
ax.set_xlabel("PR-AUC (Average Precision)")
ax.set_ylabel("Model")
ax.set_title("Perbandingan PR-AUC pada Data Validation")
ax.grid(axis="x", alpha=0.20)
fig.tight_layout()
st.pyplot(fig, use_container_width=True)
plt.close(fig)

st.markdown("#### Threshold Klasifikasi")
recommended_threshold = float(result["best_threshold"])
st.write(
    "Aplikasi menghitung threshold rekomendasi dari data validation. "
    "Nilai rekomendasi ini diperoleh dengan memaksimalkan F1-Score pada validation."
)

threshold = st.number_input(
    "Masukkan threshold secara langsung",
    min_value=0.0,
    max_value=1.0,
    value=recommended_threshold,
    step=0.01,
    format="%.6f",
    help=(
        "Ketik nilai 0 sampai 1. Skor fraud yang sama dengan atau lebih besar "
        "dari nilai ini akan diprediksi sebagai fraud. Nilai awal adalah "
        "threshold rekomendasi dari data validation."
    ),
)

threshold_col1, threshold_col2 = st.columns(2)
threshold_col1.metric("Threshold yang digunakan", f"{threshold:.6f}")
threshold_col2.metric("Threshold rekomendasi validation", f"{recommended_threshold:.6f}")
st.caption(
    f"F1-Score validation pada threshold rekomendasi: "
    f"{result['validation_best_f1']:.4f}. Jika threshold diubah manual, "
    "gunakan pertimbangan kebutuhan operasional atau hasil validation. "
    "Jangan memilih threshold berdasarkan hasil data testing karena dapat "
    "membuat evaluasi menjadi bias."
)

st.divider()
st.subheader("3. Evaluasi Akhir pada Data Testing")
st.caption(
    "Metrik klasifikasi dan confusion matrix dihitung ulang menggunakan angka threshold "
    "yang Anda masukkan. Untuk pelaporan penelitian, sebaiknya gunakan threshold "
    "yang telah ditetapkan dari validation sebelum melihat hasil testing."
)

test_predictions = (result["test_scores"] >= threshold).astype(int)
test_metrics = calculate_metrics(
    result["y_test"], test_predictions, result["test_scores"]
)
metric_names = ["Accuracy", "Precision", "Recall", "F1-Score", "PR-AUC (AP)", "ROC-AUC"]
metric_columns = st.columns(3)
for index, name in enumerate(metric_names):
    metric_columns[index % 3].metric(name, f"{test_metrics[name]:.4f}")

left, right = st.columns(2)
with left:
    st.markdown("#### Confusion Matrix")
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        result["y_test"],
        test_predictions,
        labels=[0, 1],
        display_labels=["Normal", "Fraud"],
        values_format=",d",
        cmap="Blues",
        colorbar=False,
        ax=ax,
    )
    ax.set_title("Confusion Matrix - Data Testing")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

with right:
    st.markdown("#### Classification Report")
    report = classification_report(
        result["y_test"],
        test_predictions,
        labels=[0, 1],
        target_names=["Normal (0)", "Fraud (1)"],
        output_dict=True,
        zero_division=0,
    )
    report_df = pd.DataFrame(report).T
    st.dataframe(report_df.style.format("{:.4f}"), use_container_width=True)

st.markdown("#### Kurva Precision-Recall")
precision_values, recall_values, _ = precision_recall_curve(
    result["y_test"], result["test_scores"]
)
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(recall_values, precision_values, label=result["best_name"])
ax.axhline(
    result["y_test"].mean(),
    linestyle="--",
    linewidth=1,
    label="Baseline proporsi fraud pada data testing",
)
ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title("Precision-Recall Curve pada Data Testing")
ax.legend()
ax.grid(alpha=0.25)
fig.tight_layout()
st.pyplot(fig, use_container_width=True)
plt.close(fig)

st.markdown("#### Unduh Hasil Prediksi Data Testing")
prediction_output = result["X_test"].copy()
prediction_output["Class_Aktual"] = result["y_test"].to_numpy()
prediction_output["Skor_Fraud"] = result["test_scores"]
prediction_output["Threshold_Digunakan"] = threshold
prediction_output["Class_Prediksi"] = test_predictions
prediction_output["Hasil_Prediksi"] = np.where(
    test_predictions == 1,
    "Fraud",
    "Normal",
)

st.download_button(
    "⬇️ Download Hasil Prediksi (CSV)",
    data=prediction_output.to_csv(index=False).encode("utf-8-sig"),
    file_name="hasil_prediksi_credit_card_fraud.csv",
    mime="text/csv",
    use_container_width=True,
)

st.divider()
st.subheader("4. Kesimpulan")
st.write(
    f"Dataset **Credit Card Fraud Detection** termasuk **klasifikasi biner** karena "
    f"target `Class` memiliki dua kategori, yaitu 0 (normal) dan 1 (fraud). "
    f"Model terbaik berdasarkan PR-AUC validation adalah **{result['best_name']}**. "
    f"Dengan threshold {threshold:.6f}, evaluasi data testing menghasilkan "
    f"Precision **{test_metrics['Precision']:.4f}**, Recall **{test_metrics['Recall']:.4f}**, "
    f"F1-Score **{test_metrics['F1-Score']:.4f}**, dan PR-AUC **{test_metrics['PR-AUC (AP)']:.4f}**."
)
st.caption(
    "Catatan: aplikasi ini dibuat untuk pembelajaran dan eksperimen akademik. "
    "Hasil model bukan satu-satunya dasar untuk memutuskan transaksi keuangan nyata."
)
