from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    jsonify,
    Response,
    send_file,
    session,
)
import pandas as pd
import numpy as np
import joblib
import os
import json
import sys
import subprocess
import csv
import io
from datetime import datetime
import warnings

warnings.filterwarnings("ignore")


# ============================================================
# KONFIGURASI DASAR
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
MODEL_DIR = os.path.join(BASE_DIR, "model")
STATIC_DIR = os.path.join(BASE_DIR, "static")
DATA_FILE = os.path.join(UPLOAD_DIR, "data.csv")
TRAIN_FILE = os.path.join(BASE_DIR, "train.py")

app = Flask(__name__)
app.secret_key = "maternal_health_secret_key_2024"
app.config["UPLOAD_FOLDER"] = UPLOAD_DIR
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024


# ============================================================
# KONFIGURASI LOGIN
# ============================================================

ADMIN_USERNAME = "admin"
ADMIN_PASSWORD = "admin123"


def is_logged_in():
    """Cek apakah user sudah login."""
    return session.get("logged_in") is True


# ============================================================
# FOLDER WAJIB
# ============================================================

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(os.path.join(STATIC_DIR, "css"), exist_ok=True)
os.makedirs(os.path.join(STATIC_DIR, "js"), exist_ok=True)

predict_js_path = os.path.join(STATIC_DIR, "js", "predict.js")
if not os.path.exists(predict_js_path):
    with open(predict_js_path, "w", encoding="utf-8") as f:
        f.write("// predict.js dibuat otomatis oleh app.py\n")


# ============================================================
# GLOBAL VARIABLE
# ============================================================

model = None
scaler = None
label_encoder = None
feature_importance = None
model_metrics = None
last_model_error = None

HISTORY_FILE = os.path.join(UPLOAD_DIR, "prediction_history.csv")

MODEL_FILES = {
    "model": os.path.join(MODEL_DIR, "random_forest.pkl"),
    "scaler": os.path.join(MODEL_DIR, "scaler.pkl"),
    "label_encoder": os.path.join(MODEL_DIR, "label_encoder.pkl"),
    "feature_importance": os.path.join(MODEL_DIR, "feature_importance.pkl"),
    "metrics": os.path.join(MODEL_DIR, "metrics.json"),
}

RISK_LEVEL_MAP = {
    "low risk": "Low Risk",
    "low": "Low Risk",
    "mid risk": "Mid Risk",
    "medium risk": "Mid Risk",
    "middle risk": "Mid Risk",
    "mid": "Mid Risk",
    "medium": "Mid Risk",
    "high risk": "High Risk",
    "high": "High Risk",
}


# ============================================================
# HELPER LOGIN
# ============================================================

@app.route("/login", methods=["GET", "POST"])
def login():
    """Halaman login."""
    if is_logged_in():
        return redirect(url_for("index"))

    error = None

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "").strip()

        if username == ADMIN_USERNAME and password == ADMIN_PASSWORD:
            session["logged_in"] = True
            session["username"] = username
            return redirect(url_for("index"))

        error = "Username ka liafuan-passe sala. Favor koko fali."

    return render_template("login.html", error=error)


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.before_request
def require_login():
    """Semua halaman wajib login, kecuali login dan file static."""
    allowed_endpoints = {
        "login",
        "static",
    }

    if request.endpoint in allowed_endpoints:
        return None

    if not is_logged_in():
        return redirect(url_for("login"))

    return None


# ============================================================
# HELPER DATA DAN MODEL
# ============================================================

def normalize_risk_level(value):
    """Normalisasi variasi penulisan RiskLevel agar konsisten."""
    key = str(value).strip().lower()
    return RISK_LEVEL_MAP.get(key, str(value).strip())


def normalize_dataset_risk_column(df):
    """Normalisasi kolom RiskLevel jika ada."""
    if "RiskLevel" in df.columns:
        df["RiskLevel"] = df["RiskLevel"].apply(normalize_risk_level)
    return df


def required_model_files_exist():
    """Cek file model inti."""
    required = [
        MODEL_FILES["model"],
        MODEL_FILES["scaler"],
        MODEL_FILES["label_encoder"],
    ]

    return all(os.path.exists(path) for path in required)


def get_missing_model_files():
    """Daftar file model inti yang belum ada."""
    required = [
        MODEL_FILES["model"],
        MODEL_FILES["scaler"],
        MODEL_FILES["label_encoder"],
    ]

    return [path for path in required if not os.path.exists(path)]


def load_model(force_reload=False):
    """Load model yang sudah dilatih."""
    global model, scaler, label_encoder, feature_importance, model_metrics, last_model_error

    if not force_reload and model is not None and scaler is not None and label_encoder is not None:
        return True

    last_model_error = None

    if not required_model_files_exist():
        missing = get_missing_model_files()
        last_model_error = "Model belum ada. File yang belum ditemukan: " + ", ".join(missing)
        print("[WARNING] " + last_model_error)
        return False

    try:
        model = joblib.load(MODEL_FILES["model"])
        scaler = joblib.load(MODEL_FILES["scaler"])
        label_encoder = joblib.load(MODEL_FILES["label_encoder"])

        if os.path.exists(MODEL_FILES["feature_importance"]):
            try:
                feature_importance = joblib.load(MODEL_FILES["feature_importance"])
            except Exception as e:
                feature_importance = []
                print("[WARNING] feature_importance.pkl gagal dimuat:", str(e))
        else:
            feature_importance = []

        if os.path.exists(MODEL_FILES["metrics"]):
            try:
                with open(MODEL_FILES["metrics"], "r", encoding="utf-8") as f:
                    model_metrics = json.load(f)
            except Exception:
                model_metrics = None
        else:
            model_metrics = None

        print("[OK] Model berhasil dimuat.")
        return True

    except Exception as e:
        last_model_error = str(e)
        print("[ERROR] Error loading model:", last_model_error)
        return False


def save_prediction_to_history(data, prediction, probabilities, recommendation):
    """Simpan prediksi ke file CSV."""
    prob_by_class = {cls: 0.0 for cls in ["Low Risk", "Mid Risk", "High Risk"]}

    if label_encoder is not None:
        for cls, prob in zip(label_encoder.classes_, probabilities):
            prob_by_class[str(cls)] = float(prob)

    history_entry = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "age": data["Age"],
        "systolic_bp": data["SystolicBP"],
        "diastolic_bp": data["DiastolicBP"],
        "blood_sugar": data["BS"],
        "body_temp": data["BodyTemp"],
        "heart_rate": data["HeartRate"],
        "prediction": prediction,
        "prob_low": round(prob_by_class.get("Low Risk", 0.0) * 100, 1),
        "prob_mid": round(prob_by_class.get("Mid Risk", 0.0) * 100, 1),
        "prob_high": round(prob_by_class.get("High Risk", 0.0) * 100, 1),
        "recommendation": recommendation["action"],
    }

    df_history = pd.DataFrame([history_entry])

    if os.path.exists(HISTORY_FILE) and os.path.getsize(HISTORY_FILE) > 0:
        try:
            existing = pd.read_csv(HISTORY_FILE)
            df_history = pd.concat([existing, df_history], ignore_index=True)
        except Exception:
            pass

    df_history.to_csv(HISTORY_FILE, index=False)
    return True


def get_prediction_history(limit=50):
    """Ambil riwayat prediksi dari CSV dan tambahkan id baris."""
    if os.path.exists(HISTORY_FILE):
        df = pd.read_csv(HISTORY_FILE)
        df = df.tail(limit).copy()
        df["id"] = df.index

        return df.to_dict("records")

    return []


def get_history_risk_summary():
    """Hitung jumlah Low Risk, Mid Risk, High Risk, dan total riwayat."""
    summary = {
        "total": 0,
        "low": 0,
        "mid": 0,
        "high": 0,
    }

    if not os.path.exists(HISTORY_FILE):
        return summary

    try:
        df = pd.read_csv(HISTORY_FILE)

        if df.empty:
            return summary

        summary["total"] = int(len(df))

        if "prediction" not in df.columns:
            return summary

        risk_series = df["prediction"].fillna("").apply(normalize_risk_level)

        summary["low"] = int((risk_series == "Low Risk").sum())
        summary["mid"] = int((risk_series == "Mid Risk").sum())
        summary["high"] = int((risk_series == "High Risk").sum())

        return summary

    except Exception as e:
        print("[WARNING] Gagal menghitung ringkasan riwayat:", str(e))
        return summary


def get_history_page_context(limit=100):
    """Siapkan semua data halaman history.html."""
    history_data = get_prediction_history(limit)
    risk_summary = get_history_risk_summary()

    return {
        "history": history_data,
        "risk_summary": risk_summary,
        "total_count": risk_summary["total"],
        "low_count": risk_summary["low"],
        "mid_count": risk_summary["mid"],
        "high_count": risk_summary["high"],
    }


def get_risk_recommendation(risk_level, probabilities, features):
    """Buat rekomendasi berdasarkan level risiko."""
    risk_factors = []

    if features["Age"] > 35:
        risk_factors.append(f"Usia >35 tahun ({features['Age']} tahun)")
    elif features["Age"] < 18:
        risk_factors.append(f"Usia remaja ({features['Age']} tahun)")

    if features["SystolicBP"] > 140:
        risk_factors.append(f"Hipertensi ({features['SystolicBP']} mmHg)")
    elif features["SystolicBP"] < 90:
        risk_factors.append(f"Hipotensi ({features['SystolicBP']} mmHg)")

    if features["BS"] > 140:
        risk_factors.append(f"Gula darah tinggi ({features['BS']} mg/dL)")
    elif features["BS"] < 70:
        risk_factors.append(f"Gula darah rendah ({features['BS']} mg/dL)")

    if features["BodyTemp"] > 37.5:
        risk_factors.append(f"Demam ({features['BodyTemp']} C)")

    if features["HeartRate"] > 100:
        risk_factors.append(f"Takikardia ({features['HeartRate']} bpm)")
    elif features["HeartRate"] < 60:
        risk_factors.append(f"Bradikardia ({features['HeartRate']} bpm)")

    recommendations = {
        "Low Risk": {
            "action": "Kontinua ANC Rutina",
            "color": "green",
            "detail": "Halo kontrol isin-rua rotina fulan-fulan. Kontinua mantein estilo moris saudavel.",
            "urgency": "Rutina",
            "icon": "fas fa-smile",
        },
        "Mid Risk": {
            "action": "Monitorizasaun Barak Liu",
            "color": "orange",
            "detail": "Halo kontrola isin-rua semana 2 dala ida. Simu edukasaun kona-ba sinál perigo durante isin-rua.",
            "urgency": "Presiza Lalais",
            "icon": "fas fa-exclamation-triangle",
        },
        "High Risk": {
            "action": "Haree ba doutór espesialista ida",
            "color": "red",
            "detail": "Konsulta ho obstetrísia ida kedas. Prepara ba partu iha ospitál.",
            "urgency": "Presiza Lalais Tebes",
            "icon": "fas fa-ambulance",
        },
    }

    rec = recommendations.get(risk_level, recommendations["Mid Risk"])
    rec["risk_factors"] = risk_factors[:3] if risk_factors else ["Tidak ada faktor risiko signifikan"]
    rec["confidence"] = f"{max(probabilities) * 100:.1f}%"

    return rec


def metric_to_percent(value):
    """Ubah nilai metrik ke persen."""
    value = float(value)

    if value <= 1:
        value *= 100

    return round(value, 2)


def build_report_from_confusion_matrix(cm, class_names):
    """Bangun classification_report dari confusion matrix."""
    from sklearn.metrics import classification_report

    y_true = []
    y_pred = []

    for actual_index, row in enumerate(cm):
        for pred_index, count in enumerate(row):
            count = int(count)

            if count > 0:
                y_true.extend([actual_index] * count)
                y_pred.extend([pred_index] * count)

    if not y_true:
        return {}

    labels = list(range(len(class_names)))

    return classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )


def get_history_export_rows():
    """Ambil seluruh riwayat dan siapkan nilai untuk ekspor."""
    columns = [
        "timestamp",
        "age",
        "systolic_bp",
        "diastolic_bp",
        "blood_sugar",
        "body_temp",
        "heart_rate",
        "prediction",
        "recommendation",
    ]

    if not os.path.exists(HISTORY_FILE):
        return []

    df = pd.read_csv(HISTORY_FILE)

    for column in columns:
        if column not in df.columns:
            df[column] = ""

    df = df.fillna("")
    rows = []

    for _, item in df.iterrows():
        rows.append({
            "timestamp": str(item["timestamp"]),
            "age": item["age"],
            "blood_pressure": f'{item["systolic_bp"]}/{item["diastolic_bp"]}',
            "blood_sugar": item["blood_sugar"],
            "body_temp": item["body_temp"],
            "heart_rate": item["heart_rate"],
            "prediction": str(item["prediction"]),
            "recommendation": str(item["recommendation"]),
        })

    return rows


# ============================================================
# ROUTE DASHBOARD
# ============================================================

@app.route("/")
def index():
    """Halaman utama dashboard."""
    model_loaded = load_model()

    stats = {
        "total": 0,
        "low": 0,
        "mid": 0,
        "high": 0,
    }

    if os.path.exists(DATA_FILE):
        try:
            df = pd.read_csv(DATA_FILE)
            df = normalize_dataset_risk_column(df)

            stats["total"] = len(df)

            if "RiskLevel" in df.columns:
                stats["low"] = len(df[df["RiskLevel"] == "Low Risk"])
                stats["mid"] = len(df[df["RiskLevel"] == "Mid Risk"])
                stats["high"] = len(df[df["RiskLevel"] == "High Risk"])

        except Exception:
            pass

    risk_distribution = [
        {"risk": "Low Risk", "count": stats["low"], "color": "#2e7d32"},
        {"risk": "Mid Risk", "count": stats["mid"], "color": "#ef6c00"},
        {"risk": "High Risk", "count": stats["high"], "color": "#c62828"},
    ]

    return render_template(
        "index.html",
        model_loaded=model_loaded,
        model_error=last_model_error,
        stats=stats,
        risk_distribution=json.dumps(risk_distribution),
    )


# ============================================================
# HELPER UPLOAD DATASET DAN TRAINING
# ============================================================

FEATURE_COLUMNS = [
    "Age",
    "SystolicBP",
    "DiastolicBP",
    "BS",
    "BodyTemp",
    "HeartRate",
]
TARGET_COLUMN = "RiskLevel"


def read_metrics_file():
    """Baca metrics.json jika tersedia."""
    if not os.path.exists(MODEL_FILES["metrics"]):
        return None

    try:
        with open(MODEL_FILES["metrics"], "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print("[WARNING] metrics.json gagal dibaca:", str(e))
        return None


def prepare_dataset_for_training(df):
    """
    Validasi dan rapikan dataset sebelum training.

    Kolom wajib:
    Age, SystolicBP, DiastolicBP, BS, BodyTemp, HeartRate, RiskLevel.
    """
    if df is None or df.empty:
        raise ValueError("Dataset kosong. Favor upload file CSV ne'ebe iha dadus.")

    # Bersihkan spasi pada nama kolom.
    df = df.copy()
    df.columns = [str(col).strip() for col in df.columns]

    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_columns = [col for col in required_columns if col not in df.columns]

    if missing_columns:
        raise ValueError(
            "Kolom dataset seidauk kompletu. Kolom ne'ebe falta: "
            + ", ".join(missing_columns)
        )

    # Ambil kolom yang dipakai model saja supaya struktur training konsisten.
    df = df[required_columns].copy()

    # Konversi fitur numerik.
    for col in FEATURE_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Normalisasi label risiko.
    df[TARGET_COLUMN] = df[TARGET_COLUMN].apply(normalize_risk_level)

    # Hapus baris kosong.
    before_drop = len(df)
    df = df.dropna(subset=required_columns).reset_index(drop=True)
    dropped_rows = before_drop - len(df)

    if df.empty:
        raise ValueError(
            "Dataset la iha baris validu depois proses limpeza. "
            "Favor cek nilai kosong atau format angka."
        )

    allowed_labels = {"Low Risk", "Mid Risk", "High Risk"}
    invalid_labels = sorted(set(df[TARGET_COLUMN].astype(str)) - allowed_labels)

    if invalid_labels:
        raise ValueError(
            "RiskLevel iha label ne'ebe la validu: "
            + ", ".join(invalid_labels)
            + ". Label validu: Low Risk, Mid Risk, High Risk."
        )

    class_count = df[TARGET_COLUMN].nunique()

    if class_count < 2:
        raise ValueError(
            "Dataset presiza minimal 2 kelas RiskLevel atu model bele aprende."
        )

    return df, dropped_rows


def build_dataset_summary(df, dropped_rows=0):
    """Buat ringkasan dataset untuk dikirim ke template."""
    risk_counts = {
        "Low Risk": 0,
        "Mid Risk": 0,
        "High Risk": 0,
    }

    if TARGET_COLUMN in df.columns:
        counts = df[TARGET_COLUMN].value_counts().to_dict()

        for key in risk_counts:
            risk_counts[key] = int(counts.get(key, 0))

    return {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "column_names": list(df.columns),
        "dropped_rows": int(dropped_rows),
        "risk_counts": risk_counts,
    }


def metric_value_to_percent(value):
    """Format metrik supaya konsisten untuk tampilan."""
    try:
        value = float(value)
    except Exception:
        return 0

    if value <= 1:
        value *= 100

    return round(value, 2)


def train_random_forest_model():
    """
    Training Random Forest langsung dari app.py.

    Output file:
    - model/random_forest.pkl
    - model/scaler.pkl
    - model/label_encoder.pkl
    - model/feature_importance.pkl
    - model/metrics.json
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        confusion_matrix,
        classification_report,
    )
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder, StandardScaler

    if not os.path.exists(DATA_FILE):
        raise FileNotFoundError("Dataset belum ada. Upload file CSV terlebih dahulu.")

    df = pd.read_csv(DATA_FILE)
    df, dropped_rows = prepare_dataset_for_training(df)

    # Simpan ulang dataset yang sudah bersih dan labelnya sudah normal.
    df.to_csv(DATA_FILE, index=False)

    x = df[FEATURE_COLUMNS].astype(float)
    y_text = df[TARGET_COLUMN].astype(str).str.strip()

    encoder = LabelEncoder()
    y = encoder.fit_transform(y_text)

    class_counts = y_text.value_counts()
    can_stratify = (
        len(df) >= 10
        and y_text.nunique() >= 2
        and class_counts.min() >= 2
    )

    if len(df) >= 10:
        stratify_value = y if can_stratify else None

        x_train, x_test, y_train, y_test = train_test_split(
            x,
            y,
            test_size=0.2,
            random_state=42,
            stratify=stratify_value,
        )
    else:
        # Untuk dataset sangat kecil, gunakan seluruh data sebagai train dan test.
        # Ini bukan evaluasi ideal, tetapi mencegah error saat demonstrasi aplikasi.
        x_train, x_test, y_train, y_test = x, x, y, y

    standard_scaler = StandardScaler()
    x_train_scaled = standard_scaler.fit_transform(x_train)
    x_test_scaled = standard_scaler.transform(x_test)

    rf_model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced",
        max_depth=None,
    )

    rf_model.fit(x_train_scaled, y_train)
    y_pred = rf_model.predict(x_test_scaled)

    labels = list(range(len(encoder.classes_)))
    class_names = [str(cls) for cls in encoder.classes_]

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(
        y_test,
        y_pred,
        labels=labels,
        average="weighted",
        zero_division=0,
    )
    recall = recall_score(
        y_test,
        y_pred,
        labels=labels,
        average="weighted",
        zero_division=0,
    )
    f1 = f1_score(
        y_test,
        y_pred,
        labels=labels,
        average="weighted",
        zero_division=0,
    )

    cm = confusion_matrix(y_test, y_pred, labels=labels)

    report = classification_report(
        y_test,
        y_pred,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    importance_rows = []

    for feature_name, value in zip(FEATURE_COLUMNS, rf_model.feature_importances_):
        importance_rows.append({
            "feature": feature_name,
            "importance": round(float(value), 6),
            "importance_percent": round(float(value) * 100, 2),
        })

    importance_rows = sorted(
        importance_rows,
        key=lambda item: item["importance"],
        reverse=True,
    )

    metrics = {
        "accuracy": round(float(accuracy), 6),
        "precision": round(float(precision), 6),
        "recall": round(float(recall), 6),
        "f1": round(float(f1), 6),
        "accuracy_percent": metric_value_to_percent(accuracy),
        "precision_percent": metric_value_to_percent(precision),
        "recall_percent": metric_value_to_percent(recall),
        "f1_percent": metric_value_to_percent(f1),
        "confusion_matrix": cm.astype(int).tolist(),
        "classification_report": report,
        "class_names": class_names,
        "feature_columns": FEATURE_COLUMNS,
        "total_rows": int(len(df)),
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "dropped_rows": int(dropped_rows),
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    os.makedirs(MODEL_DIR, exist_ok=True)

    joblib.dump(rf_model, MODEL_FILES["model"])
    joblib.dump(standard_scaler, MODEL_FILES["scaler"])
    joblib.dump(encoder, MODEL_FILES["label_encoder"])
    joblib.dump(importance_rows, MODEL_FILES["feature_importance"])

    with open(MODEL_FILES["metrics"], "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=4)

    return {
        "dataset_summary": build_dataset_summary(df, dropped_rows),
        "metrics": metrics,
        "feature_importance": importance_rows,
        "output": (
            "Training Random Forest selesai.\n"
            f"Total data: {len(df)}\n"
            f"Data training: {len(x_train)}\n"
            f"Data testing: {len(x_test)}\n"
            f"Akurasi: {metrics['accuracy_percent']}%\n"
            f"Precision: {metrics['precision_percent']}%\n"
            f"Recall: {metrics['recall_percent']}%\n"
            f"F1-score: {metrics['f1_percent']}%\n"
        ),
    }


def render_training_page(**extra_context):
    """Render halaman upload/training dengan konteks lengkap."""
    context = {
        "success": False,
        "error": None,
        "training_success": False,
        "training_error": False,
        "training_output": "",
        "dataset_exists": os.path.exists(DATA_FILE),
        "dataset_summary": None,
        "rows": 0,
        "columns": 0,
        "accuracy": None,
        "metrics": None,
        "model_loaded": required_model_files_exist(),
        "model_error": None,
    }

    if os.path.exists(DATA_FILE):
        try:
            df = pd.read_csv(DATA_FILE)
            df = normalize_dataset_risk_column(df)
            context["dataset_summary"] = build_dataset_summary(df)
            context["rows"] = int(len(df))
            context["columns"] = int(len(df.columns))
        except Exception as e:
            context["model_error"] = str(e)

    existing_metrics = read_metrics_file()

    if existing_metrics:
        context["metrics"] = existing_metrics
        context["accuracy"] = metric_value_to_percent(existing_metrics.get("accuracy", 0))

    context.update(extra_context)

    return render_template("upload.html", **context)


def process_uploaded_dataset_and_train():
    """Proses upload CSV, validasi dataset, lalu training model."""
    if "file" not in request.files:
        return render_training_page(error="Tidak ada file yang dipilih.")

    file = request.files["file"]

    if file.filename == "":
        return render_training_page(error="File tidak valid. Favor hili file CSV.")

    if not file.filename.lower().endswith(".csv"):
        return render_training_page(error="File harus berformat CSV.")

    try:
        df = pd.read_csv(file)
        df, dropped_rows = prepare_dataset_for_training(df)

        # Simpan dataset bersih sebagai data utama aplikasi.
        df.to_csv(DATA_FILE, index=False)

        dataset_summary = build_dataset_summary(df, dropped_rows)

        training_result = train_random_forest_model()

        if not load_model(force_reload=True):
            return render_training_page(
                success=True,
                training_error=True,
                training_output=(
                    training_result["output"]
                    + "\nModel dibuat, tetapi gagal dimuat: "
                    + str(last_model_error)
                ),
                dataset_summary=dataset_summary,
                rows=dataset_summary["rows"],
                columns=dataset_summary["columns"],
            )

        metrics = training_result["metrics"]

        return render_training_page(
            success=True,
            training_success=True,
            training_output=training_result["output"],
            dataset_summary=training_result["dataset_summary"],
            rows=training_result["dataset_summary"]["rows"],
            columns=training_result["dataset_summary"]["columns"],
            accuracy=metrics["accuracy_percent"],
            metrics=metrics,
        )

    except Exception as e:
        return render_training_page(
            error=str(e),
            training_error=True,
            training_output=str(e),
        )


@app.route("/upload", methods=["GET", "POST"])
def upload():
    """
    Halaman upload dataset.

    GET  : tampilkan halaman upload.
    POST : upload CSV, validasi data, training Random Forest, lalu tampilkan hasil.
    """
    if request.method == "POST":
        return process_uploaded_dataset_and_train()

    return render_training_page()


@app.route("/upload-success")
def upload_success():
    """
    Route lama tetap dipertahankan supaya link lama tidak error.
    Halaman ini sekarang diarahkan ke halaman training dengan konteks dataset/model.
    """
    return render_training_page(success=True)


@app.route("/train", methods=["GET", "POST"])
def train():
    """
    Halaman upload dan training.

    GET:
    - Tidak langsung menjalankan training.
    - Hanya menampilkan halaman upload dan status dataset/model.

    POST:
    - Jika ada file CSV, sistem upload sekaligus training.
    - Jika tidak ada file CSV, sistem training ulang memakai uploads/data.csv.
    """
    if request.method == "POST":
        if "file" in request.files and request.files["file"].filename != "":
            return process_uploaded_dataset_and_train()

        try:
            training_result = train_random_forest_model()

            if not load_model(force_reload=True):
                return render_training_page(
                    training_error=True,
                    training_output=(
                        training_result["output"]
                        + "\nModel dibuat, tetapi gagal dimuat: "
                        + str(last_model_error)
                    ),
                )

            metrics = training_result["metrics"]

            return render_training_page(
                success=True,
                training_success=True,
                training_output=training_result["output"],
                dataset_summary=training_result["dataset_summary"],
                rows=training_result["dataset_summary"]["rows"],
                columns=training_result["dataset_summary"]["columns"],
                accuracy=metrics["accuracy_percent"],
                metrics=metrics,
            )

        except Exception as e:
            return render_training_page(
                training_error=True,
                training_output=str(e),
                error=str(e),
            )

    return render_training_page()


@app.route("/predict", methods=["GET", "POST"])
def predict():
    """Halaman prediksi."""
    if not load_model():
        return render_template("predict.html", model_loaded=False, error=last_model_error)

    if request.method == "POST":
        try:
            data = {
                "Age": float(request.form["age"]),
                "SystolicBP": float(request.form["systolic_bp"]),
                "DiastolicBP": float(request.form["diastolic_bp"]),
                "BS": float(request.form["bs"]),
                "BodyTemp": float(request.form["body_temp"]),
                "HeartRate": float(request.form["heart_rate"]),
            }

            features = np.array([[
                data["Age"],
                data["SystolicBP"],
                data["DiastolicBP"],
                data["BS"],
                data["BodyTemp"],
                data["HeartRate"],
            ]])

            features_scaled = scaler.transform(features)
            prediction = model.predict(features_scaled)[0]
            probabilities = model.predict_proba(features_scaled)[0]
            risk_level = label_encoder.inverse_transform([prediction])[0]

            prob_raw = {
                "Low Risk": 0.0,
                "Mid Risk": 0.0,
                "High Risk": 0.0,
            }

            for risk, prob in zip(label_encoder.classes_, probabilities):
                prob_raw[str(risk)] = float(prob)

            prob_low = round(prob_raw.get("Low Risk", 0.0) * 100, 1)
            prob_mid = round(prob_raw.get("Mid Risk", 0.0) * 100, 1)
            prob_high = round(prob_raw.get("High Risk", 0.0) * 100, 1)

            probabilities_display = {
                "Low Risk": prob_low,
                "Mid Risk": prob_mid,
                "High Risk": prob_high,
                "low": prob_low,
                "mid": prob_mid,
                "high": prob_high,
                "low_risk": prob_low,
                "mid_risk": prob_mid,
                "high_risk": prob_high,
                "Low": prob_low,
                "Mid": prob_mid,
                "High": prob_high,
            }

            recommendation = get_risk_recommendation(risk_level, probabilities, data)

            save_prediction_to_history(
                data,
                risk_level,
                probabilities.tolist(),
                recommendation
            )

            return render_template(
                "predict.html",
                model_loaded=True,
                prediction_result=True,
                risk_level=risk_level,
                probabilities=probabilities_display,
                probabilities_raw=prob_raw,
                prob_low=prob_low,
                prob_mid=prob_mid,
                prob_high=prob_high,
                low_prob=prob_low,
                mid_prob=prob_mid,
                high_prob=prob_high,
                recommendation=recommendation,
                input_data=data,
            )

        except Exception as e:
            return render_template("predict.html", model_loaded=True, error=str(e))

    return render_template("predict.html", model_loaded=True)


@app.route("/history")
def history():
    """Halaman riwayat prediksi."""
    return render_template("history.html", **get_history_page_context(100))


@app.route("/hapus-riwayat", methods=["POST"])
def hapus_semua_riwayat():
    """Hapus semua riwayat prediksi dari file CSV."""
    try:
        if os.path.exists(HISTORY_FILE):
            os.remove(HISTORY_FILE)

        return redirect(url_for("history"))

    except Exception as e:
        context = get_history_page_context(100)
        context["error"] = f"Gagal menghapus semua riwayat: {str(e)}"

        return render_template("history.html", **context)


@app.route("/hapus-riwayat/<int:id>", methods=["POST"])
def hapus_riwayat_satu(id):
    """Hapus satu data riwayat prediksi berdasarkan id/index baris CSV."""
    try:
        if os.path.exists(HISTORY_FILE):
            df = pd.read_csv(HISTORY_FILE)

            if 0 <= id < len(df):
                df = df.drop(index=id).reset_index(drop=True)

                if len(df) == 0:
                    os.remove(HISTORY_FILE)
                else:
                    df.to_csv(HISTORY_FILE, index=False)

        return redirect(url_for("history"))

    except Exception as e:
        context = get_history_page_context(100)
        context["error"] = f"Gagal menghapus riwayat: {str(e)}"

        return render_template("history.html", **context)


@app.route("/history/export/csv")
def export_history_csv():
    """Unduh seluruh riwayat prediksi sebagai CSV."""
    rows = get_history_export_rows()

    if not rows:
        return redirect(url_for("history"))

    output = io.StringIO(newline="")
    output.write("\ufeff")
    writer = csv.writer(output)

    writer.writerow([
        "Tempu",
        "Idade",
        "Presaun Raan (S/D)",
        "Acucar iha Raan (mmol/L)",
        "Temperatura (F)",
        "Batimentu Fuan",
        "Rezultadu",
        "Rekomendasaun",
    ])

    for item in rows:
        writer.writerow([
            item["timestamp"],
            item["age"],
            item["blood_pressure"],
            item["blood_sugar"],
            item["body_temp"],
            item["heart_rate"],
            item["prediction"],
            item["recommendation"],
        ])

    filename = datetime.now().strftime("istoriku_predisaun_%Y%m%d_%H%M%S.csv")

    return Response(
        output.getvalue(),
        mimetype="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Cache-Control": "no-store",
        },
    )


@app.route("/history/export/pdf")
def export_history_pdf():
    """Unduh seluruh riwayat prediksi sebagai PDF."""
    rows = get_history_export_rows()

    if not rows:
        return redirect(url_for("history"))

    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4, landscape
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import mm
        from reportlab.platypus import (
            SimpleDocTemplate,
            Table,
            TableStyle,
            Paragraph,
            Spacer,
        )
    except ImportError:
        context = get_history_page_context(100)
        context["error"] = (
            "Biblioteka ReportLab seidauk instala. "
            "Halao komandu: py -m pip install reportlab"
        )

        return render_template("history.html", **context)

    buffer = io.BytesIO()
    filename = datetime.now().strftime("istoriku_predisaun_%Y%m%d_%H%M%S.pdf")

    document = SimpleDocTemplate(
        buffer,
        pagesize=landscape(A4),
        rightMargin=10 * mm,
        leftMargin=10 * mm,
        topMargin=12 * mm,
        bottomMargin=12 * mm,
        title="Istoriku Predisaun Risku Maternal",
        author="Maternal Risk AI",
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "HistoryTitle",
        parent=styles["Title"],
        fontSize=17,
        leading=21,
        textColor=colors.HexColor("#12324A"),
        spaceAfter=4,
    )

    meta_style = ParagraphStyle(
        "HistoryMeta",
        parent=styles["Normal"],
        fontSize=8,
        leading=11,
        textColor=colors.HexColor("#52606D"),
    )

    cell_style = ParagraphStyle(
        "HistoryCell",
        parent=styles["BodyText"],
        fontSize=7.2,
        leading=9.2,
        wordWrap="CJK",
    )

    header_style = ParagraphStyle(
        "HistoryHeader",
        parent=cell_style,
        textColor=colors.white,
        alignment=1,
        fontSize=7.4,
        leading=9,
    )

    story = [
        Paragraph("Istoriku Predisaun Risku Maternal", title_style),
        Paragraph(
            f"Total rejistu: {len(rows)} | Data export: "
            f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            meta_style,
        ),
        Spacer(1, 8),
    ]

    headers = [
        "Tempu",
        "Idade",
        "Presaun Raan",
        "Acucar Raan",
        "Temperatura",
        "Batimentu Fuan",
        "Rezultadu",
        "Rekomendasaun",
    ]

    table_data = [[Paragraph(f"<b>{value}</b>", header_style) for value in headers]]

    for item in rows:
        table_data.append([
            Paragraph(str(item["timestamp"]), cell_style),
            Paragraph(str(item["age"]), cell_style),
            Paragraph(str(item["blood_pressure"]), cell_style),
            Paragraph(str(item["blood_sugar"]), cell_style),
            Paragraph(f'{item["body_temp"]} F', cell_style),
            Paragraph(str(item["heart_rate"]), cell_style),
            Paragraph(str(item["prediction"]), cell_style),
            Paragraph(str(item["recommendation"]), cell_style),
        ])

    table = Table(
        table_data,
        repeatRows=1,
        colWidths=[
            29 * mm,
            17 * mm,
            23 * mm,
            24 * mm,
            22 * mm,
            23 * mm,
            24 * mm,
            78 * mm,
        ],
    )

    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1769C2")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("ALIGN", (0, 0), (-1, 0), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#D6DEE8")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F4F7FA")]),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))

    story.append(table)
    document.build(story)
    buffer.seek(0)

    return send_file(
        buffer,
        as_attachment=True,
        download_name=filename,
        mimetype="application/pdf",
        max_age=0,
    )


@app.route("/statistics")
def statistics():
    """Halaman statistik."""
    if not os.path.exists(DATA_FILE):
        return render_template("statistics.html", data_available=False)

    try:
        df = pd.read_csv(DATA_FILE)
        df = normalize_dataset_risk_column(df)

        stats_numeric = {}
        numeric_cols = [
            "Age",
            "SystolicBP",
            "DiastolicBP",
            "BS",
            "BodyTemp",
            "HeartRate",
        ]

        for col in numeric_cols:
            if col in df.columns:
                stats_numeric[col] = {
                    "mean": round(df[col].mean(), 2),
                    "median": round(df[col].median(), 2),
                    "std": round(df[col].std(), 2),
                    "min": round(df[col].min(), 2),
                    "max": round(df[col].max(), 2),
                }

        risk_dist = df["RiskLevel"].value_counts().to_dict() if "RiskLevel" in df.columns else {}

        risk_stats = {}

        for risk in ["Low Risk", "Mid Risk", "High Risk"]:
            risk_df = df[df["RiskLevel"] == risk] if "RiskLevel" in df.columns else pd.DataFrame()

            risk_stats[risk] = {
                "count": len(risk_df),
                "percentage": round(len(risk_df) / len(df) * 100, 2) if len(df) > 0 else 0,
                "avg_age": round(risk_df["Age"].mean(), 1) if len(risk_df) > 0 else 0,
                "avg_bp_systolic": round(risk_df["SystolicBP"].mean(), 1) if len(risk_df) > 0 else 0,
                "avg_bs": round(risk_df["BS"].mean(), 1) if len(risk_df) > 0 else 0,
            }

        chart_data = {
            "risk_distribution": [{"risk": k, "count": v} for k, v in risk_dist.items()],
            "age_distribution": df["Age"].value_counts().sort_index().head(20).to_dict() if "Age" in df.columns else {},
            "bp_distribution": df["SystolicBP"].value_counts().sort_index().head(20).to_dict() if "SystolicBP" in df.columns else {},
        }

        return render_template(
            "statistics.html",
            data_available=True,
            stats_numeric=stats_numeric,
            risk_stats=risk_stats,
            chart_data=json.dumps(chart_data),
        )

    except Exception as e:
        return render_template(
            "statistics.html",
            data_available=False,
            error=str(e),
        )


@app.route("/accuracy")
def accuracy():
    """Halaman akurasi model."""
    if not load_model():
        return render_template(
            "accuracy.html",
            model_loaded=False,
            error=last_model_error,
            metrics=None,
            confusion_matrix=[],
            confusion_matrix_norm=[],
            classification_report={},
        )

    try:
        if model_metrics and "confusion_matrix" in model_metrics:
            class_names = model_metrics.get("class_names", list(label_encoder.classes_))
            cm = np.array(model_metrics["confusion_matrix"], dtype=int)

            metrics = dict(model_metrics)
            metrics["accuracy"] = metric_to_percent(model_metrics.get("accuracy", 0))
            metrics["precision"] = metric_to_percent(model_metrics.get("precision", 0))
            metrics["recall"] = metric_to_percent(model_metrics.get("recall", 0))
            metrics["f1"] = metric_to_percent(model_metrics.get("f1", 0))
            metrics["cv_detail"] = model_metrics.get("cv_detail", {})
            metrics["majority_voting_summary"] = model_metrics.get("majority_voting_summary", [])
            metrics["confusion_matrix"] = model_metrics.get("confusion_matrix", [])
            metrics["class_names"] = class_names

            row_sums = cm.sum(axis=1)[:, np.newaxis]

            cm_normalized = np.divide(
                cm.astype("float"),
                row_sums,
                out=np.zeros_like(cm, dtype=float),
                where=row_sums != 0,
            )

            cm_normalized = (cm_normalized * 100).round(1)

            report = build_report_from_confusion_matrix(cm, class_names)

            return render_template(
                "accuracy.html",
                model_loaded=True,
                error=None,
                metrics=metrics,
                confusion_matrix=cm.tolist(),
                confusion_matrix_norm=cm_normalized.tolist(),
                classification_report=report,
            )

        if not os.path.exists(DATA_FILE):
            return render_template(
                "accuracy.html",
                model_loaded=True,
                error="Dataset belum tersedia. Upload dataset dan lakukan training terlebih dahulu.",
                metrics=None,
                confusion_matrix=[],
                confusion_matrix_norm=[],
                classification_report={},
            )

        df = pd.read_csv(DATA_FILE)
        df = normalize_dataset_risk_column(df)

        feature_cols = [
            "Age",
            "SystolicBP",
            "DiastolicBP",
            "BS",
            "BodyTemp",
            "HeartRate",
        ]

        x = df[feature_cols]
        y = label_encoder.transform(df["RiskLevel"].astype(str).str.strip())

        x_scaled = scaler.transform(x)
        y_pred = model.predict(x_scaled)

        from sklearn.metrics import (
            accuracy_score,
            precision_score,
            recall_score,
            f1_score,
            confusion_matrix,
            classification_report,
        )

        metrics = {
            "accuracy": round(accuracy_score(y, y_pred) * 100, 2),
            "precision": round(precision_score(y, y_pred, average="weighted", zero_division=0) * 100, 2),
            "recall": round(recall_score(y, y_pred, average="weighted", zero_division=0) * 100, 2),
            "f1": round(f1_score(y, y_pred, average="weighted", zero_division=0) * 100, 2),
            "cv_detail": {},
            "majority_voting_summary": [],
            "class_names": list(label_encoder.classes_),
        }

        labels = list(range(len(label_encoder.classes_)))
        cm = confusion_matrix(y, y_pred, labels=labels)

        row_sums = cm.sum(axis=1)[:, np.newaxis]

        cm_normalized = np.divide(
            cm.astype("float"),
            row_sums,
            out=np.zeros_like(cm, dtype=float),
            where=row_sums != 0,
        )

        cm_normalized = (cm_normalized * 100).round(1)

        report = classification_report(
            y,
            y_pred,
            labels=labels,
            target_names=label_encoder.classes_,
            output_dict=True,
            zero_division=0,
        )

        return render_template(
            "accuracy.html",
            model_loaded=True,
            error=None,
            metrics=metrics,
            confusion_matrix=cm.tolist(),
            confusion_matrix_norm=cm_normalized.tolist(),
            classification_report=report,
        )

    except Exception as e:
        return render_template(
            "accuracy.html",
            model_loaded=True,
            error=str(e),
            metrics=None,
            confusion_matrix=[],
            confusion_matrix_norm=[],
            classification_report={},
        )


@app.route("/ranking")
def ranking():
    """Halaman ranking risiko pasien berdasarkan dataset dan model prediksi."""
    if not load_model():
        return render_template(
            "ranking.html",
            model_loaded=False,
            ranking_data=[],
            ranking_error=last_model_error,
            ranking_generated_at=datetime.now().strftime("%m/%d/%Y, %I:%M:%S %p"),
        )

    if not os.path.exists(DATA_FILE):
        return render_template(
            "ranking.html",
            model_loaded=True,
            ranking_data=[],
            ranking_error="Dataset belum tersedia. Upload dataset dan train model terlebih dahulu.",
            ranking_generated_at=datetime.now().strftime("%m/%d/%Y, %I:%M:%S %p"),
        )

    try:
        df = pd.read_csv(DATA_FILE)
        df = normalize_dataset_risk_column(df)

        feature_cols = [
            "Age",
            "SystolicBP",
            "DiastolicBP",
            "BS",
            "BodyTemp",
            "HeartRate",
        ]

        missing_cols = [col for col in feature_cols if col not in df.columns]

        if missing_cols:
            return render_template(
                "ranking.html",
                model_loaded=True,
                ranking_data=[],
                ranking_error="Kolom dataset belum lengkap: " + ", ".join(missing_cols),
                ranking_generated_at=datetime.now().strftime("%m/%d/%Y, %I:%M:%S %p"),
            )

        possible_id_cols = [
            "PatientID",
            "PatientId",
            "patient_id",
            "ID",
            "Id",
            "id",
        ]

        id_col = next((col for col in possible_id_cols if col in df.columns), None)

        x = df[feature_cols].astype(float)
        x_scaled = scaler.transform(x)
        y_pred = model.predict(x_scaled)
        y_prob = model.predict_proba(x_scaled)

        class_names = [normalize_risk_level(cls) for cls in label_encoder.classes_]

        risk_weight = {
            "High Risk": 3,
            "Mid Risk": 2,
            "Low Risk": 1,
        }

        ranking_rows = []

        for i, row in df.iterrows():
            risk_level = normalize_risk_level(label_encoder.inverse_transform([y_pred[i]])[0])
            prob_map = {}

            for cls, prob in zip(class_names, y_prob[i]):
                prob_map[normalize_risk_level(cls)] = float(prob)

            risk_probability = prob_map.get(risk_level, float(max(y_prob[i])))
            risk_probability = round(risk_probability * 100, 1)

            if risk_level == "High Risk":
                status = "RUJUK"
                risk_class = "high"
            elif risk_level == "Mid Risk":
                status = "MONITOR"
                risk_class = "mid"
            else:
                status = "RUTIN"
                risk_class = "low"

            if id_col:
                patient_id = str(row[id_col])
            else:
                patient_id = f"P{i + 1:04d}"

            ranking_rows.append({
                "rank": 0,
                "patient_id": patient_id,
                "probability": risk_probability,
                "status": status,
                "risk_level": risk_level,
                "risk_class": risk_class,
                "age": round(float(row["Age"]), 1),
                "systolic_bp": round(float(row["SystolicBP"]), 1),
                "diastolic_bp": round(float(row["DiastolicBP"]), 1),
                "blood_sugar": round(float(row["BS"]), 1),
                "body_temp": round(float(row["BodyTemp"]), 1),
                "heart_rate": round(float(row["HeartRate"]), 1),
                "risk_order": risk_weight.get(risk_level, 0),
            })

        ranking_rows = sorted(
            ranking_rows,
            key=lambda item: (item["risk_order"], item["probability"]),
            reverse=True,
        )

        for rank, item in enumerate(ranking_rows, start=1):
            item["rank"] = rank

        return render_template(
            "ranking.html",
            model_loaded=True,
            ranking_data=ranking_rows,
            ranking_error=None,
            ranking_generated_at=datetime.now().strftime("%m/%d/%Y, %I:%M:%S %p"),
        )

    except Exception as e:
        return render_template(
            "ranking.html",
            model_loaded=True,
            ranking_data=[],
            ranking_error=str(e),
            ranking_generated_at=datetime.now().strftime("%m/%d/%Y, %I:%M:%S %p"),
        )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """API endpoint untuk prediksi."""
    if not load_model():
        return jsonify({
            "error": "Model belum tersedia",
            "detail": last_model_error,
        }), 503

    try:
        data = request.json

        features = np.array([[
            data["Age"],
            data["SystolicBP"],
            data["DiastolicBP"],
            data["BS"],
            data["BodyTemp"],
            data["HeartRate"],
        ]])

        features_scaled = scaler.transform(features)
        prediction = model.predict(features_scaled)[0]
        probabilities = model.predict_proba(features_scaled)[0]
        risk_level = label_encoder.inverse_transform([prediction])[0]

        prob_dict = {
            "Low Risk": 0.0,
            "Mid Risk": 0.0,
            "High Risk": 0.0,
        }

        for risk, prob in zip(label_encoder.classes_, probabilities):
            prob_dict[str(risk)] = float(prob)

        return jsonify({
            "risk_level": risk_level,
            "probabilities": prob_dict,
            "probabilities_percent": {
                "Low Risk": round(prob_dict.get("Low Risk", 0.0) * 100, 1),
                "Mid Risk": round(prob_dict.get("Mid Risk", 0.0) * 100, 1),
                "High Risk": round(prob_dict.get("High Risk", 0.0) * 100, 1),
            },
        })

    except Exception as e:
        return jsonify({
            "error": str(e),
        }), 500


# ============================================================
# RUN SERVER
# ============================================================

if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True,
        use_reloader=False,
        threaded=True,
    )
