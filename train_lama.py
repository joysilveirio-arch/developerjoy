import os
import sys
import json
import warnings
from datetime import datetime

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

warnings.filterwarnings("ignore")

# Membantu output terminal Windows agar lebih stabil.
# Semua print di bawah tetap dibuat tanpa emoji agar aman juga saat dipanggil dari Flask subprocess.
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass


DATA_PATH = "uploads/data.csv"
MODEL_DIR = "model"

FEATURE_COLUMNS = ["Age", "SystolicBP", "DiastolicBP", "BS", "BodyTemp", "HeartRate"]
TARGET_COLUMN = "RiskLevel"

VALID_RISK_LEVELS = ["Low Risk", "Mid Risk", "High Risk"]


def create_model_directory():
    """Membuat folder model jika belum ada."""
    os.makedirs(MODEL_DIR, exist_ok=True)
    print("[OK] Folder model siap digunakan.")


def validate_dataset_columns(df):
    """Memastikan dataset memiliki kolom yang dibutuhkan."""
    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_columns = [col for col in required_columns if col not in df.columns]

    if missing_columns:
        raise ValueError(
            "Kolom berikut tidak ditemukan pada dataset: "
            + ", ".join(missing_columns)
            + ". Format wajib: Age,SystolicBP,DiastolicBP,BS,BodyTemp,HeartRate,RiskLevel"
        )


def load_and_preprocess_data(file_path=DATA_PATH):
    """Load dataset dan preprocessing."""
    print("=" * 60)
    print("MEMUAT DAN MEMPROSES DATA")
    print("=" * 60)

    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"Dataset tidak ditemukan di {file_path}. Upload file CSV terlebih dahulu."
        )

    df = pd.read_csv(file_path)
    print(f"\n[OK] Dataset dimuat: {df.shape[0]} baris, {df.shape[1]} kolom")

    validate_dataset_columns(df)

    # Rapikan nama kelas target jika ada spasi berlebih.
    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(str).str.strip()

    # Konversi kolom numerik agar error data bisa terdeteksi.
    for col in FEATURE_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Cek missing values.
    print("\nCek Missing Values:")
    missing = df[FEATURE_COLUMNS + [TARGET_COLUMN]].isnull().sum()
    if missing.sum() > 0:
        print(f"[WARNING] Ditemukan missing values: {missing[missing > 0].to_dict()}")
        df = df.dropna(subset=FEATURE_COLUMNS + [TARGET_COLUMN])
        print(f"[OK] Missing values dihapus. Data sekarang: {df.shape[0]} baris")
    else:
        print("[OK] Tidak ada missing values")

    # Validasi label RiskLevel.
    invalid_labels = sorted(set(df[TARGET_COLUMN].unique()) - set(VALID_RISK_LEVELS))
    if invalid_labels:
        raise ValueError(
            "Ditemukan nilai RiskLevel yang tidak valid: "
            + ", ".join(invalid_labels)
            + ". Nilai yang diperbolehkan: Low Risk, Mid Risk, High Risk"
        )

    # Cek duplikasi.
    duplicates = df.duplicated().sum()
    if duplicates > 0:
        print(f"\n[WARNING] Ditemukan {duplicates} data duplikat")
        df = df.drop_duplicates()
        print(f"[OK] Duplikat dihapus. Data sekarang: {df.shape[0]} baris")
    else:
        print("[OK] Tidak ada data duplikat")

    if df.empty:
        raise ValueError("Dataset kosong setelah preprocessing.")

    # Cek jumlah kelas.
    class_counts = df[TARGET_COLUMN].value_counts()
    print("\nDistribusi RiskLevel:")
    for label, count in class_counts.items():
        print(f"   {label}: {count}")

    if df[TARGET_COLUMN].nunique() < 2:
        raise ValueError("Dataset minimal harus memiliki 2 kelas RiskLevel untuk training.")

    # Cek outlier dengan IQR.
    print("\nCek Outlier:")
    outlier_count = 0

    for col in FEATURE_COLUMNS:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outliers = df[(df[col] < lower) | (df[col] > upper)].shape[0]
        outlier_count += outliers

        if outliers > 0:
            print(f"   - {col}: {outliers} outlier ditemukan")

    if outlier_count > 0:
        print(f"\n[WARNING] Total {outlier_count} outlier ditemukan, tetapi tidak dihapus.")
    else:
        print("[OK] Tidak ada outlier signifikan")

    # Encode target variable.
    label_encoder = LabelEncoder()
    df["RiskLevel_encoded"] = label_encoder.fit_transform(df[TARGET_COLUMN])

    risk_mapping = {
        str(label): int(encoded)
        for label, encoded in zip(label_encoder.classes_, label_encoder.transform(label_encoder.classes_))
    }
    print(f"\nMapping Risiko: {risk_mapping}")

    return df, label_encoder


def prepare_features(df):
    """Persiapan fitur untuk training."""
    x = df[FEATURE_COLUMNS]
    y = df["RiskLevel_encoded"]

    print(f"\nFitur yang digunakan: {FEATURE_COLUMNS}")

    return x, y


def get_safe_cv(y, max_cv=5):
    """Menentukan jumlah CV yang aman berdasarkan jumlah sampel kelas terkecil."""
    class_counts = pd.Series(y).value_counts()
    min_class_count = int(class_counts.min())

    if min_class_count < 2:
        return None

    return min(max_cv, min_class_count)


def train_random_forest(x, y, class_names):
    """Training Random Forest dengan hyperparameter tuning."""
    print("\n" + "=" * 60)
    print("TRAINING MODEL RANDOM FOREST")
    print("=" * 60)

    class_counts = pd.Series(y).value_counts()
    stratify_target = y if int(class_counts.min()) >= 2 else None

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
        stratify=stratify_target
    )

    print("\nSplit Data:")
    print(f"   Training: {x_train.shape[0]} samples")
    print(f"   Testing : {x_test.shape[0]} samples")

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    cv_value = get_safe_cv(y_train, max_cv=5)

    if cv_value is not None and cv_value >= 2:
        print(f"\nMelakukan hyperparameter tuning dengan CV={cv_value}...")

        param_grid = {
            "n_estimators": [100, 200],
            "max_depth": [10, 15, None],
            "min_samples_split": [2, 5],
            "min_samples_leaf": [1, 2]
        }

        rf = RandomForestClassifier(random_state=42, class_weight="balanced")

        grid_search = GridSearchCV(
            estimator=rf,
            param_grid=param_grid,
            cv=cv_value,
            scoring="f1_macro",
            n_jobs=-1,
            verbose=1
        )

        grid_search.fit(x_train_scaled, y_train)
        best_model = grid_search.best_estimator_

        print(f"\n[OK] Best Parameters: {grid_search.best_params_}")
        print(f"[OK] Best CV Score : {grid_search.best_score_:.4f}")

    else:
        print("\n[WARNING] Data per kelas terlalu sedikit untuk GridSearchCV.")
        print("[INFO] Training menggunakan parameter default yang stabil.")

        best_model = RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_split=2,
            min_samples_leaf=1,
            random_state=42,
            class_weight="balanced"
        )
        best_model.fit(x_train_scaled, y_train)

    y_pred = best_model.predict(x_test_scaled)

    print("\n" + "=" * 60)
    print("EVALUASI MODEL")
    print("=" * 60)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    print(f"\n[OK] Accuracy : {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"[OK] Precision: {precision:.4f}")
    print(f"[OK] Recall   : {recall:.4f}")
    print(f"[OK] F1-Score : {f1:.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            labels=list(range(len(class_names))),
            target_names=class_names,
            zero_division=0
        )
    )

    cm = confusion_matrix(y_test, y_pred, labels=list(range(len(class_names))))
    cm_df = pd.DataFrame(
        cm,
        index=[f"Actual {name}" for name in class_names],
        columns=[f"Pred {name}" for name in class_names]
    )

    print("\nConfusion Matrix:")
    print(cm_df.to_string())

    feature_importance_df = pd.DataFrame({
        "feature": list(x.columns),
        "importance": best_model.feature_importances_
    }).sort_values("importance", ascending=False)

    feature_importance_records = [
        {
            "feature": str(row["feature"]),
            "importance": float(row["importance"]),
            "importance_percent": round(float(row["importance"]) * 100, 2)
        }
        for _, row in feature_importance_df.iterrows()
    ]

    print("\nFEATURE IMPORTANCE:")
    for item in feature_importance_records:
        bar = "#" * int(item["importance"] * 50)
        print(f"   {item['feature']:12}: {item['importance']:.4f} {bar}")

    metrics = {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "confusion_matrix": cm.tolist(),
        "class_names": list(map(str, class_names)),
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }

    return best_model, scaler, feature_importance_records, metrics


def save_model(model, scaler, label_encoder, feature_importance, metrics):
    """Menyimpan model dan artifact pendukung."""
    print("\n" + "=" * 60)
    print("MENYIMPAN MODEL")
    print("=" * 60)

    create_model_directory()

    joblib.dump(model, os.path.join(MODEL_DIR, "random_forest.pkl"))
    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))
    joblib.dump(label_encoder, os.path.join(MODEL_DIR, "label_encoder.pkl"))
    joblib.dump(feature_importance, os.path.join(MODEL_DIR, "feature_importance.pkl"))

    with open(os.path.join(MODEL_DIR, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4, ensure_ascii=False)

    print("[OK] Model disimpan ke folder 'model/'")
    print("   - random_forest.pkl")
    print("   - scaler.pkl")
    print("   - label_encoder.pkl")
    print("   - feature_importance.pkl")
    print("   - metrics.json")


def main():
    """Main training pipeline."""
    create_model_directory()

    try:
        df, label_encoder = load_and_preprocess_data()
        x, y = prepare_features(df)

        model, scaler, feature_importance, metrics = train_random_forest(
            x,
            y,
            class_names=list(label_encoder.classes_)
        )

        save_model(model, scaler, label_encoder, feature_importance, metrics)

        print("\n" + "=" * 60)
        print("TRAINING SELESAI")
        print("=" * 60)

        return model, scaler, label_encoder, feature_importance, metrics

    except FileNotFoundError:
        print("\n[ERROR] Dataset tidak ditemukan.")
        print("Pastikan file CSV ada di folder 'uploads/data.csv'.")
        print("Format: Age,SystolicBP,DiastolicBP,BS,BodyTemp,HeartRate,RiskLevel")
        return None, None, None, None, None

    except Exception as error:
        print(f"\n[ERROR] {str(error)}")
        return None, None, None, None, None


if __name__ == "__main__":
    main()
