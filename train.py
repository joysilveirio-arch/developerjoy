"""
train.py - Training Model Random Forest untuk Klasifikasi Risiko Ibu Hamil

File ini menghasilkan:
- model/random_forest.pkl
- model/scaler.pkl
- model/label_encoder.pkl
- model/feature_importance.pkl
- model/metrics.json

Perbaikan utama:
- Aman untuk Windows PowerShell karena tidak memakai emoji.
- RiskLevel otomatis dinormalisasi:
  low risk  -> Low Risk
  mid risk  -> Mid Risk
  high risk -> High Risk
- File model tetap dibuat jika training berhasil.
- Menampilkan detail GridSearchCV.
- Menampilkan kalkulasi Majority Voting dari 200 Decision Tree.
"""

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

# Jumlah data testing yang akan ditampilkan voting-nya.
# Jika ingin tampilkan semua data testing, ubah jadi angka besar, misalnya 9999.
VOTING_MAX_SAMPLES = 10

RISK_LEVEL_MAP = {
    "low risk": "Low Risk",
    "low": "Low Risk",
    "l": "Low Risk",

    "mid risk": "Mid Risk",
    "middle risk": "Mid Risk",
    "medium risk": "Mid Risk",
    "mid": "Mid Risk",
    "medium": "Mid Risk",
    "m": "Mid Risk",

    "high risk": "High Risk",
    "high": "High Risk",
    "h": "High Risk",
}


def create_model_directory():
    """Membuat folder model jika belum ada."""
    os.makedirs(MODEL_DIR, exist_ok=True)
    print("[OK] Folder model siap digunakan.")


def normalize_risk_level(value):
    """Mengubah variasi penulisan RiskLevel menjadi format standar."""
    key = str(value).strip().lower()
    return RISK_LEVEL_MAP.get(key, str(value).strip())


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

    df[TARGET_COLUMN] = df[TARGET_COLUMN].apply(normalize_risk_level)

    for col in FEATURE_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    print("\nCek Missing Values:")
    missing = df[FEATURE_COLUMNS + [TARGET_COLUMN]].isnull().sum()
    if missing.sum() > 0:
        print(f"[WARNING] Ditemukan missing values: {missing[missing > 0].to_dict()}")
        df = df.dropna(subset=FEATURE_COLUMNS + [TARGET_COLUMN])
        print(f"[OK] Missing values dihapus. Data sekarang: {df.shape[0]} baris")
    else:
        print("[OK] Tidak ada missing values")

    invalid_labels = sorted(set(df[TARGET_COLUMN].unique()) - set(VALID_RISK_LEVELS))
    if invalid_labels:
        raise ValueError(
            "Ditemukan nilai RiskLevel yang tidak valid setelah normalisasi: "
            + ", ".join(map(str, invalid_labels))
            + ". Nilai yang diperbolehkan: Low Risk, Mid Risk, High Risk."
        )

    duplicates = df.duplicated().sum()
    if duplicates > 0:
        print(f"\n[WARNING] Ditemukan {duplicates} data duplikat")
        df = df.drop_duplicates()
        print(f"[OK] Duplikat dihapus. Data sekarang: {df.shape[0]} baris")
    else:
        print("[OK] Tidak ada data duplikat")

    if df.empty:
        raise ValueError("Dataset kosong setelah preprocessing.")

    class_counts = df[TARGET_COLUMN].value_counts()
    print("\nDistribusi RiskLevel setelah normalisasi:")
    for label in VALID_RISK_LEVELS:
        print(f"   {label}: {int(class_counts.get(label, 0))}")

    if df[TARGET_COLUMN].nunique() < 2:
        raise ValueError("Dataset minimal harus memiliki 2 kelas RiskLevel untuk training.")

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

    label_encoder = LabelEncoder()
    df["RiskLevel_encoded"] = label_encoder.fit_transform(df[TARGET_COLUMN])

    risk_mapping = {
        str(label): int(code)
        for label, code in zip(
            label_encoder.classes_,
            label_encoder.transform(label_encoder.classes_)
        )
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


def get_display_class_order(class_names):
    """Mengatur urutan tampilan kelas agar rapi."""
    ordered = [label for label in VALID_RISK_LEVELS if label in class_names]
    remaining = [label for label in class_names if label not in ordered]
    return ordered + remaining


def calculate_majority_voting(model, x_test_scaled, y_test, class_names, max_samples=10):
    """
    Menghitung Majority Voting dari setiap Decision Tree.

    Rumus:
    Y_hat = mode{T1(x), T2(x), ..., TB(x)}

    Artinya:
    Prediksi final dipilih dari kelas yang paling banyak mendapat vote.
    """

    print("\n" + "=" * 60)
    print("KALKULASAUN MAJORITY VOTING RANDOM FOREST")
    print("=" * 60)

    total_trees = len(model.estimators_)
    samples_to_show = min(max_samples, x_test_scaled.shape[0])
    display_class_order = get_display_class_order(class_names)

    print(f"\nTotal Decision Tree dalam model : {total_trees}")
    print(f"Jumlah data testing ditampilkan : {samples_to_show}")

    voting_records = []

    for sample_index in range(samples_to_show):
        tree_votes = []

        for tree in model.estimators_:
            tree_pred_code = int(tree.predict([x_test_scaled[sample_index]])[0])
            tree_pred_label = class_names[tree_pred_code]
            tree_votes.append(tree_pred_label)

        vote_counts = pd.Series(tree_votes).value_counts()

        final_pred_code = int(model.predict([x_test_scaled[sample_index]])[0])
        final_pred_label = class_names[final_pred_code]

        actual_code = int(y_test.iloc[sample_index]) if hasattr(y_test, "iloc") else int(y_test[sample_index])
        actual_label = class_names[actual_code]

        print("\n" + "-" * 60)
        print(f"DATA TESTING KE-{sample_index + 1}")
        print(f"Actual Class       : {actual_label}")
        print(f"Predisaun Final RF : {final_pred_label}")

        print("\nTabel Majority Voting:")
        print(f"{'Klase Risiko':15} | {'Jumlah Votu':12} | {'Persentase':10}")
        print("-" * 45)

        votes_detail = {}

        for label in display_class_order:
            vote_count = int(vote_counts.get(label, 0))
            vote_percent = (vote_count / total_trees) * 100

            votes_detail[label] = {
                "jumlah_votu": vote_count,
                "persentase": round(vote_percent, 2)
            }

            print(f"{label:15} | {vote_count:<12} | {vote_percent:>9.2f}%")

        print("-" * 45)
        print(f"Predisaun Final    : {final_pred_label}")

        voting_records.append({
            "data_testing_ke": int(sample_index + 1),
            "actual_class": actual_label,
            "final_prediction": final_pred_label,
            "total_decision_tree": int(total_trees),
            "votes": votes_detail
        })

    return voting_records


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

    cv_detail = {
        "used_grid_search": False,
        "cv": None,
        "scoring": None,
        "total_candidates": None,
        "total_fits": None,
        "best_params": None,
        "best_cv_score": None,
        "std_cv_score": None,
        "fold_scores": []
    }

    if cv_value is not None and cv_value >= 2:
        print(f"\nMelakukan hyperparameter tuning dengan CV={cv_value}...")

        param_grid = {
            "n_estimators": [100, 200],
            "max_depth": [10, 15, None],
            "min_samples_split": [2, 5],
            "min_samples_leaf": [1, 2],
        }

        total_candidates = (
            len(param_grid["n_estimators"])
            * len(param_grid["max_depth"])
            * len(param_grid["min_samples_split"])
            * len(param_grid["min_samples_leaf"])
        )

        total_fits = total_candidates * cv_value

        print("\nDetail GridSearchCV:")
        print(f"   Jumlah kandidat hyperparameter : {total_candidates}")
        print(f"   Jumlah fold CV                 : {cv_value}")
        print(f"   Total proses fitting           : {total_candidates} x {cv_value} = {total_fits}")
        print("   Scoring yang digunakan         : f1_macro")

        rf = RandomForestClassifier(
            random_state=42,
            class_weight="balanced"
        )

        grid_search = GridSearchCV(
            estimator=rf,
            param_grid=param_grid,
            cv=cv_value,
            scoring="f1_macro",
            n_jobs=-1,
            verbose=1,
            return_train_score=True
        )

        grid_search.fit(x_train_scaled, y_train)
        best_model = grid_search.best_estimator_

        best_index = grid_search.best_index_
        best_params = grid_search.best_params_
        best_cv_score = float(grid_search.best_score_)
        std_cv_score = float(grid_search.cv_results_["std_test_score"][best_index])

        print(f"\n[OK] Best Parameters: {best_params}")
        print(f"[OK] Best CV Score : {best_cv_score:.4f}")

        print("\n" + "=" * 60)
        print("DETAIL PERHITUNGAN BEST CV SCORE")
        print("=" * 60)

        print("\nF1 Macro setiap Fold untuk Best Model:")

        fold_scores = []
        for i in range(cv_value):
            fold_score = float(grid_search.cv_results_[f"split{i}_test_score"][best_index])
            fold_scores.append(fold_score)
            print(f"   Fold {i + 1}: {fold_score:.4f}")

        manual_mean = sum(fold_scores) / len(fold_scores)

        print("\nPerhitungan Mean CV Score:")
        fold_formula = " + ".join([f"{score:.4f}" for score in fold_scores])
        print(f"   ({fold_formula}) / {cv_value}")
        print(f"   Mean CV Score = {manual_mean:.4f}")

        print(f"\nStd CV Score  : {std_cv_score:.4f}")
        print(f"Best CV Score : {best_cv_score:.4f}")

        cv_detail = {
            "used_grid_search": True,
            "cv": int(cv_value),
            "scoring": "f1_macro",
            "total_candidates": int(total_candidates),
            "total_fits": int(total_fits),
            "best_params": best_params,
            "best_cv_score": best_cv_score,
            "std_cv_score": std_cv_score,
            "fold_scores": [
                {
                    "fold": int(i + 1),
                    "f1_macro": float(score)
                }
                for i, score in enumerate(fold_scores)
            ]
        }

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

    majority_voting_summary = calculate_majority_voting(
        model=best_model,
        x_test_scaled=x_test_scaled,
        y_test=y_test,
        class_names=class_names,
        max_samples=VOTING_MAX_SAMPLES
    )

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
            "importance_percent": round(float(row["importance"]) * 100, 2),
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
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "feature_columns": FEATURE_COLUMNS,
        "cv_detail": cv_detail,
        "majority_voting_summary": majority_voting_summary
    }

    return best_model, scaler, feature_importance_records, metrics


def save_model(model, scaler, label_encoder, feature_importance, metrics):
    """Menyimpan model dan artifact pendukung."""
    print("\n" + "=" * 60)
    print("MENYIMPAN MODEL")
    print("=" * 60)

    create_model_directory()

    random_forest_path = os.path.join(MODEL_DIR, "random_forest.pkl")
    scaler_path = os.path.join(MODEL_DIR, "scaler.pkl")
    label_encoder_path = os.path.join(MODEL_DIR, "label_encoder.pkl")
    feature_importance_path = os.path.join(MODEL_DIR, "feature_importance.pkl")
    metrics_path = os.path.join(MODEL_DIR, "metrics.json")

    joblib.dump(model, random_forest_path)
    joblib.dump(scaler, scaler_path)
    joblib.dump(label_encoder, label_encoder_path)
    joblib.dump(feature_importance, feature_importance_path)

    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4, ensure_ascii=False)

    print("[OK] Model disimpan ke folder 'model/'")
    print("   - random_forest.pkl")



    
    print("   - scaler.pkl")
    print("   - label_encoder.pkl")
    print("   - feature_importance.pkl")
    print("   - metrics.json")

    expected_files = [
        random_forest_path,
        scaler_path,
        label_encoder_path,
        feature_importance_path,
        metrics_path,
    ]

    missing_files = [path for path in expected_files if not os.path.exists(path)]

    if missing_files:
        raise RuntimeError(
            "Training selesai, tetapi file berikut tidak terbentuk: "
            + ", ".join(missing_files)
        )

    print("[OK] Semua file model berhasil dibuat.")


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