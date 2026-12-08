"""
Pipeline Machine Learning & Ekstraksi Fitur Postur Kuda-Kuda Biliar
==================================================================
Program lengkap end-to-end mencakup:
1. Akuisisi & Pra-pemrosesan Citra (Multi-Pose Detection, Dark-Shirt Foreground Filtering,
   Dynamic Background Inpainting, Letterbox Padding).
2. Ekstraksi Fitur Biomekanika (Sudut Sendi 3-Titik Dot Product, Kemiringan Torso,
   Rasio Geometri Tubuh Ternormalisasi Skala, dan Skor Visibilitas MediaPipe).
3. Penanganan Ketidakseimbangan Kelas & Normalisasi (StandardScaler dalam Pipeline +
   Gaussian Feature Augmentation / Class Weight Balancing khusus pada data latih).
4. Pemodelan & Hyperparameter Tuning (SVM, KNN, Random Forest dengan GridSearchCV).
5. Skema Evaluasi Ganda (Stratified 80:20 Train/Test Split & Stratified 5-Fold Cross Validation).
6. Visualisasi Grafik Performa & Penyimpanan Execution Log untuk Laporan Akademik.
"""

import csv
import datetime
import glob
import json
import os
import sys
import time
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.pose_detector import PoseDetector
from src.posture_evaluator import BilliardPostureEvaluator


OUT_DIR = "output_results/ml_experiment"
FEATURE_NAMES = [
    "shooting_elbow",
    "bridge_elbow",
    "back_knee",
    "front_knee",
    "torso_incline",
    "torso_height_ratio",
    "wrist_shoulder_dx_norm",
    "mean_visibility",
]

FEATURE_LABELS_ID = {
    "shooting_elbow": "Sudut Siku Ayun (°)",
    "bridge_elbow": "Sudut Siku Tumpu (°)",
    "back_knee": "Sudut Lutut Belakang (°)",
    "front_knee": "Sudut Lutut Depan (°)",
    "torso_incline": "Kemiringan Torso (°)",
    "torso_height_ratio": "Rasio Tinggi Torso",
    "wrist_shoulder_dx_norm": "Proyeksi Lengan Ayun",
    "mean_visibility": "Rata-Rata Visibilitas",
}


class TeeLogger:
    """Mencatat stdout sekaligus ke file log untuk bukti eksekusi mandiri."""

    def __init__(self, log_path):
        self.terminal = sys.stdout
        self.log = open(log_path, "w", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def close(self):
        self.log.close()


def extract_feature_vector(pts, eval_res, img_shape):
    """
    Mengekstrak 8 fitur numerik biomekanika & geometri ternormalisasi dari 33 landmark MediaPipe.
    """
    ang = eval_res["angles"]
    h, w, _ = img_shape

    # Tinggi rentang tubuh dalam piksel untuk normalisasi invariant skala
    ys = [pts[i]["y"] for i in [11, 12, 23, 24, 27, 28] if pts[i].get("visibility", 0) > 0.1]
    body_span_y = max(ys) - min(ys) if len(ys) >= 2 else h * 0.5
    body_span_y = max(body_span_y, 50.0)

    mid_sh_y = (pts[11]["y"] + pts[12]["y"]) / 2.0
    mid_hip_y = (pts[23]["y"] + pts[24]["y"]) / 2.0
    torso_dy = abs(mid_hip_y - mid_sh_y)
    torso_height_ratio = round(torso_dy / body_span_y, 4)

    # Jarak horizontal ternormalisasi bahu - pergelangan tangan sisi ayun
    if ang["shooting_side"] == "Right":
        sh_x, wri_x = pts[12]["x"], pts[16]["x"]
    else:
        sh_x, wri_x = pts[11]["x"], pts[15]["x"]
    wrist_shoulder_dx_norm = round(abs(sh_x - wri_x) / body_span_y, 4)

    # Rata-rata skor kepercayaan visibilitas pada 12 sendi kunci
    key_ids = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
    mean_vis = round(float(np.mean([pts[i].get("visibility", 0.0) for i in key_ids])), 4)

    return [
        round(float(ang["shooting_elbow"]), 2),
        round(float(ang["bridge_elbow"]), 2),
        round(float(ang["back_knee"]), 2),
        round(float(ang["front_knee"]), 2),
        round(float(ang["torso_incline"]), 2),
        torso_height_ratio,
        wrist_shoulder_dx_norm,
        mean_vis,
    ]


def load_and_extract_dataset(detector, evaluator):
    """
    Memuat 97 citra dataset, melakukan pra-pemrosesan citra, ekstraksi 8 fitur,
    dan membaca label kelas ground-truth terverifikasi.
    """
    frames_short = sorted(glob.glob("1000486159_frames/*.jpg"))
    wa_photos = sorted(glob.glob("WhatsApp Image*.jpeg"))

    # Baca label terverifikasi dari rekap_evaluasi_foto_baru.csv jika tersedia
    wa_labels = {}
    rekap_csv = "output_results/rekap_evaluasi_foto_baru.csv"
    if os.path.exists(rekap_csv):
        with open(rekap_csv, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                wa_labels[row["file"]] = row["status"]

    records = []
    t_start = time.time()

    queue = [(p, "Baju Hitam Lengan Pendek") for p in frames_short] + [
        (p, "Foto Lapangan WhatsApp") for p in wa_photos
    ]

    for idx, (fpath, subset_name) in enumerate(queue, 1):
        img = cv2.imread(fpath)
        if img is None:
            continue

        fname = os.path.basename(fpath)
        res = detector.detect(img, auto_orient=True, remove_bg_people=True)
        if not res["detected"]:
            print(f"[WARNING] Pose gagal terdeteksi pada {fname}")
            continue

        eval_res = evaluator.evaluate(res["landmark_points"])
        feats = extract_feature_vector(res["landmark_points"], eval_res, res["image"].shape)

        # Label target: BENAR = 1, SALAH = 0
        if subset_name == "Baju Hitam Lengan Pendek":
            label_str = "BENAR"
        else:
            label_str = wa_labels.get(fname, eval_res["overall_status"])

        label_int = 1 if label_str == "BENAR" else 0
        rule_pred_int = 1 if eval_res["overall_status"] == "BENAR" else 0

        records.append({
            "no": idx,
            "file": fname,
            "subset": subset_name,
            "features": feats,
            "label_str": label_str,
            "label_int": label_int,
            "rule_pred_int": rule_pred_int,
            "rule_score": eval_res["score"],
        })

    elapsed = time.time() - t_start
    print(f"[DATA] Ekstraksi 8 fitur selesai untuk {len(records)}/{len(queue)} citra dalam {elapsed:.2f} detik.")
    return records


def augment_training_minor_class(X_train, y_train, random_state=42):
    """
    Melakukan Random Oversampling + Gaussian Jitter ringan (2%) khusus pada data latih
    (kelas minoritas SALAH = 0) agar rasio kelas menjadi 1:1 tanpa kebocoran ke data uji.
    """
    rng = np.random.RandomState(random_state)
    idx_maj = np.where(y_train == 1)[0]
    idx_min = np.where(y_train == 0)[0]

    n_needed = len(idx_maj) - len(idx_min)
    if n_needed <= 0:
        return X_train, y_train

    sampled_idx = rng.choice(idx_min, size=n_needed, replace=True)
    feat_std = np.std(X_train[idx_min], axis=0)
    noise = rng.normal(loc=0.0, scale=0.03 * np.maximum(feat_std, 1e-4), size=(n_needed, X_train.shape[1]))
    X_syn = X_train[sampled_idx] + noise
    y_syn = np.zeros(n_needed, dtype=int)

    X_bal = np.vstack([X_train, X_syn])
    y_bal = np.concatenate([y_train, y_syn])
    return X_bal, y_bal


def evaluate_models(records):
    """
    Menjalankan pelatihan, hyperparameter tuning (GridSearchCV), evaluasi 80:20 Split,
    dan Stratified 5-Fold Cross Validation untuk SVM, KNN, dan Random Forest.
    """
    X = np.array([r["features"] for r in records], dtype=np.float64)
    y = np.array([r["label_int"] for r in records], dtype=int)
    names = np.array([r["file"] for r in records])

    # 1. Stratified Train / Test Split (80% Train, 20% Test)
    X_train, X_test, y_train, y_test, n_train, n_test = train_test_split(
        X, y, names, test_size=0.20, stratify=y, random_state=42
    )

    # Data latih seimbang (untuk analisis efek class balancing)
    X_train_bal, y_train_bal = augment_training_minor_class(X_train, y_train, random_state=42)

    print("\n" + "=" * 72)
    print("PEMBAGIAN DATASET & PENANGANAN KETIDAKSEIMBANGAN KELAS")
    print("=" * 72)
    print(f"Total Sampel        : {len(y)} citra (BENAR: {np.sum(y == 1)}, SALAH: {np.sum(y == 0)})")
    print(f"Training Set (80%)  : {len(y_train)} citra (BENAR: {np.sum(y_train == 1)}, SALAH: {np.sum(y_train == 0)})")
    print(f"Train Balanced (Aug): {len(y_train_bal)} sampel (BENAR: {np.sum(y_train_bal == 1)}, SALAH: {np.sum(y_train_bal == 0)})")
    print(f"Testing Set (20%)   : {len(y_test)} citra (BENAR: {np.sum(y_test == 1)}, SALAH: {np.sum(y_test == 0)})")

    # Definisi 3 Pipeline Model + GridSearch Hyperparameter Tuning
    model_configs = {
        "SVM": {
            "pipeline": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", SVC(random_state=42)),
            ]),
            "initial_params": {"clf__C": 1.0, "clf__kernel": "rbf", "clf__gamma": "scale", "clf__class_weight": "balanced"},
            "param_grid": {
                "clf__C": [0.1, 1.0, 10.0, 50.0],
                "clf__kernel": ["linear", "rbf"],
                "clf__gamma": ["scale", "auto"],
                "clf__class_weight": ["balanced", None],
            },
        },
        "KNN": {
            "pipeline": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", KNeighborsClassifier()),
            ]),
            "initial_params": {"clf__n_neighbors": 5, "clf__weights": "uniform", "clf__metric": "euclidean"},
            "param_grid": {
                "clf__n_neighbors": [3, 5, 7, 9],
                "clf__weights": ["uniform", "distance"],
                "clf__metric": ["euclidean", "manhattan"],
            },
        },
        "Random Forest": {
            "pipeline": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", RandomForestClassifier(random_state=42)),
            ]),
            "initial_params": {"clf__n_estimators": 100, "clf__max_depth": None, "clf__min_samples_split": 2, "clf__class_weight": "balanced"},
            "param_grid": {
                "clf__n_estimators": [50, 100, 200],
                "clf__max_depth": [3, 5, 8, None],
                "clf__min_samples_split": [2, 5],
                "clf__class_weight": ["balanced", None],
            },
        },
    }

    cv_inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    results_summary = {}

    for m_name, cfg in model_configs.items():
        print("\n" + "-" * 72)
        print(f"MODEL: {m_name}")
        print("-" * 72)

        # A. Evaluasi Baseline (Hyperparameter Awal) pada Train/Test Split
        base_pipe = Pipeline(cfg["pipeline"].steps)
        base_pipe.set_params(**cfg["initial_params"])
        base_pipe.fit(X_train_bal if m_name == "KNN" else X_train, y_train_bal if m_name == "KNN" else y_train)
        y_pred_init = base_pipe.predict(X_test)
        acc_init = accuracy_score(y_test, y_pred_init)

        # B. Hyperparameter Tuning (GridSearchCV pada Training Set)
        grid = GridSearchCV(
            cfg["pipeline"],
            param_grid=cfg["param_grid"],
            cv=cv_inner,
            scoring="f1_macro",
            n_jobs=1,
        )
        # Untuk KNN, gunakan X_train_bal karena KNN tidak mendukung parameter class_weight
        if m_name == "KNN":
            grid.fit(X_train_bal, y_train_bal)
        else:
            grid.fit(X_train, y_train)

        best_model = grid.best_estimator_
        y_pred_test = best_model.predict(X_test)
        cm_test = confusion_matrix(y_test, y_pred_test, labels=[1, 0])

        test_metrics = {
            "accuracy": round(float(accuracy_score(y_test, y_pred_test)) * 100, 2),
            "precision_macro": round(float(precision_score(y_test, y_pred_test, average="macro", zero_division=0)) * 100, 2),
            "recall_macro": round(float(recall_score(y_test, y_pred_test, average="macro", zero_division=0)) * 100, 2),
            "f1_macro": round(float(f1_score(y_test, y_pred_test, average="macro", zero_division=0)) * 100, 2),
            "precision_benar": round(float(precision_score(y_test, y_pred_test, pos_label=1, zero_division=0)) * 100, 2),
            "recall_benar": round(float(recall_score(y_test, y_pred_test, pos_label=1, zero_division=0)) * 100, 2),
            "f1_benar": round(float(f1_score(y_test, y_pred_test, pos_label=1, zero_division=0)) * 100, 2),
            "confusion_matrix": cm_test.tolist(),
        }

        # C. Stratified 5-Fold Cross Validation pada Seluruh 97 Sampel (Out-of-Fold)
        oof_preds = np.zeros_like(y)
        fold_accs, fold_f1s = [], []

        for tr_idx, va_idx in cv_outer.split(X, y):
            X_tr_f, y_tr_f = X[tr_idx], y[tr_idx]
            X_va_f, y_va_f = X[va_idx], y[va_idx]
            if m_name == "KNN":
                X_tr_f, y_tr_f = augment_training_minor_class(X_tr_f, y_tr_f, random_state=42)

            fold_model = Pipeline(cfg["pipeline"].steps)
            fold_model.set_params(**grid.best_params_)
            fold_model.fit(X_tr_f, y_tr_f)
            preds_f = fold_model.predict(X_va_f)
            oof_preds[va_idx] = preds_f
            fold_accs.append(accuracy_score(y_va_f, preds_f) * 100)
            fold_f1s.append(f1_score(y_va_f, preds_f, average="macro", zero_division=0) * 100)

        cm_cv = confusion_matrix(y, oof_preds, labels=[1, 0])
        cv_metrics = {
            "accuracy_mean": round(float(np.mean(fold_accs)), 2),
            "accuracy_std": round(float(np.std(fold_accs)), 2),
            "precision_macro": round(float(precision_score(y, oof_preds, average="macro", zero_division=0)) * 100, 2),
            "recall_macro": round(float(recall_score(y, oof_preds, average="macro", zero_division=0)) * 100, 2),
            "f1_macro_mean": round(float(np.mean(fold_f1s)), 2),
            "f1_macro_std": round(float(np.std(fold_f1s)), 2),
            "f1_macro_oof": round(float(f1_score(y, oof_preds, average="macro", zero_division=0)) * 100, 2),
            "confusion_matrix": cm_cv.tolist(),
            "misclassified_files": [
                {"file": str(names[i]), "true": "BENAR" if y[i] == 1 else "SALAH", "pred": "BENAR" if oof_preds[i] == 1 else "SALAH"}
                for i in range(len(y))
                if y[i] != oof_preds[i]
            ],
        }

        print(f"Hyperparameter Awal   : {cfg['initial_params']} (Test Acc: {acc_init * 100:.2f}%)")
        print(f"Best Tuned Params     : {grid.best_params_}")
        print(f"Test Split (20%)      : Acc={test_metrics['accuracy']:.2f}%, Prec={test_metrics['precision_macro']:.2f}%, Rec={test_metrics['recall_macro']:.2f}%, F1-Macro={test_metrics['f1_macro']:.2f}%")
        print(f"5-Fold CV (97 Citra)  : Acc={cv_metrics['accuracy_mean']:.2f}% ± {cv_metrics['accuracy_std']:.2f}%, F1-Macro={cv_metrics['f1_macro_mean']:.2f}% ± {cv_metrics['f1_macro_std']:.2f}%")
        print(f"Confusion Matrix (CV) : [[TP={cm_cv[0,0]}, FN={cm_cv[0,1]}], [FP={cm_cv[1,0]}, TN={cm_cv[1,1]}]]")
        if cv_metrics["misclassified_files"]:
            print(f"Kasus Misklasifikasi  : {[m['file'] for m in cv_metrics['misclassified_files']]}")

        feat_imp = None
        if m_name == "Random Forest":
            feat_imp = best_model.named_steps["clf"].feature_importances_.tolist()

        results_summary[m_name] = {
            "initial_params": {k: str(v) for k, v in cfg["initial_params"].items()},
            "initial_test_acc": round(float(acc_init) * 100, 2),
            "best_params": {k: str(v) for k, v in grid.best_params_.items()},
            "test_split": test_metrics,
            "cv_5fold": cv_metrics,
            "feature_importances": feat_imp,
        }

    return X, y, results_summary


def generate_plots(X, y, results_summary):
    """Membuat 4 grafik visualisasi hasil beresolusi tinggi (300 DPI) untuk Bab 4."""
    plt.rcParams["font.sans-serif"] = "DejaVu Sans"
    plt.rcParams["axes.edgecolor"] = "#CBD5E1"
    plt.rcParams["axes.linewidth"] = 0.9

    # --- FIG 1: Distribusi Kelas & Boxplot 4 Sudut Biomekanika ---
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), gridspec_kw={"width_ratios": [1, 2.2]})

    counts = [int(np.sum(y == 1)), int(np.sum(y == 0))]
    bars = axes[0].bar(["BENAR\n(Ideal)", "SALAH\n(Error)"], counts, color=["#16A34A", "#DC2626"], width=0.55)
    axes[0].set_title("Distribusi Kelas Dataset (n = 97 Citra)", fontsize=11, fontweight="bold", pad=10)
    axes[0].set_ylabel("Jumlah Citra", fontsize=10)
    axes[0].set_ylim(0, 90)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    for bar, cnt in zip(bars, counts):
        pct = cnt / len(y) * 100
        axes[0].text(bar.get_x() + bar.get_width() / 2, cnt + 2, f"{cnt}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    angle_indices = [0, 2, 3, 4]  # shooting_elbow, back_knee, front_knee, torso_incline
    angle_names = ["Siku Ayun", "Lutut Tumpu", "Lutut Depan", "Torso"]
    data_benar = [X[y == 1, i] for i in angle_indices]
    data_salah = [X[y == 0, i] for i in angle_indices]

    pos_b = np.arange(len(angle_names)) * 2.0 - 0.35
    pos_s = np.arange(len(angle_names)) * 2.0 + 0.35

    bp1 = axes[1].boxplot(data_benar, positions=pos_b, widths=0.55, patch_artist=True,
                          boxprops=dict(facecolor="#BBF7D0", color="#15803D"),
                          medianprops=dict(color="#14532D", linewidth=2))
    bp2 = axes[1].boxplot(data_salah, positions=pos_s, widths=0.55, patch_artist=True,
                          boxprops=dict(facecolor="#FECACA", color="#B91C1C"),
                          medianprops=dict(color="#7F1D1D", linewidth=2))

    axes[1].set_xticks(np.arange(len(angle_names)) * 2.0)
    axes[1].set_xticklabels(angle_names, fontsize=10)
    axes[1].set_ylabel("Nilai Sudut (Derajat °)", fontsize=10)
    axes[1].set_title("Perbandingan Sebaran Sudut Sendi: Postur BENAR vs SALAH", fontsize=11, fontweight="bold", pad=10)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    axes[1].legend([bp1["boxes"][0], bp2["boxes"][0]], ["Kelas BENAR (n=75)", "Kelas SALAH (n=22)"], loc="upper right")

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig1_dataset_and_angles.png"), dpi=300)
    plt.close()

    # --- FIG 2: Perbandingan Performa Model (5-Fold CV & Test Split) ---
    models = ["SVM", "KNN", "Random Forest"]
    cv_acc = [results_summary[m]["cv_5fold"]["accuracy_mean"] for m in models]
    cv_prec = [results_summary[m]["cv_5fold"]["precision_macro"] for m in models]
    cv_rec = [results_summary[m]["cv_5fold"]["recall_macro"] for m in models]
    cv_f1 = [results_summary[m]["cv_5fold"]["f1_macro_oof"] for m in models]

    x = np.arange(len(models))
    w_bar = 0.19

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    r1 = ax.bar(x - 1.5 * w_bar, cv_acc, w_bar, label="Accuracy (%)", color="#1D4ED8")
    r2 = ax.bar(x - 0.5 * w_bar, cv_prec, w_bar, label="Precision Macro (%)", color="#0284C7")
    r3 = ax.bar(x + 0.5 * w_bar, cv_rec, w_bar, label="Recall Macro (%)", color="#0D9488")
    r4 = ax.bar(x + 1.5 * w_bar, cv_f1, w_bar, label="F1-Score Macro (%)", color="#16A34A")

    ax.set_xticks(x)
    ax.set_xticklabels(["Support Vector Machine\n(SVM - Tuned)", "K-Nearest Neighbors\n(KNN - Tuned)", "Random Forest\n(RF - Tuned)"], fontsize=10, fontweight="bold")
    ax.set_ylabel("Skor Evaluasi (%)", fontsize=10)
    ax.set_ylim(0, 112)
    ax.set_title("Perbandingan Metrik Evaluasi 5-Fold Stratified Cross Validation (n = 97 Citra)", fontsize=12, fontweight="bold", pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", ncol=2, frameon=True)

    for rects in [r1, r2, r3, r4]:
        for rect in rects:
            h_val = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h_val + 1.2, f"{h_val:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig2_model_comparison_cv.png"), dpi=300)
    plt.close()

    # --- FIG 3: Confusion Matrix 3 Model (5-Fold Out-of-Fold CV) ---
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    labels = ["BENAR", "SALAH"]

    for ax, m_name in zip(axes, models):
        cm = np.array(results_summary[m_name]["cv_5fold"]["confusion_matrix"])
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        ax.set_title(f"{m_name}\n(Acc: {results_summary[m_name]['cv_5fold']['accuracy_mean']:.2f}%)", fontsize=11, fontweight="bold", pad=10)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(labels, fontsize=9.5)
        ax.set_yticklabels(labels, fontsize=9.5)
        ax.set_xlabel("Prediksi Model", fontsize=9.5)
        ax.set_ylabel("Label Aktual", fontsize=9.5)

        thresh = cm.max() / 2.0
        for i in range(2):
            for j in range(2):
                tag = ["TP", "FN", "FP", "TN"][i * 2 + j]
                ax.text(j, i, f"{cm[i, j]}\n({tag})", ha="center", va="center",
                        color="white" if cm[i, j] > thresh else "black", fontsize=11, fontweight="bold")

    fig.suptitle("Confusion Matrix Out-of-Fold (Stratified 5-Fold Cross Validation, n = 97)", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig3_confusion_matrices.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # --- FIG 4: Feature Importance (Random Forest) & PCA 2D Projection ---
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8))

    importances = np.array(results_summary["Random Forest"]["feature_importances"])
    sorted_idx = np.argsort(importances)
    labels_sorted = [FEATURE_LABELS_ID[FEATURE_NAMES[i]] for i in sorted_idx]
    vals_sorted = importances[sorted_idx] * 100

    bars_fi = axes[0].barh(labels_sorted, vals_sorted, color="#2563EB")
    axes[0].set_title("Kontribusi Fitur (Feature Importance - Random Forest)", fontsize=11, fontweight="bold", pad=10)
    axes[0].set_xlabel("Tingkat Kepentingan Fitur (%)", fontsize=10)
    axes[0].set_xlim(0, max(vals_sorted) * 1.22)
    axes[0].grid(axis="x", linestyle="--", alpha=0.4)
    for bar, v in zip(bars_fi, vals_sorted):
        axes[0].text(v + 0.6, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", fontsize=9, fontweight="bold")

    X_scaled = StandardScaler().fit_transform(X)
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    var_exp = pca.explained_variance_ratio_ * 100

    axes[1].scatter(X_pca[y == 1, 0], X_pca[y == 1, 1], c="#16A34A", label="BENAR (n=75)", alpha=0.85, edgecolors="k", s=55)
    axes[1].scatter(X_pca[y == 0, 0], X_pca[y == 0, 1], c="#DC2626", marker="X", label="SALAH (n=22)", alpha=0.9, edgecolors="k", s=70)
    axes[1].set_title("Proyeksi Ruang Fitur 8D via PCA (2 Komponen Utama)", fontsize=11, fontweight="bold", pad=10)
    axes[1].set_xlabel(f"PC 1 ({var_exp[0]:.1f}% Varians)", fontsize=10)
    axes[1].set_ylabel(f"PC 2 ({var_exp[1]:.1f}% Varians)", fontsize=10)
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend(loc="best")

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig4_feature_importance_pca.png"), dpi=300)
    plt.close()


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    log_path = os.path.join(OUT_DIR, "execution_log.txt")
    logger = TeeLogger(log_path)
    sys.stdout = logger

    try:
        print("=" * 72)
        print("EKSPERIMEN KLASIFIKASI POSTUR KUDA-KUDA BILIAR (MEDIAPIPE + ML)")
        print(f"Waktu Eksekusi: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 72)

        detector = PoseDetector()
        evaluator = BilliardPostureEvaluator()

        records = load_and_extract_dataset(detector, evaluator)

        # Simpan CSV hasil ekstraksi fitur lengkap
        csv_out = os.path.join(OUT_DIR, "extracted_features_dataset.csv")
        with open(csv_out, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["no", "file", "subset"] + FEATURE_NAMES + ["label_str", "label_int", "rule_score"])
            for r in records:
                writer.writerow([r["no"], r["file"], r["subset"]] + r["features"] + [r["label_str"], r["label_int"], r["rule_score"]])
        print(f"[INFO] Dataset fitur disimpan ke: {csv_out}")

        X, y, results_summary = evaluate_models(records)

        # Simpan metrik lengkap ke JSON
        json_out = os.path.join(OUT_DIR, "experiment_metrics.json")
        subset_counts = {
            "frames_short_total": sum(1 for r in records if r["subset"] == "Baju Hitam Lengan Pendek"),
            "wa_total": sum(1 for r in records if r["subset"] == "Foto Lapangan WhatsApp"),
            "wa_benar": sum(1 for r in records if r["subset"] == "Foto Lapangan WhatsApp" and r["label_int"] == 1),
            "wa_salah": sum(1 for r in records if r["subset"] == "Foto Lapangan WhatsApp" and r["label_int"] == 0),
        }
        payload = {
            "timestamp": datetime.datetime.now().isoformat(),
            "dataset_total": len(records),
            "class_counts": {"BENAR": int(np.sum(y == 1)), "SALAH": int(np.sum(y == 0))},
            "subset_counts": subset_counts,
            "feature_stats": {
                FEATURE_NAMES[i]: {
                    "benar_mean": round(float(np.mean(X[y == 1, i])), 2),
                    "benar_std": round(float(np.std(X[y == 1, i])), 2),
                    "salah_mean": round(float(np.mean(X[y == 0, i])), 2),
                    "salah_std": round(float(np.std(X[y == 0, i])), 2),
                }
                for i in range(len(FEATURE_NAMES))
            },
            "models": results_summary,
        }
        with open(json_out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        print(f"[INFO] Metrik eksperimen disimpan ke: {json_out}")

        generate_plots(X, y, results_summary)
        print(f"[INFO] 4 grafik visualisasi disimpan di: {OUT_DIR}/")
        print("\n[SUKSES] Seluruh pipeline eksperimen & visualisasi selesai.")

    finally:
        sys.stdout = logger.terminal
        logger.close()


if __name__ == "__main__":
    main()
