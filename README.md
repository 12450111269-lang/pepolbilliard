# Deteksi Kesalahan Postur Kuda-Kuda Biliar (MediaPipe Pose + Machine Learning)

Proyek analisis biomekanika postur kuda-kuda (*stance*) pemain biliar menggunakan **MediaPipe Pose Landmarker (BlazePose 33 Landmark)**, ekstraksi 8 fitur sudut & geometri ternormalisasi skala, serta klasifikasi **Machine Learning (SVM, KNN, Random Forest)**.

---

## Ringkasan Eksperimen (`n = 97` Citra)
- **Dataset:** 97 citra (`75 BENAR`, `22 SALAH`) dari gabungan 45 frame kuda-kuda ideal (`1000486159_frames`) dan 52 foto lapangan smartphone.
- **Pra-pemrosesan:** Deteksi multi-pose (`num_poses=5`), seleksi pemain baju gelap di latar depan, *dynamic Telea background inpainting*, *letterbox padding* 80 px, normalisasi `StandardScaler`, dan penyeimbangan kelas pada data latih.
- **Ekstraksi 8 Fitur (`ml_billiard_classifier.py`):**
  1. `shooting_elbow` (°)
  2. `bridge_elbow` (°)
  3. `back_knee` (°)
  4. `front_knee` (°)
  5. `torso_incline` (°)
  6. `torso_height_ratio`
  7. `wrist_shoulder_dx_norm`
  8. `mean_visibility`

### Hasil Evaluasi (Stratified 5-Fold Cross Validation & 80:20 Split)
| Model Algoritma | 5-Fold CV Accuracy | 5-Fold F1-Macro | Test Split Accuracy (20%) |
| :--- | :---: | :---: | :---: |
| **Random Forest (Tuned)** | **97.89% ± 2.58%** | **96.79% ± 3.96%** | **95.00%** |
| **SVM (Tuned)** | 92.79% ± 2.50% | 88.75% ± 5.45% | 85.00% |
| **KNN (Tuned)** | 87.58% ± 5.36% | 83.05% ± 6.62% | 75.00% |

---

## Struktur Utama Repositori
```text
pepolbilliard/
├── ml_billiard_classifier.py          # Pipeline utama ML, ekstraksi 8 fitur, tuning & evaluasi
├── manual_line_tracker.py             # Alat interaktif tracking titik & garis sendi manual
├── src/
│   ├── pose_detector.py               # Wrapper MediaPipe Pose + multi-pose filtering
│   ├── angle_calculator.py            # Perhitungan sudut vektor 2D Dot Product & atan2
│   ├── posture_evaluator.py           # Evaluasi biomekanika rule-based & occlusion check
│   └── visualizer.py                  # Visualisasi skeleton berwarna & panel HUD
├── output_results/ml_experiment/      # Hasil CSV fitur, metrik JSON, log eksekusi, & 4 grafik
├── requirements.txt
└── README.md
```

---

## Cara Menjalankan
1. Pasang dependensi:
   ```bash
   pip install -r requirements.txt
   ```
2. Letakkan model `pose_landmarker_heavy.task` di folder `models/` dan dataset citra di root proyek.
3. Jalankan program utama:
   ```bash
   python ml_billiard_classifier.py
   ```
