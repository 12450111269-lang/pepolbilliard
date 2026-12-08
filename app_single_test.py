"""
Script Pengujian Citra Tunggal (Single Image Test)
Deteksi Postur Kuda-Kuda Biliar & Visualisasi Hasil Evaluasi
"""

import sys
import os
import cv2
from src.pose_detector import PoseDetector
from src.posture_evaluator import BilliardPostureEvaluator
from src.visualizer import BilliardVisualizer


def test_image(image_path, output_path=None):
    if not os.path.exists(image_path):
        print(f"[Error] File tidak ditemukan: {image_path}")
        return False

    print(f"\n==================================================")
    print(f"Memproses Citra: {image_path}")
    print(f"==================================================")

    img = cv2.imread(image_path)
    if img is None:
        print("[Error] Gagal membaca citra dengan OpenCV.")
        return False

    detector = PoseDetector()
    evaluator = BilliardPostureEvaluator()
    visualizer = BilliardVisualizer()

    # Deteksi Pose dengan Auto-Orientasi
    detection_res = detector.detect(img, auto_orient=True)
    if not detection_res['detected']:
        print("[Warning] MediaPipe Pose tidak dapat mendeteksi manusia pada citra.")
        return False

    print(f"-> Pose terdeteksi!")
    print(f"-> Rotasi terapkan: {detection_res['rotation_deg']} derajat (Upright: {detection_res['is_upright']})")

    # Evaluasi Postur Kuda-Kuda
    eval_res = evaluator.evaluate(detection_res['landmark_points'])
    print(f"\n--- HASIL EVALUASI POSTUR ---")
    print(f"Status Keseluruhan : {eval_res['overall_status']}")
    print(f"Skor Postur        : {eval_res['score']}/100")
    print(f"Siku Ayun          : {eval_res['angles']['shooting_elbow']}° ({eval_res['angles']['shooting_side']})")
    print(f"Kaki Belakang/Tumpu: {eval_res['angles']['back_knee']}° ({eval_res['angles']['back_leg_side']})")
    print(f"Kaki Depan         : {eval_res['angles']['front_knee']}° ({eval_res['angles']['front_leg_side']})")
    print(f"Kemiringan Torso   : {eval_res['angles']['torso_incline']}°")

    if eval_res['errors']:
        print("\nKesalahan Terdeteksi:")
        for err in eval_res['errors']:
            print(f"  [X] {err}")
    if eval_res['warnings']:
        print("\nPeringatan/Catatan:")
        for w in eval_res['warnings']:
            print(f"  [!] {w}")

    # Gambar Visualisasi Anotasi
    annotated = visualizer.draw_posture_analysis(detection_res['image'], detection_res, eval_res)

    if output_path is None:
        os.makedirs("output_results", exist_ok=True)
        base = os.path.splitext(os.path.basename(image_path))[0]
        output_path = os.path.join("output_results", f"result_{base}.jpg")

    cv2.imwrite(output_path, annotated)
    print(f"\n[Sukses] Gambar beranotasi disimpan di: {output_path}")
    return True


if __name__ == "__main__":
    test_target = sys.argv[1] if len(sys.argv) > 1 else "1000486159_frames/frame_083.jpg"
    test_image(test_target)
