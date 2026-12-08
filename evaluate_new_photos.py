import os
import glob
import cv2
import csv
from src.pose_detector import PoseDetector
from src.posture_evaluator import BilliardPostureEvaluator
from src.visualizer import BilliardVisualizer

def evaluate_new_photos():
    detector = PoseDetector()
    evaluator = BilliardPostureEvaluator()
    visualizer = BilliardVisualizer()

    images = sorted(glob.glob("WhatsApp Image*.jpeg"))
    print(f"Total foto baru diuji: {len(images)}")

    results = []
    out_dir = "output_results/evaluasi_foto_baru"
    os.makedirs(out_dir, exist_ok=True)

    for idx, fpath in enumerate(images, 1):
        fname = os.path.basename(fpath)
        im = cv2.imread(fpath)
        if im is None:
            continue

        res = detector.detect(im, auto_orient=True, remove_bg_people=True)
        if not res['detected']:
            results.append({
                'no': idx,
                'file': fname,
                'status': 'GAGAL_DETEKSI',
                'score': 0,
                'siku': 0,
                'kaki_tumpu': 0,
                'kaki_depan': 0,
                'torso': 0,
                'errors': 'Landmark tidak terdeteksi'
            })
            continue

        ev = evaluator.evaluate(res['landmark_points'])
        status = ev['overall_status']
        score = ev['score']
        ang = ev['angles']
        errs = " | ".join(ev['errors']) if ev['errors'] else "Postur Sesuai Standar"

        # Simpan gambar beranotasi presisi
        annotated = visualizer.draw_posture_analysis(res['image'], res, ev)
        cv2.imwrite(os.path.join(out_dir, f"{status}_{fname}"), annotated)

        results.append({
            'no': idx,
            'file': fname,
            'status': status,
            'score': round(score, 1),
            'siku': round(ang['shooting_elbow'], 1),
            'kaki_tumpu': round(ang['back_knee'], 1),
            'kaki_depan': round(ang['front_knee'], 1),
            'torso': round(ang['torso_incline'], 1),
            'errors': errs
        })

    benar_list = [r for r in results if r['status'] == 'BENAR']
    salah_list = [r for r in results if r['status'] == 'SALAH']
    gagal_list = [r for r in results if r['status'] == 'GAGAL_DETEKSI']

    total = len(results)
    print("\n" + "="*80)
    print("HASIL EVALUASI PRESISI MEDIAPIPE PADA FOTO-FOTO BARU:")
    print("="*80)
    print(f"Total Foto          : {total}")
    print(f"Kuda-kuda BENAR     : {len(benar_list)} foto ({len(benar_list)/total*100:.1f}%)")
    print(f"Kuda-kuda SALAH     : {len(salah_list)} foto ({len(salah_list)/total*100:.1f}%)")
    print(f"Gagal Deteksi       : {len(gagal_list)} foto")
    print("="*80)

    print(f"\n[DAFTAR LENGKAP {len(benar_list)} FOTO KUDA-KUDA BENAR]:")
    for r in benar_list:
        print(f"  * {r['file']}")
        print(f"    - Skor: {r['score']}/100 | Siku: {r['siku']}° | Kaki Tumpu: {r['kaki_tumpu']}° | Depan: {r['kaki_depan']}° | Torso: {r['torso']}°")

    print(f"\n[RINCIAN KESALAHAN PADA FOTO KUDA-KUDA SALAH (Sampel 10)]: ")
    for r in salah_list[:10]:
        print(f"  * {r['file']}")
        print(f"    - Skor: {r['score']}/100 | Siku: {r['siku']}° | Tumpu: {r['kaki_tumpu']}° | Depan: {r['kaki_depan']}° | Torso: {r['torso']}°")
        print(f"    - Kesalahan: {r['errors']}")

    # Tulis CSV
    csv_path = "output_results/rekap_evaluasi_foto_baru.csv"
    with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=['no', 'file', 'status', 'score', 'siku', 'kaki_tumpu', 'kaki_depan', 'torso', 'errors'])
        writer.writeheader()
        writer.writerows(results)
    print(f"\nRekap lengkap telah disimpan ke: {csv_path}")

if __name__ == '__main__':
    evaluate_new_photos()
