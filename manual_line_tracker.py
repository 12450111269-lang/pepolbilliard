"""
Alat Interaktif Tracking Garis & Titik Sendi Manual (Manual Keypoint & Line Tracker)
Terintegrasi langsung dengan BilliardPostureEvaluator & BilliardVisualizer.

Cara menjalankan:
  python manual_line_tracker.py                     -> Buka folder default (cleaned_images)
  python manual_line_tracker.py 1000486159_frames   -> Tracking manual pada folder tertentu
  python manual_line_tracker.py "nama_foto.jpeg"    -> Tracking manual pada 1 foto tertentu
"""

import csv
import glob
import os
import sys
import cv2
import numpy as np
from src.posture_evaluator import BilliardPostureEvaluator
from src.visualizer import BilliardVisualizer


# Urutan 12 sendi kunci biliar sesuai indeks landmark MediaPipe
JOINT_SEQUENCE = [
    (12, "Bahu Kanan (12)"),
    (14, "Siku Kanan (14)"),
    (16, "Pergelangan Tangan Kanan (16)"),
    (11, "Bahu Kiri (11)"),
    (13, "Siku Kiri (13)"),
    (15, "Pergelangan Tangan Kiri (15)"),
    (24, "Pinggul Kanan (24)"),
    (26, "Lutut Kanan (26)"),
    (28, "Mata Kaki Kanan (28)"),
    (23, "Pinggul Kiri (23)"),
    (25, "Lutut Kiri (25)"),
    (27, "Mata Kaki Kiri (27)"),
]

# Koneksi garis tulang yang digambar secara real-time saat klik
SKELETON_EDGES = [
    (12, 14), (14, 16),  # Lengan Kanan
    (11, 13), (13, 15),  # Lengan Kiri
    (11, 12),            # Garis Bahu
    (23, 24),            # Garis Pinggul
    (12, 24), (11, 23),  # Sisi Torso
    (24, 26), (26, 28),  # Kaki Kanan
    (23, 25), (25, 27),  # Kaki Kiri
]


class ManualLineTracker:
    def __init__(self, target_paths, output_dir="output_results/manual_tracking"):
        self.paths = target_paths
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        self.csv_path = os.path.join(self.output_dir, "manual_tracking_results.csv")
        self.evaluator = BilliardPostureEvaluator()
        self.visualizer = BilliardVisualizer()

        self.max_display_h = 780
        self.max_display_w = 1100
        self.clicks = []  # List of (lm_idx, x_orig, y_orig, visibility)
        self.scale = 1.0
        self.orig_img = None

    def _compute_scale(self, h, w):
        return min(self.max_display_h / h, self.max_display_w / w, 1.0)

    def _mouse_callback(self, event, x, y, flags, param):
        if len(self.clicks) >= len(JOINT_SEQUENCE):
            return

        lm_idx, _ = JOINT_SEQUENCE[len(self.clicks)]
        if event == cv2.EVENT_LBUTTONDOWN:
            orig_x = int(round(x / self.scale))
            orig_y = int(round(y / self.scale))
            self.clicks.append((lm_idx, orig_x, orig_y, 1.0))
        elif event == cv2.EVENT_RBUTTONDOWN:
            # Klik kanan = sendi tertutup meja (skip / visibility 0)
            self.clicks.append((lm_idx, 0, 0, 0.0))

    def _build_landmark_points(self):
        pts = {i: {'x': 0, 'y': 0, 'z': 0.0, 'visibility': 0.0} for i in range(33)}
        for lm_idx, x, y, vis in self.clicks:
            pts[lm_idx] = {'x': x, 'y': y, 'z': 0.0, 'visibility': vis}
        return pts

    def _draw_canvas(self, filename, idx_file, total_files):
        disp = cv2.resize(self.orig_img, None, fx=self.scale, fy=self.scale)
        pt_map = {lm_idx: (x, y, vis) for lm_idx, x, y, vis in self.clicks}

        # Gambar garis tulang untuk pasangan sendi yang sudah ditandai & visible
        for idx1, idx2 in SKELETON_EDGES:
            if idx1 in pt_map and idx2 in pt_map:
                x1, y1, v1 = pt_map[idx1]
                x2, y2, v2 = pt_map[idx2]
                if v1 > 0 and v2 > 0:
                    p1 = (int(x1 * self.scale), int(y1 * self.scale))
                    p2 = (int(x2 * self.scale), int(y2 * self.scale))
                    cv2.line(disp, p1, p2, (0, 0, 0), 5)
                    cv2.line(disp, p1, p2, (0, 255, 255), 2)

        # Gambar titik sendi
        for lm_idx, x, y, vis in self.clicks:
            if vis > 0:
                p = (int(x * self.scale), int(y * self.scale))
                cv2.circle(disp, p, 6, (0, 0, 0), -1)
                cv2.circle(disp, p, 4, (0, 255, 0), -1)

        # Banner instruksi di atas
        h_d, w_d, _ = disp.shape
        banner_w = max(w_d, 640)
        canvas = np.zeros((h_d + 90, banner_w, 3), dtype=np.uint8)
        canvas[:] = (25, 28, 36)
        canvas[90:90 + h_d, :w_d] = disp

        header_info = f"[{idx_file}/{total_files}] {filename}"
        cv2.putText(canvas, header_info, (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (200, 220, 255), 1, cv2.LINE_AA)

        if len(self.clicks) < len(JOINT_SEQUENCE):
            _, label = JOINT_SEQUENCE[len(self.clicks)]
            prompt = f"Klik Sendi ({len(self.clicks)+1}/{len(JOINT_SEQUENCE)}): {label}"
            color = (0, 255, 255)
        else:
            prompt = "SELESAI! Tekan [S/ENTER] Simpan & Hitung Sudut | [Z] Undo | [R] Reset"
            color = (0, 230, 100)

        cv2.putText(canvas, prompt, (15, 53), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv2.LINE_AA)
        controls = "Kontrol: [Klik Kiri]=Tandai | [Klik Kanan/X]=Skip (Tertutup) | [Z]=Undo | [R]=Reset | [N]=Lewati Foto | [Q]=Keluar"
        cv2.putText(canvas, controls, (15, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 190), 1, cv2.LINE_AA)
        return canvas

    def _save_csv_row(self, row):
        file_exists = os.path.exists(self.csv_path)
        fieldnames = [
            "file", "status", "score", "siku", "kaki_tumpu", "kaki_depan", "torso",
            "errors", "coords_summary"
        ]
        with open(self.csv_path, mode="a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)

    def run(self):
        win_name = "Manual Line Tracking - Postur Biliar"
        cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(win_name, self._on_mouse)

        for idx, fpath in enumerate(self.paths, 1):
            img = cv2.imread(fpath)
            if img is None:
                continue

            self.orig_img = img
            h, w, _ = img.shape
            self.scale = self._compute_scale(h, w)
            self.clicks = []
            fname = os.path.basename(fpath)

            while True:
                canvas = self._draw_canvas(fname, idx, len(self.paths))
                cv2.imshow(win_name, canvas)
                key = cv2.waitKey(30) & 0xFF

                if key in (ord('q'), 27):  # Q atau ESC
                    cv2.destroyAllWindows()
                    print("\nTracking manual dihentikan oleh pengguna.")
                    return
                elif key == ord('n'):  # Next photo
                    break
                elif key in (ord('z'), 8):  # Undo
                    if self.clicks:
                        self.clicks.pop()
                elif key == ord('r'):  # Reset
                    self.clicks = []
                elif key == ord('x'):  # Skip joint (keyboard shortcut)
                    if len(self.clicks) < len(JOINT_SEQUENCE):
                        lm_idx, _ = JOINT_SEQUENCE[len(self.clicks)]
                        self.clicks.append((lm_idx, 0, 0, 0.0))
                elif key in (ord('s'), 13, 32):  # S, Enter, atau Spasi
                    if len(self.clicks) < len(JOINT_SEQUENCE):
                        print(f"[Info] Harap tandai atau skip seluruh 12 sendi terlebih dahulu ({len(self.clicks)}/12).")
                        continue

                    pts = self._build_landmark_points()
                    eval_res = self.evaluator.evaluate(pts)
                    det_dummy = {'landmark_points': pts}
                    annotated = self.visualizer.draw_posture_analysis(self.orig_img, det_dummy, eval_res)

                    out_img_path = os.path.join(self.output_dir, f"MANUAL_{eval_res['overall_status']}_{fname}")
                    cv2.imwrite(out_img_path, annotated)

                    ang = eval_res['angles']
                    coords_str = "; ".join([f"{lm}:({x},{y})" for lm, x, y, v in self.clicks if v > 0])
                    self._save_csv_row({
                        "file": fname,
                        "status": eval_res['overall_status'],
                        "score": eval_res['score'],
                        "siku": ang['shooting_elbow'],
                        "kaki_tumpu": ang['back_knee'],
                        "kaki_depan": ang['front_knee'],
                        "torso": ang['torso_incline'],
                        "errors": " | ".join(eval_res['errors']) if eval_res['errors'] else "Postur Sesuai Standar",
                        "coords_summary": coords_str
                    })

                    print(f"[Tersimpan] {fname} -> {eval_res['overall_status']} (Skor: {eval_res['score']}) | {out_img_path}")

                    # Tampilkan preview hasil akhir sebentar sebelum foto berikutnya
                    prev_disp = cv2.resize(annotated, None, fx=self.scale, fy=self.scale)
                    cv2.imshow(win_name, prev_disp)
                    cv2.waitKey(900)
                    break

        cv2.destroyAllWindows()
        print(f"\nSelesai! Hasil tersimpan di folder: {self.output_dir}")

    def _on_mouse(self, event, x, y, flags, param):
        # Kompensasi offset banner atas setinggi 90 piksel
        y_adj = y - 90
        if y_adj < 0:
            return
        self._mouse_callback(event, x, y_adj, flags, param)


def collect_targets(arg=None):
    if arg is None:
        if os.path.isdir("cleaned_images"):
            return sorted(glob.glob("cleaned_images/*.jpeg") + glob.glob("cleaned_images/*.jpg"))
        return sorted(glob.glob("1000486159_frames/*.jpg"))
    if os.path.isfile(arg):
        return [arg]
    if os.path.isdir(arg):
        return sorted(glob.glob(os.path.join(arg, "*.jpg")) + glob.glob(os.path.join(arg, "*.jpeg")) + glob.glob(os.path.join(arg, "*.png")))
    return sorted(glob.glob(arg))


if __name__ == "__main__":
    target_arg = sys.argv[1] if len(sys.argv) > 1 else None
    files = collect_targets(target_arg)
    if not files:
        print(f"[Error] Tidak ada citra ditemukan untuk target: {target_arg}")
        sys.exit(1)

    print(f"Memuat {len(files)} citra untuk tracking garis manual...")
    tracker = ManualLineTracker(files)
    tracker.run()
