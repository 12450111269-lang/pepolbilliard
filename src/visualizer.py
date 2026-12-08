"""
Modul Visualizer Anotasi Postur Biliar.
Menggambar skeleton berbasis warna (Hijau = Benar, Merah = Salah, Kuning = Peringatan),
label derajat sudut di setiap sendi, serta HUD panel hasil evaluasi.
"""

import cv2
import numpy as np


class BilliardVisualizer:
    def __init__(self):
        # Skema warna BGR
        self.COLOR_CORRECT = (0, 200, 0)      # Hijau
        self.COLOR_WARNING = (0, 215, 255)    # Kuning/Emas
        self.COLOR_ERROR = (0, 0, 230)        # Merah
        self.COLOR_NEUTRAL = (200, 200, 200)  # Abu-abu
        self.COLOR_CYAN = (255, 255, 0)       # Cyan BGR

    def draw_posture_analysis(self, image_bgr, detection_data, eval_result):
        """
        Menggambar anotasi lengkap pada citra.
        
        Parameters:
            image_bgr (np.ndarray): Citra OpenCV.
            detection_data (dict): Hasil dari PoseDetector.detect().
            eval_result (dict): Hasil dari BilliardPostureEvaluator.evaluate().
            
        Returns:
            np.ndarray: Citra beranotasi lengkap dengan HUD.
        """
        annotated = image_bgr.copy()
        pts = detection_data['landmark_points']
        h, w, _ = annotated.shape

        if pts is None:
            return annotated

        joint_status = eval_result['joint_status']
        angles = eval_result['angles']

        # Pemetaan warna untuk sendi tertentu
        def get_color(status_str):
            if status_str == 'CORRECT':
                return self.COLOR_CORRECT
            elif status_str == 'WARNING':
                return self.COLOR_WARNING
            return self.COLOR_ERROR

        color_elbow = get_color(joint_status.get('shooting_elbow', 'CORRECT'))
        color_back_knee = get_color(joint_status.get('back_knee', 'CORRECT'))
        color_front_knee = get_color(joint_status.get('front_knee', 'CORRECT'))
        color_torso = get_color(joint_status.get('torso', 'CORRECT'))

        # Tentukan sisi tangan ayun dan kaki
        shoot_side = angles['shooting_side']
        back_side = angles['back_leg_side']

        # Koneksi tulang skeleton biliar utama
        connections = [
            # Lengan Kiri (11-13-15)
            (11, 13, color_elbow if shoot_side == 'Left' else self.COLOR_NEUTRAL),
            (13, 15, color_elbow if shoot_side == 'Left' else self.COLOR_NEUTRAL),
            # Lengan Kanan (12-14-16)
            (12, 14, color_elbow if shoot_side == 'Right' else self.COLOR_NEUTRAL),
            (14, 16, color_elbow if shoot_side == 'Right' else self.COLOR_NEUTRAL),
            # Bahu (11-12) & Pinggul (23-24)
            (11, 12, color_torso),
            (23, 24, color_torso),
            # Tulang Belakang / Sisi Torso (11-23 dan 12-24)
            (11, 23, color_torso),
            (12, 24, color_torso),
            # Kaki Kiri (23-25-27)
            (23, 25, color_back_knee if back_side == 'Left' else color_front_knee),
            (25, 27, color_back_knee if back_side == 'Left' else color_front_knee),
            # Kaki Kanan (24-26-28)
            (24, 26, color_back_knee if back_side == 'Right' else color_front_knee),
            (26, 28, color_back_knee if back_side == 'Right' else color_front_knee),
        ]

        # 1. Gambar Garis Kerangka Skeleton (Hanya untuk sendi yang tampak / visibilitas >= 0.35)
        for idx1, idx2, color in connections:
            vis1 = pts[idx1].get('visibility', 1.0)
            vis2 = pts[idx2].get('visibility', 1.0)
            if vis1 < 0.35 or vis2 < 0.35:
                continue # Lewati sendi yang teroklusi meja agar garis tidak melintang berantakan
            pt1 = (pts[idx1]['x'], pts[idx1]['y'])
            pt2 = (pts[idx2]['x'], pts[idx2]['y'])
            # Shadow hitam untuk kontras
            cv2.line(annotated, pt1, pt2, (0, 0, 0), 6)
            cv2.line(annotated, pt1, pt2, color, 3)

        # 2. Gambar Sendi Lingkaran (Keypoints yang tampak)
        for idx in [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]:
            if pts[idx].get('visibility', 1.0) < 0.35:
                continue
            pt = (pts[idx]['x'], pts[idx]['y'])
            cv2.circle(annotated, pt, 7, (0, 0, 0), -1)
            cv2.circle(annotated, pt, 5, (255, 255, 255), -1)

        # 3. Anotasi Label Sudut di Dekat Sendi Penting
        # Siku Tangan Ayun
        shoot_elb_idx = 14 if shoot_side == 'Right' else 13
        if pts[shoot_elb_idx].get('visibility', 1.0) >= 0.35:
            p_elb = (pts[shoot_elb_idx]['x'] + 10, pts[shoot_elb_idx]['y'] - 10)
            self._draw_text_with_bg(annotated, f"Siku: {angles['shooting_elbow']} deg", p_elb, color_elbow)

        # Kaki Tumpu
        back_knee_idx = 26 if back_side == 'Right' else 25
        if pts[back_knee_idx].get('visibility', 1.0) >= 0.35:
            p_knee = (pts[back_knee_idx]['x'] + 10, pts[back_knee_idx]['y'] - 10)
            self._draw_text_with_bg(annotated, f"Kaki Tumpu: {angles['back_knee']} deg", p_knee, color_back_knee)

        # Kaki Depan
        front_knee_idx = 25 if back_side == 'Right' else 26
        if pts[front_knee_idx].get('visibility', 1.0) >= 0.35:
            p_fknee = (pts[front_knee_idx]['x'] + 10, pts[front_knee_idx]['y'] + 15)
            self._draw_text_with_bg(annotated, f"Kaki Depan: {angles['front_knee']} deg", p_fknee, color_front_knee)

        # 4. Tambahkan Panel HUD Hasil Analisis di Bagian Atas/Bawah
        annotated = self._draw_hud_panel(annotated, eval_result)

        return annotated

    def _draw_text_with_bg(self, img, text, pos, text_color, bg_color=(20, 20, 20), font_scale=0.55):
        """Menggambar teks dengan latar belakang semi-transparan untuk keterbacaan tinggi."""
        font = cv2.FONT_HERSHEY_SIMPLEX
        thickness = 2
        (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
        
        x, y = pos
        h_img, w_img, _ = img.shape
        x = max(5, min(w_img - tw - 5, x))
        y = max(th + 5, min(h_img - 5, y))

        cv2.rectangle(img, (x - 4, y - th - 4), (x + tw + 4, y + baseline + 2), bg_color, -1)
        cv2.putText(img, text, (x, y), font, font_scale, text_color, thickness, cv2.LINE_AA)

    def _draw_hud_panel(self, img, eval_result):
        """Membuat panel dashboard evaluasi postur."""
        h, w, _ = img.shape
        panel_h = 160
        hud = np.zeros((panel_h, w, 3), dtype=np.uint8)
        hud[:] = (25, 25, 30) # Dark navy

        status = eval_result['overall_status']
        score = eval_result['score']
        angles = eval_result['angles']
        errors = eval_result['errors']
        warnings = eval_result['warnings']

        badge_color = self.COLOR_CORRECT if status == "BENAR" else self.COLOR_ERROR
        badge_text = f" STATUS: {status} "
        
        # Gambar Badge Status
        cv2.rectangle(hud, (15, 12), (230, 48), badge_color, -1)
        cv2.putText(hud, badge_text, (20, 38), cv2.FONT_HERSHEY_DUPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)

        # Skor
        score_text = f"Skor Postur: {score}/100"
        cv2.putText(hud, score_text, (250, 38), cv2.FONT_HERSHEY_DUPLEX, 0.7, (230, 230, 230), 2, cv2.LINE_AA)

        # Rincian Sudut (Baris 2)
        angle_summary = (
            f"Siku Ayun ({angles['shooting_side']}): {angles['shooting_elbow']} deg  |  "
            f"Kaki Tumpu ({angles['back_leg_side']}): {angles['back_knee']} deg  |  "
            f"Kaki Depan: {angles['front_knee']} deg  |  "
            f"Torso: {angles['torso_incline']} deg"
        )
        cv2.putText(hud, angle_summary, (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 200, 200), 1, cv2.LINE_AA)

        # Detail Evaluasi / Kesalahan (Baris 3 & 4)
        if status == "BENAR":
            cv2.putText(hud, "[V] Postur kuda-kuda ideal: Siku ayun tegak lurus, kaki tumpu kokoh, torso stabil.", 
                        (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 230, 100), 1, cv2.LINE_AA)
            if warnings:
                cv2.putText(hud, f"[!] Catatan: {warnings[0]}", (20, 138), cv2.FONT_HERSHEY_SIMPLEX, 0.50, self.COLOR_WARNING, 1, cv2.LINE_AA)
        else:
            msg1 = f"[X] {errors[0]}" if errors else "[X] Postur menyimpang dari standar ideal."
            cv2.putText(hud, msg1, (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.53, (70, 70, 255), 1, cv2.LINE_AA)
            if len(errors) > 1:
                cv2.putText(hud, f"[X] {errors[1]}", (20, 138), cv2.FONT_HERSHEY_SIMPLEX, 0.53, (70, 70, 255), 1, cv2.LINE_AA)
            elif warnings:
                cv2.putText(hud, f"[!] {warnings[0]}", (20, 138), cv2.FONT_HERSHEY_SIMPLEX, 0.50, self.COLOR_WARNING, 1, cv2.LINE_AA)

        # Gabungkan HUD di bagian atas gambar
        return np.vstack([hud, img])
