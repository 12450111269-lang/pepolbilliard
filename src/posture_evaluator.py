"""
Modul Evaluator Postur Kuda-Kuda Biliar (Billiard Stance Evaluator)
Menganalisis sudut biomekanika dan menentukan kesalahan postur berdasarkan aturan (rule-based).
"""

from src.angle_calculator import (
    calculate_angle_3points,
    calculate_line_inclination_horizontal,
    calculate_line_inclination_vertical
)


class BilliardPostureEvaluator:
    def __init__(self):
        # Ambang batas standar biomekanika kuda-kuda biliar
        self.rules = {
            'shooting_elbow': {
                'min_ideal': 48.0,
                'max_ideal': 105.0,
                'warning_min': 42.0,
                'warning_max': 120.0,
                'description': 'Siku Lengan Ayun (Shooting Arm)'
            },
            'back_knee': {
                'min_ideal': 155.0,
                'max_ideal': 180.0,
                'warning_min': 145.0,
                'description': 'Lutut Kaki Belakang (Tumpuan Stabil)'
            },
            'front_knee': {
                'min_ideal': 110.0,
                'max_ideal': 172.0,
                'warning_min': 95.0,
                'warning_max': 176.0,
                'description': 'Lutut Kaki Depan'
            },
            'torso_incline': {
                'min_ideal': 10.0,
                'max_ideal': 65.0,
                'warning_max': 75.0,
                'description': 'Kemiringan Torso ke Meja (Horizontal)'
            }
        }

    def evaluate(self, landmark_points):
        """
        Mengevaluasi landmark_points tubuh dari PoseDetector.
        
        Parameters:
            landmark_points (dict): Landmark 33 titik MediaPipe.
            
        Returns:
            dict: Detail hasil analisis sudut, status evaluasi per sendi, daftar kesalahan, dan skor postur.
        """
        pts = landmark_points
        
        # Koordinat titik penting
        l_sh = (pts[11]['x'], pts[11]['y'])
        r_sh = (pts[12]['x'], pts[12]['y'])
        l_elb = (pts[13]['x'], pts[13]['y'])
        r_elb = (pts[14]['x'], pts[14]['y'])
        l_wri = (pts[15]['x'], pts[15]['y'])
        r_wri = (pts[16]['x'], pts[16]['y'])
        
        l_hip = (pts[23]['x'], pts[23]['y'])
        r_hip = (pts[24]['x'], pts[24]['y'])
        l_knee = (pts[25]['x'], pts[25]['y'])
        r_knee = (pts[26]['x'], pts[26]['y'])
        l_ank = (pts[27]['x'], pts[27]['y'])
        r_ank = (pts[28]['x'], pts[28]['y'])

        # 1. Hitung Sudut Siku (Elbow)
        angle_l_elbow = calculate_angle_3points(l_sh, l_elb, l_wri)
        angle_r_elbow = calculate_angle_3points(r_sh, r_elb, r_wri)
        
        # 2. Hitung Sudut Lutut (Knee)
        angle_l_knee = calculate_angle_3points(l_hip, l_knee, l_ank)
        angle_r_knee = calculate_angle_3points(r_hip, r_knee, r_ank)
        
        # 3. Hitung Kemiringan Torso / Punggung terhadap garis horizontal
        mid_shoulder = ((l_sh[0] + r_sh[0]) / 2, (l_sh[1] + r_sh[1]) / 2)
        mid_hip = ((l_hip[0] + r_hip[0]) / 2, (l_hip[1] + r_hip[1]) / 2)
        torso_incline = calculate_line_inclination_horizontal(mid_hip, mid_shoulder)

        # 4. Tentukan Shooting Arm vs Bridge Arm:
        # Tangan ayun biliar (pemain dominan kanan): siku aktif memegang stik.
        vis_r_arm = pts[14].get('visibility', 0.5)
        vis_l_arm = pts[13].get('visibility', 0.5)
        
        if vis_r_arm >= 0.3:
            shooting_side = 'Right'
            shooting_elbow_angle = angle_r_elbow
            bridge_side = 'Left'
            bridge_elbow_angle = angle_l_elbow
        else:
            shooting_side = 'Left'
            shooting_elbow_angle = angle_l_elbow
            bridge_side = 'Right'
            bridge_elbow_angle = angle_r_elbow

        # 5. Tentukan Kaki Belakang (Tumpuan) vs Kaki Depan dengan Pengecekan Oklusi:
        # Cek validitas geometri kaki: lutut harus berada di bawah pinggul secara anatomis
        r_leg_valid = (r_knee[1] > r_hip[1]) and (angle_r_knee > 40.0)
        l_leg_valid = (l_knee[1] > l_hip[1]) and (angle_l_knee > 40.0)

        if r_leg_valid and l_leg_valid:
            if angle_r_knee >= angle_l_knee:
                back_leg_side = 'Right'
                back_knee_angle = angle_r_knee
                front_leg_side = 'Left'
                front_knee_angle = angle_l_knee
            else:
                back_leg_side = 'Left'
                back_knee_angle = angle_l_knee
                front_leg_side = 'Right'
                front_knee_angle = angle_r_knee
        elif r_leg_valid:
            back_leg_side = 'Right'
            back_knee_angle = angle_r_knee
            front_leg_side = 'Right (Visible)'
            front_knee_angle = angle_r_knee
        elif l_leg_valid:
            back_leg_side = 'Left'
            back_knee_angle = angle_l_knee
            front_leg_side = 'Left (Visible)'
            front_knee_angle = angle_l_knee
        else:
            back_leg_side = 'Right'
            back_knee_angle = max(angle_r_knee, angle_l_knee)
            front_leg_side = 'Left'
            front_knee_angle = min(angle_r_knee, angle_l_knee)

        # 6. Evaluasi Kesalahan Berdasarkan Aturan
        errors = []
        warnings = []
        joint_status = {}

        # Evaluasi Siku Menembak
        r_el = self.rules['shooting_elbow']
        if r_el['min_ideal'] <= shooting_elbow_angle <= r_el['max_ideal']:
            joint_status['shooting_elbow'] = 'CORRECT'
        elif r_el['warning_min'] <= shooting_elbow_angle <= r_el['warning_max']:
            joint_status['shooting_elbow'] = 'WARNING'
            warnings.append(
                f"Siku tangan ayun ({shooting_side}) sedikit menyimpang: {shooting_elbow_angle:.1f}° (Ideal: 48°-105°)"
            )
        else:
            joint_status['shooting_elbow'] = 'ERROR'
            if shooting_elbow_angle < r_el['min_ideal']:
                errors.append(
                    f"Siku tangan ayun ({shooting_side}) terlalu menekuk: {shooting_elbow_angle:.1f}°"
                )
            else:
                errors.append(
                    f"Siku tangan ayun ({shooting_side}) kaku/terlalu lurus: {shooting_elbow_angle:.1f}° (Ideal ayunan: ~80°-95°)"
                )

        # Evaluasi Kaki Belakang (Tumpu)
        r_bk = self.rules['back_knee']
        if back_knee_angle >= r_bk['min_ideal']:
            joint_status['back_knee'] = 'CORRECT'
        elif back_knee_angle >= r_bk['warning_min']:
            joint_status['back_knee'] = 'WARNING'
            warnings.append(
                f"Kaki tumpu ({back_leg_side}) agak menekuk: {back_knee_angle:.1f}° (Ideal: > 155°)"
            )
        else:
            joint_status['back_knee'] = 'ERROR'
            errors.append(
                f"Kaki tumpu ({back_leg_side}) terlalu menekuk: {back_knee_angle:.1f}° (Kuda-kuda goyang, ideal lurus/stabil)"
            )

        # Evaluasi Kaki Depan
        r_fk = self.rules['front_knee']
        if r_fk['min_ideal'] <= front_knee_angle <= r_fk['max_ideal']:
            joint_status['front_knee'] = 'CORRECT'
        elif r_fk['warning_min'] <= front_knee_angle <= r_fk['warning_max']:
            joint_status['front_knee'] = 'WARNING'
            warnings.append(
                f"Lutut kaki depan ({front_leg_side}) menyimpang: {front_knee_angle:.1f}°"
            )
        else:
            joint_status['front_knee'] = 'ERROR'
            if front_knee_angle > r_fk['max_ideal']:
                errors.append(
                    f"Kaki depan ({front_leg_side}) terlalu kaku/lurus: {front_knee_angle:.1f}°"
                )
            else:
                errors.append(
                    f"Kaki depan ({front_leg_side}) terlalu jongkok: {front_knee_angle:.1f}°"
                )

        # Evaluasi Kemiringan Torso
        r_tor = self.rules['torso_incline']
        if torso_incline <= r_tor['max_ideal']:
            joint_status['torso'] = 'CORRECT'
        elif torso_incline <= r_tor['warning_max']:
            joint_status['torso'] = 'WARNING'
            warnings.append(
                f"Badan agak tegak: {torso_incline:.1f}° terhadap meja"
            )
        else:
            joint_status['torso'] = 'ERROR'
            errors.append(
                f"Badan terlalu tegak: {torso_incline:.1f}° (Pemain kurang membungkuk mendekati meja)"
            )

        # Hitung Posture Score (0 - 100)
        # Bobot: shooting_elbow (30%), back_knee (35%), front_knee (15%), torso (20%)
        weights = {'shooting_elbow': 30, 'back_knee': 35, 'front_knee': 15, 'torso': 20}
        score = 0.0
        for comp, w in weights.items():
            status = joint_status.get(comp, 'ERROR')
            if status == 'CORRECT':
                score += w
            elif status == 'WARNING':
                score += w * 0.7
            else:
                score += w * 0.2

        overall_status = "BENAR" if (len(errors) == 0 and score >= 75.0) else "SALAH"

        return {
            'overall_status': overall_status,
            'score': round(score, 1),
            'errors': errors,
            'warnings': warnings,
            'joint_status': joint_status,
            'angles': {
                'shooting_elbow': round(shooting_elbow_angle, 1),
                'shooting_side': shooting_side,
                'bridge_elbow': round(bridge_elbow_angle, 1),
                'bridge_side': bridge_side,
                'back_knee': round(back_knee_angle, 1),
                'back_leg_side': back_leg_side,
                'front_knee': round(front_knee_angle, 1),
                'front_leg_side': front_leg_side,
                'torso_incline': round(torso_incline, 1),
                'l_elbow': round(angle_l_elbow, 1),
                'r_elbow': round(angle_r_elbow, 1),
                'l_knee': round(angle_l_knee, 1),
                'r_knee': round(angle_r_knee, 1)
            }
        }
