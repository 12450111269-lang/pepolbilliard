"""
Modul Kalkulator Sudut Biomekanika Tubuh
Menggunakan perhitungan trigonometri vektor 2D dan kemiringan garis.
"""

import numpy as np


def calculate_angle_3points(p_a, p_b, p_c):
    """
    Menghitung sudut pada titik tengah p_b yang dibentuk oleh vektor BA dan BC.
    
    Parameters:
        p_a (tuple/list): Koordinat titik pertama [x, y]
        p_b (tuple/list): Koordinat titik tengah / vertex [x, y]
        p_c (tuple/list): Koordinat titik ketiga [x, y]
        
    Returns:
        float: Sudut dalam derajat (0 - 180)
    """
    ba = np.array([p_a[0] - p_b[0], p_a[1] - p_b[1]], dtype=np.float64)
    bc = np.array([p_c[0] - p_b[0], p_c[1] - p_b[1]], dtype=np.float64)
    
    mag_ba = np.linalg.norm(ba)
    mag_bc = np.linalg.norm(bc)
    
    if mag_ba < 1e-6 or mag_bc < 1e-6:
        return 0.0
        
    dot_product = np.dot(ba, bc)
    cos_angle = dot_product / (mag_ba * mag_bc)
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    
    angle_rad = np.arccos(cos_angle)
    return float(np.degrees(angle_rad))


def calculate_line_inclination_horizontal(p1, p2):
    """
    Menghitung sudut kemiringan garis antara p1 dan p2 terhadap sumbu horizontal.
    0 derajat = mendatar sejajar meja, 90 derajat = tegak vertikal.
    """
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    
    angle_rad = np.arctan2(abs(dy), abs(dx))
    return float(np.degrees(angle_rad))


def calculate_line_inclination_vertical(p1, p2):
    """
    Menghitung sudut kemiringan garis antara p1 dan p2 terhadap sumbu vertikal.
    0 derajat = tegak lurus ke bawah/atas, 90 derajat = mendatar.
    """
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    
    angle_rad = np.arctan2(abs(dx), abs(dy))
    return float(np.degrees(angle_rad))
