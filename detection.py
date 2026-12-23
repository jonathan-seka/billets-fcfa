"""Étape 1 : trouver le billet dans la photo avec le détecteur YOLOv8n (format ONNX)."""
import numpy as np
import onnxruntime as ort
from PIL import Image

TAILLE_DET = 512  # taille d'entrée du détecteur


def charger_detecteur(chemin):
    """Ouvre le détecteur ONNX (CPU, aucune carte graphique nécessaire)."""
    return ort.InferenceSession(str(chemin), providers=["CPUExecutionProvider"])


def detecter_billet(image, session, seuil=0.25):
    """Renvoie la boîte du billet (gauche, haut, droite, bas) en pixels et sa confiance,
    ou (None, confiance) si aucun billet n'est trouvé."""
    w, h = image.size
    k = TAILLE_DET / max(w, h)                       # on réduit la photo sans la déformer
    nw, nh = int(round(w * k)), int(round(h * k))
    fond = Image.new("RGB", (TAILLE_DET, TAILLE_DET), (114, 114, 114))
    dx, dy = (TAILLE_DET - nw) // 2, (TAILLE_DET - nh) // 2
    fond.paste(image.resize((nw, nh)), (dx, dy))     # photo centrée sur un carré gris
    x = np.asarray(fond, np.float32).transpose(2, 0, 1)[None] / 255.0
    sortie = session.run(None, {session.get_inputs()[0].name: x})[0][0]  # (5, N) : cx, cy, l, h, score
    i = int(np.argmax(sortie[4]))                    # la boîte la plus sûre
    conf = float(sortie[4, i])
    if conf < seuil:
        return None, conf
    cx, cy, bw, bh = sortie[:4, i]
    gauche, haut = (cx - bw / 2 - dx) / k, (cy - bh / 2 - dy) / k   # retour aux coordonnées de la photo
    droite, bas = (cx + bw / 2 - dx) / k, (cy + bh / 2 - dy) / k
    return (max(0, gauche), max(0, haut), min(w, droite), min(h, bas)), conf


def decouper(image, boite, marge=0.05):
    """Découpe le billet avec une petite marge (5 %) pour ne pas couper ses bords."""
    g, t, d, b = boite
    mx, my = (d - g) * marge, (b - t) * marge
    w, h = image.size
    return image.crop((int(max(0, g - mx)), int(max(0, t - my)), int(min(w, d + mx)), int(min(h, b + my))))
