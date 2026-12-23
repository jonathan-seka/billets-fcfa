"""Étape 1 de la v2 : entraîner le détecteur de billets (YOLOv8n, transfer learning).

    python entrainement_v2/1_entrainer_detecteur.py

Données
-------
boites_billets.csv donne, pour chacune des 260 photos, le rectangle qui entoure le billet
(coordonnées entre 0 et 1 : x0, y0 = coin haut gauche ; x1, y1 = coin bas droit).
Annotation assistée : une boîte était proposée automatiquement (GrabCut ou FastSAM),
puis vérifiée photo par photo ; 70 boîtes fausses ont été retracées à la main.

Séparation
----------
Exactement les mêmes billets physiques qu'en v1 pour l'entraînement, la validation et le test :
aucune photo d'un billet du test n'est vue pendant l'entraînement (pas de fuite de données).

Sortie
------
modele/detecteur.onnx (format ONNX : utilisable sans PyTorch, avec onnxruntime).
Durée : environ 35 minutes sur CPU, 3 minutes sur GPU (Colab).
"""
import os
from pathlib import Path

import pandas as pd
from PIL import Image, ImageOps
from ultralytics import YOLO

RACINE = Path(__file__).resolve().parent.parent
VALIDATION = ["500_D", "1000_D", "2000_D", "5000_C", "10000_C"]
TEST = ["500_E", "1000_E", "2000_E", "5000_D", "10000_D"]
DOSSIER = RACINE / "entrainement_v2" / "yolo"


def preparer_jeu_yolo():
    """Écrit le jeu de données au format YOLO : une image + un fichier .txt par photo.
    Chaque .txt contient « classe centre_x centre_y largeur hauteur » (valeurs entre 0 et 1)."""
    boites = pd.read_csv(RACINE / "entrainement_v2" / "boites_billets.csv")
    meta = pd.read_csv(RACINE / "data" / "metadata.csv", dtype=str).merge(boites, on="fichier")
    for _, r in meta.iterrows():
        ens = "val" if r.billet in VALIDATION else "test" if r.billet in TEST else "train"
        for sous in ["images", "labels"]:
            os.makedirs(DOSSIER / sous / ens, exist_ok=True)
        nom = Path(r.fichier).stem
        image = ImageOps.exif_transpose(Image.open(RACINE / "data" / r.fichier)).convert("RGB")
        image.thumbnail((1024, 1024))  # photos réduites : entraînement plus rapide
        image.save(DOSSIER / "images" / ens / f"{nom}.jpg", quality=92)
        cx, cy = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
        (DOSSIER / "labels" / ens / f"{nom}.txt").write_text(f"0 {cx:.5f} {cy:.5f} {r.x1 - r.x0:.5f} {r.y1 - r.y0:.5f}\n")
    (DOSSIER / "billets.yaml").write_text(
        f"path: {DOSSIER}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: billet\n")


if __name__ == "__main__":
    preparer_jeu_yolo()
    # yolov8n.pt : petit détecteur pré-entraîné sur COCO (330 000 images) ; on l'adapte aux billets.
    modele = YOLO("yolov8n.pt")
    modele.train(data=str(DOSSIER / "billets.yaml"), epochs=40, imgsz=512, batch=16, seed=0,
                 fliplr=0.0,     # pas de miroir : un billet vu en miroir n'existe pas
                 degrees=20,     # petites rotations
                 mosaic=0.5, patience=15, project=str(DOSSIER / "runs"), name="billet", exist_ok=True)
    # Mesure une seule fois sur le test (billets jamais vus)
    r = modele.val(data=str(DOSSIER / "billets.yaml"), split="test", imgsz=512)
    print(f"Test : mAP50 = {r.box.map50:.3f} | précision = {r.box.mp:.3f} | rappel = {r.box.mr:.3f}")
    chemin = modele.export(format="onnx", imgsz=512, simplify=True)
    os.replace(chemin, RACINE / "modele" / "detecteur.onnx")
    print("Détecteur enregistré dans modele/detecteur.onnx")
