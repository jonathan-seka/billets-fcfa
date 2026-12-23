"""Reconnaître la valeur d'un billet FCFA (BCEAO) sur une photo — version 2.

Utilisation
-----------
    python predire.py photo.jpg

Exemple de sortie
-----------------
    Billet de 5 000 F
    (billet trouvé : 91% | valeur : 93%)

Fonctionnement en 2 étapes
--------------------------
1. DÉTECTION : un détecteur YOLOv8n (modele/detecteur.onnx) cherche OÙ est le billet
   dans la photo et le découpe. Le décor (pagne, table, main...) est ainsi retiré.
   Si aucun billet n'est trouvé, le script répond « Aucun billet trouvé ».
2. CLASSIFICATION : le classifieur EfficientNetB0 (modele/classifieur.keras) reçoit
   seulement le billet découpé et renvoie 5 probabilités, une par valeur.
   Si la plus grande est sous le seuil (config.json), il répond « Reprends la photo »
   au lieu de risquer une mauvaise réponse.

Ce script n'a besoin ni de GPU, ni d'Internet. L'entraînement est décrit dans
entrainement_v2/ (détecteur) et notebooks/entrainement.ipynb (classifieur v1).
"""
import json  # lire le fichier de réglages config.json
import sys  # lire les arguments tapés dans le terminal (le nom de la photo)
from pathlib import Path  # chemins de fichiers, sous Windows comme sous Linux

import numpy as np  # calculs sur des tableaux de nombres
from PIL import Image, ImageOps  # ouvrir et modifier les images
import tensorflow as tf  # redimensionner l'image avec la même fonction qu'à l'entraînement
from tensorflow import keras  # charger le classifieur

from detection import charger_detecteur, decouper, detecter_billet  # étape 1

# Dossier « modele » situé à côté de ce fichier : le script le trouve où qu'on le lance.
DOSSIER_MODELE = Path(__file__).parent / "modele"


def charger_modeles():
    """Charge le détecteur, le classifieur et leurs réglages.

    Renvoie
    -------
    detecteur : session ONNX Runtime (étape 1, trouver le billet)
    classifieur : keras.Model (étape 2, reconnaître la valeur)
    config : dict, par exemple
        {"classes": ["500", "1000", "2000", "5000", "10000"], "taille": 224,
         "seuil": 0.5, "seuil_detection": 0.25, "marge": 0.05}
    """
    config = json.loads((DOSSIER_MODELE / "config.json").read_text(encoding="utf-8"))
    detecteur = charger_detecteur(DOSSIER_MODELE / "detecteur.onnx")
    classifieur = keras.models.load_model(DOSSIER_MODELE / "classifieur.keras")
    return detecteur, classifieur, config


def ouvrir(image):
    """Accepte un chemin de fichier (predire.py) ou une image PIL (app.py).
    Remet la photo dans le bon sens (étiquette EXIF des téléphones) et en RGB."""
    if not isinstance(image, Image.Image):
        image = Image.open(image)
    return ImageOps.exif_transpose(image).convert("RGB")


def predire(image, detecteur, classifieur, config):
    """Les 2 étapes : trouver le billet, puis reconnaître sa valeur.

    Renvoie un dictionnaire :
        valeur     : "5000", ou None (aucun billet trouvé, ou confiance trop faible)
        trouve     : True si un billet a été détecté
        boite      : (gauche, haut, droite, bas) en pixels, ou None
        conf_det   : confiance du détecteur (0 à 1)
        probas     : les 5 probabilités du classifieur (tableau vide si pas de billet)
    """
    image = ouvrir(image)

    # Étape 1 : détection
    boite, conf_det = detecter_billet(image, detecteur, config["seuil_detection"])
    if boite is None:
        return {"valeur": None, "trouve": False, "boite": None, "conf_det": conf_det, "probas": np.array([])}

    # Étape 2 : classification du billet découpé, préparé comme pendant l'entraînement
    billet = decouper(image, boite, config["marge"])
    tableau = tf.image.resize(np.asarray(billet), (config["taille"], config["taille"])).numpy()
    # [None] ajoute la dimension « lot » : le modèle attend (1, 224, 224, 3).
    # Pas de normalisation : EfficientNet ramène lui-même les pixels 0-255 à son échelle.
    probas = classifieur.predict(tableau[None], verbose=0)[0]
    i = int(np.argmax(probas))  # position de la plus grande probabilité
    valeur = config["classes"][i] if probas[i] >= config["seuil"] else None
    return {"valeur": valeur, "trouve": True, "boite": boite, "conf_det": conf_det, "probas": probas}


def formater(valeur):
    """Écrit 5000 à la française : « 5 000 »."""
    return f"{int(valeur):,}".replace(",", " ")


def main():
    """Programme principal : python predire.py photo.jpg"""
    if len(sys.argv) != 2:
        print("Utilisation : python predire.py photo.jpg")
        sys.exit(1)
    chemin = Path(sys.argv[1])
    if not chemin.exists():
        print(f"Fichier introuvable : {chemin}")
        sys.exit(1)

    detecteur, classifieur, config = charger_modeles()
    r = predire(chemin, detecteur, classifieur, config)

    if not r["trouve"]:
        print("Aucun billet trouvé : reprends la photo, billet bien visible")
        print(f"(billet trouvé : {r['conf_det']:.0%})")
    elif r["valeur"] is None:
        print("Reprends la photo")
        print(f"(billet trouvé : {r['conf_det']:.0%} | valeur : {r['probas'].max():.0%})")
    else:
        print(f"Billet de {formater(r['valeur'])} F")
        print(f"(billet trouvé : {r['conf_det']:.0%} | valeur : {r['probas'].max():.0%})")


# main() ne se lance que si on exécute ce fichier directement (pas quand app.py l'importe).
if __name__ == "__main__":
    main()
