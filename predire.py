"""Reconnaître la valeur d'un billet FCFA sur une photo.

Utilisation :
    python predire.py photo.jpg

Le script affiche la valeur du billet, par exemple « Billet de 5 000 F ».
Si le modèle n'est pas assez sûr de lui, il affiche « Reprends la photo ».
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import tensorflow as tf
from tensorflow import keras

DOSSIER_MODELE = Path(__file__).parent / "modele"


def charger_modele():
    """Charge le modèle entraîné et sa configuration (classes, taille, seuil)."""
    modele = keras.models.load_model(DOSSIER_MODELE / "billets.keras")
    config = json.loads((DOSSIER_MODELE / "config.json").read_text(encoding="utf-8"))
    return modele, config


def recadrer_centre(image, part):
    """Garde la partie centrale de la photo (part = 0.8 -> 80 % de la largeur et de la hauteur).

    Même calcul que tf.image.central_crop, utilisé pendant l'entraînement.
    """
    largeur, hauteur = image.size
    gauche = int((largeur - largeur * part) / 2)
    haut = int((hauteur - hauteur * part) / 2)
    return image.crop((gauche, haut, largeur - gauche, hauteur - haut))


def preparer_image(image, taille, recadrage=1.0):
    """Transforme une photo en tableau de nombres prêt pour le modèle."""
    if not isinstance(image, Image.Image):
        image = Image.open(image)
    image = ImageOps.exif_transpose(image)   # remet dans le bon sens une photo de téléphone
    image = image.convert("RGB")             # 3 canaux de couleur : rouge, vert, bleu
    if recadrage < 1:
        image = recadrer_centre(image, recadrage)  # moins de décor, plus de billet
    # même redimensionnement qu'à l'entraînement (tf.image.resize), pour des pixels identiques
    tableau = tf.image.resize(np.asarray(image), (taille, taille)).numpy()
    return np.expand_dims(tableau, axis=0)   # le modèle attend un lot : (1, taille, taille, 3)


def predire(image, modele, config):
    """Renvoie (valeur, probabilités). valeur vaut None si le modèle n'est pas assez sûr."""
    tableau = preparer_image(image, config["taille"], config.get("recadrage", 1.0))
    probas = modele.predict(tableau, verbose=0)[0]
    meilleure = int(np.argmax(probas))
    if probas[meilleure] < config["seuil"]:
        return None, probas
    return config["classes"][meilleure], probas


def formater(valeur):
    """5000 -> « 5 000 »"""
    return f"{int(valeur):,}".replace(",", " ")


def main():
    if len(sys.argv) != 2:
        print("Utilisation : python predire.py photo.jpg")
        sys.exit(1)

    chemin = Path(sys.argv[1])
    if not chemin.exists():
        print(f"Fichier introuvable : {chemin}")
        sys.exit(1)

    modele, config = charger_modele()
    valeur, probas = predire(chemin, modele, config)

    if valeur is None:
        print("Reprends la photo")
    else:
        print(f"Billet de {formater(valeur)} F")
    print(f"(confiance : {probas.max():.0%})")


if __name__ == "__main__":
    main()
