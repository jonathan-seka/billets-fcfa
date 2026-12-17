"""Reconnaître la valeur d'un billet FCFA (BCEAO) sur une photo.

Utilisation
-----------
    python predire.py photo.jpg

Exemple de sortie
-----------------
    Billet de 5 000 F
    (confiance : 93%)

Si la confiance du modèle est sous le seuil (config.json), le script affiche
« Reprends la photo » au lieu de risquer une mauvaise réponse.

Fonctionnement
--------------
1. On charge le modèle entraîné (modele/billets.keras) et ses réglages (modele/config.json).
2. On prépare la photo EXACTEMENT comme pendant l'entraînement :
   remise dans le bon sens, couleurs RGB, recadrage au centre, redimensionnement 224 x 224.
3. Le modèle renvoie 5 probabilités, une par valeur de billet.
4. On garde la plus grande : si elle dépasse le seuil, c'est la réponse,
   sinon on demande une nouvelle photo.

Ce script n'a besoin ni de GPU, ni d'Internet : l'entraînement a été fait une fois
dans le notebook (notebooks/entrainement.ipynb), ici on utilise seulement le résultat.
"""
import json  # lire le fichier de réglages config.json
import sys  # lire les arguments tapés dans le terminal (le nom de la photo)
from pathlib import Path  # manipuler les chemins de fichiers, sous Windows comme sous Linux

import numpy as np  # calculs sur des tableaux de nombres
from PIL import Image, ImageOps  # ouvrir et modifier les images
import tensorflow as tf  # redimensionner l'image avec la même fonction qu'à l'entraînement
from tensorflow import keras  # charger le modèle enregistré

# Dossier « modele » situé à côté de ce fichier : le script le trouve où qu'on le lance.
DOSSIER_MODELE = Path(__file__).parent / "modele"


def charger_modele():
    """Charge le modèle entraîné et ses réglages.

    Renvoie
    -------
    modele : keras.Model
        Le réseau entraîné (EfficientNetB0 gelé + couche de décision à 5 sorties).
    config : dict
        Les réglages enregistrés par le notebook, par exemple :
        {"classes": ["500", "1000", "2000", "5000", "10000"],
         "taille": 224, "seuil": 0.5, "recadrage": 0.8}
    """
    modele = keras.models.load_model(DOSSIER_MODELE / "billets.keras")
    config = json.loads((DOSSIER_MODELE / "config.json").read_text(encoding="utf-8"))
    return modele, config


def recadrer_centre(image, part):
    """Garde seulement la partie centrale de la photo.

    Avec part = 0.8, on garde 80 % de la largeur et 80 % de la hauteur, au centre.
    Le billet est en général au centre et le décor sur les bords : le modèle
    regarde ainsi davantage le billet.

    C'est le même calcul que tf.image.central_crop, utilisé pendant l'entraînement :
    il faut recadrer de la même façon ici, sinon le modèle recevrait des images
    différentes de celles sur lesquelles il a appris.

    Exemple : photo de 1000 px de large, part = 0.8
        on garde 800 px, donc on retire (1000 - 800) / 2 = 100 px à gauche et à droite.
    """
    largeur, hauteur = image.size
    gauche = int((largeur - largeur * part) / 2)  # pixels retirés à gauche (et à droite)
    haut = int((hauteur - hauteur * part) / 2)  # pixels retirés en haut (et en bas)
    # crop attend (gauche, haut, droite, bas)
    return image.crop((gauche, haut, largeur - gauche, hauteur - haut))


def preparer_image(image, taille, recadrage=1.0):
    """Transforme une photo en tableau de nombres prêt pour le modèle.

    Paramètres
    ----------
    image : chemin de fichier ou image PIL
        predire.py donne un chemin, app.py donne directement une image.
    taille : int
        Côté de l'image attendue par le modèle (224).
    recadrage : float
        Part de la photo gardée au centre (0.8). 1.0 = pas de recadrage.

    Renvoie
    -------
    numpy.ndarray de forme (1, taille, taille, 3), pixels entre 0 et 255.
    La normalisation des pixels est faite à l'intérieur du modèle (EfficientNet),
    on n'a donc pas à la faire ici : impossible de l'oublier.
    """
    if not isinstance(image, Image.Image):
        image = Image.open(image)  # on a reçu un chemin : on ouvre le fichier
    # Un téléphone enregistre souvent la photo couchée, avec une étiquette EXIF
    # « à tourner de 90° ». exif_transpose applique cette rotation.
    image = ImageOps.exif_transpose(image)
    # 3 canaux de couleur (Rouge, Vert, Bleu) : certaines images en ont 4
    # (PNG avec transparence) ou 1 (noir et blanc).
    image = image.convert("RGB")
    if recadrage < 1:
        image = recadrer_centre(image, recadrage)  # moins de décor, plus de billet
    # Même fonction de redimensionnement qu'à l'entraînement (tf.image.resize),
    # pour obtenir exactement les mêmes pixels.
    tableau = tf.image.resize(np.asarray(image), (taille, taille)).numpy()
    # Le modèle travaille par lots de photos : même pour une seule photo,
    # il attend la forme (1, 224, 224, 3). expand_dims ajoute ce « 1 » devant.
    return np.expand_dims(tableau, axis=0)


def predire(image, modele, config):
    """Prédit la valeur du billet sur une photo.

    Renvoie
    -------
    valeur : str ou None
        La valeur du billet ("5000"...), ou None si la confiance est sous le seuil.
    probas : numpy.ndarray de 5 nombres
        La probabilité de chaque valeur, dans l'ordre de config["classes"].
        Leur somme fait 1 (100 %).
    """
    tableau = preparer_image(image, config["taille"], config.get("recadrage", 1.0))
    # predict renvoie un tableau (1, 5) : [0] prend la seule photo du lot.
    probas = modele.predict(tableau, verbose=0)[0]
    # argmax = position de la plus grande probabilité (0 à 4).
    meilleure = int(np.argmax(probas))
    # Confiance = plus grande probabilité. Sous le seuil, on préfère ne pas répondre.
    if probas[meilleure] < config["seuil"]:
        return None, probas
    return config["classes"][meilleure], probas


def formater(valeur):
    """Écrit un montant à la française : 5000 -> « 5 000 »."""
    # ":," ajoute un séparateur de milliers (5,000), qu'on remplace par une espace.
    return f"{int(valeur):,}".replace(",", " ")


def main():
    """Programme lancé par : python predire.py photo.jpg"""
    # sys.argv = ce qu'on a tapé : ["predire.py", "photo.jpg"]
    if len(sys.argv) != 2:
        print("Utilisation : python predire.py photo.jpg")
        sys.exit(1)  # 1 = terminé avec une erreur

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
    print(f"(confiance : {probas.max():.0%})")  # 0.93 -> « 93% »


# Ce bloc ne s'exécute que si on lance ce fichier directement.
# Quand app.py fait « from predire import ... », main() ne se lance pas :
# app.py peut réutiliser les fonctions sans déclencher le programme.
if __name__ == "__main__":
    main()
