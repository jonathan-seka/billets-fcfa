"""Étape 2 de la v2 : entraîner le classifieur sur les billets découpés, et comparer v1 / v2.

    python entrainement_v2/2_entrainer_classifieur.py

Méthode
-------
- Base EfficientNetB0 pré-entraînée sur ImageNet, GELÉE (on reprend celle du modèle v1).
- Pour chaque photo : 1 vue propre + 6 vues augmentées (rotation, zoom, décalage,
  couleurs douces), puis on calcule une fois les 1 280 caractéristiques de la base.
- Seule la couche de décision Dense(5) apprend (6 405 poids), avec le poids des classes.
- Comparaison honnête : la v1 (photo entière recadrée au centre) est réentraînée avec
  EXACTEMENT la même recette ; seule la détection change.
- La v2 est évaluée DE BOUT EN BOUT : sur le test, le billet est découpé par le détecteur,
  pas par l'annotation. Choix sur la validation, mesure unique sur le test, 3 graines.

Sortie
------
modele/classifieur.keras et entrainement_v2/comparaison_v1_v2.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))
from detection import charger_detecteur, decouper, detecter_billet  # noqa: E402
from predire import ouvrir  # noqa: E402

CLASSES = ["500", "1000", "2000", "5000", "10000"]
VALIDATION = ["500_D", "1000_D", "2000_D", "5000_C", "10000_C"]
TEST = ["500_E", "1000_E", "2000_E", "5000_D", "10000_D"]

v1 = keras.models.load_model(RACINE / "modele" / "v1" / "billets.keras")
base, augmentation = v1.get_layer("efficientnetb0"), v1.get_layer("augmentation")
moyenne = keras.layers.GlobalAveragePooling2D()


def tableau(image):
    """Image PIL -> tableau 224 x 224 x 3 (pixels 0-255, comme à l'entraînement)."""
    return tf.image.resize(np.asarray(image), (224, 224)).numpy()


def centre(image, part=0.8):
    """Recadrage central de la v1 (on garde 80 % au centre)."""
    w, h = image.size
    g, t = int((w - w * part) / 2), int((h - h * part) / 2)
    return image.crop((g, t, w - g, h - t))


def caracteristiques(X):
    """Les 1 280 nombres que la base EfficientNetB0 gelée « voit » dans chaque image."""
    return np.concatenate([moyenne(base(X[i:i + 32], training=False)).numpy() for i in range(0, len(X), 32)])


def avec_augmentation(X, n=6):
    """Vue propre + n vues augmentées -> tableau (n + 1, nb_photos, 1280)."""
    vues = [caracteristiques(X)]
    for _ in range(n):
        vues.append(caracteristiques(np.concatenate([augmentation(X[i:i + 32], training=True).numpy()
                                                     for i in range(0, len(X), 32)])))
    return np.stack(vues)


def entrainer_tete(F, y, graine):
    """Couche de décision Dense(5) entraînée sur les caractéristiques (toutes les vues)."""
    keras.utils.set_random_seed(graine)
    X, Y = np.concatenate(list(F)), np.tile(y, len(F))
    poids = compute_class_weight("balanced", classes=np.arange(5), y=Y)
    tete = keras.Sequential([keras.Input((1280,)), keras.layers.Dropout(0.3), keras.layers.Dense(5, activation="softmax")])
    tete.compile(keras.optimizers.Adam(1e-3), "sparse_categorical_crossentropy")
    tete.fit(X, Y, epochs=35, batch_size=32, class_weight=dict(enumerate(poids)), verbose=0)
    return tete


if __name__ == "__main__":
    tf.random.set_seed(0)
    meta = pd.read_csv(RACINE / "data" / "metadata.csv", dtype=str)
    boites = pd.read_csv(RACINE / "entrainement_v2" / "boites_billets.csv").set_index("fichier")
    ens = np.where(meta.billet.isin(VALIDATION), "val", np.where(meta.billet.isin(TEST), "test", "train"))
    y = meta.valeur.map(CLASSES.index).values
    images = [ouvrir(RACINE / "data" / f) for f in meta.fichier]

    # v1 : photo entière ; v2 (entraînement) : billet découpé avec l'annotation
    F_v1 = avec_augmentation(np.stack([tableau(centre(im)) for im in images]))
    F_v2 = avec_augmentation(np.stack([tableau(decouper(im, tuple(boites.loc[f, ["x0", "y0", "x1", "y1"]].to_numpy(float) * [im.width, im.height, im.width, im.height])))
                                       for im, f in zip(images, meta.fichier)]))
    # v2 (évaluation) : billet découpé par le DÉTECTEUR ; rien trouvé -> réponse « aucun billet »
    detecteur = charger_detecteur(RACINE / "modele" / "detecteur.onnx")
    detections = [detecter_billet(im, detecteur) for im in images]
    trouve = np.array([b is not None for b, _ in detections])
    E_v2 = caracteristiques(np.stack([tableau(decouper(im, b) if b is not None else centre(im))
                                      for im, (b, _) in zip(images, detections)]))

    lignes = []
    for nom, F, E in [("v1 photo entière", F_v1, F_v1[0]), ("v2 détection + classification", F_v2, E_v2)]:
        for graine in range(3):
            t_val = entrainer_tete(F[:, ens == "train"], y[ens == "train"], graine)
            p_val = t_val.predict(E[ens == "val"], verbose=0)
            t_fin = entrainer_tete(F[:, ens != "test"], y[ens != "test"], graine)
            p = t_fin.predict(E[ens == "test"], verbose=0)
            ok = p.argmax(1) == y[ens == "test"]
            rep = p.max(1) >= 0.5
            if nom.startswith("v2"):
                rep &= trouve[ens == "test"]
            lignes.append({"methode": nom, "graine": graine,
                           "val_f1_macro": f1_score(y[ens == "val"], p_val.argmax(1), average="macro"),
                           "test_exactitude": ok.mean(), "test_repond": rep.mean(), "test_justes_parmi_reponses": ok[rep].mean()})
            print(lignes[-1])
            if nom.startswith("v2") and graine == 0:
                tete_finale = t_fin
    pd.DataFrame(lignes).to_csv(RACINE / "entrainement_v2" / "comparaison_v1_v2.csv", index=False)

    # Modèle final : base gelée + couche de décision de la v2 (graine 0), enregistré en un seul fichier
    entree = keras.Input((224, 224, 3), name="billet_decoupe")
    sortie = keras.layers.Dense(5, activation="softmax", name="decision")(keras.layers.GlobalAveragePooling2D()(base(entree, training=False)))
    classifieur = keras.Model(entree, sortie, name="classifieur_v2")
    classifieur.get_layer("decision").set_weights(tete_finale.layers[-1].get_weights())
    classifieur.save(RACINE / "modele" / "classifieur.keras")
    print("Classifieur enregistré dans modele/classifieur.keras")
