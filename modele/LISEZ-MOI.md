# Modèles

Version 2 (utilisée par `predire.py` et `app.py`) :

- `detecteur.onnx` : étape 1, détecteur YOLOv8n qui trouve le billet dans la photo (créé par `entrainement_v2/1_entrainer_detecteur.py`).
- `classifieur.keras` : étape 2, EfficientNetB0 pré-entraîné (base gelée) qui reconnaît la valeur du billet découpé (créé par `entrainement_v2/2_entrainer_classifieur.py`).
- `config.json` : réglages (classes, taille d'image, seuil de confiance, seuil de détection, marge de découpe).

Version 1 (gardée pour la comparaison) :

- `v1/billets.keras` et `v1/config.json` : modèle de l'entretien, qui regarde la photo entière (partie B13 de `notebooks/entrainement.ipynb`).
