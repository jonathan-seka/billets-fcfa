# Reconnaître un billet FCFA sur une photo

Test pratique **QuanTech** · stage Intelligence Artificielle · Jonathan Seka Kouame

On prend un billet BCEAO en photo avec un téléphone, et le programme répond sa valeur : **500, 1 000, 2 000, 5 000 ou 10 000 F**. S'il ne trouve pas de billet, ou s'il n'est pas assez sûr, il demande de **reprendre la photo**.

![Exemples sur des billets du test](docs/exemples_v2.jpg)

## Version 2 : détecter le billet, puis le reconnaître

Lors de la soutenance, le jury a fait une remarque : **il faut d'abord détecter le billet dans la photo**, puis reconnaître sa valeur. La version 1 regardait toute la photo, avec le décor (pagne, table, main…), ce qui causait la plupart de ses erreurs. La version 2 fonctionne donc en 2 étapes :

1. **Détection** : un détecteur **YOLOv8n** (pré-entraîné sur COCO, adapté aux billets) trouve où est le billet et le découpe.
2. **Classification** : **EfficientNetB0** (pré-entraîné sur ImageNet, base gelée) reconnaît la valeur du billet découpé.

**Résultats sur le test** (5 billets physiques jamais vus, 51 photos) :

| | v1 (photo entière) | **v2 (détection + classification)** |
|---|---|---|
| Bonnes réponses, sans seuil | 88,2 % | 88,2 % |
| Photos qui reçoivent une réponse | 84 % | **88 %** |
| Réponses justes parmi elles | 86 % (37 / 43) | **98 % (44 / 45)** |
| Réponses fausses données | 6 | **1** |
| 8 photos de nouveaux billets, lumière jaune | 2 justes, 1 fausse, 5 « Reprends » | **8 justes** |

Sans seuil, les deux versions trouvent autant de bonnes réponses. La différence est ailleurs : **la v2 ne se trompe presque plus quand elle répond**, et elle reconnaît des billets nouveaux là où la v1 hésitait.

Le détecteur seul trouve le billet sur le test avec un **mAP50 de 0,98** (précision 98 %, rappel 92 %).

➡️ **Résultats détaillés et comparaison honnête : [docs/RESULTATS.md](docs/RESULTATS.md)**

## Lancer le projet

```bash
git clone https://github.com/jonathan-seka/billets-fcfa.git
cd billets-fcfa
pip install -r requirements.txt
```

**Prédire la valeur d'un billet :**

```bash
python predire.py photo.jpg
```

Exemple de sortie :

```
Billet de 2 000 F
(billet trouvé : 83% | valeur : 100%)
```

**Bonus : page web**, qui affiche aussi le cadre vert autour du billet trouvé :

```bash
python app.py
```

puis ouvrir l'adresse affichée (par défaut http://127.0.0.1:7860).

## Contenu du dépôt

| Fichier | Rôle |
|---|---|
| `predire.py` | Script demandé : `python predire.py photo.jpg` (détection puis classification) |
| `detection.py` | Étape 1 : trouver et découper le billet (détecteur ONNX) |
| `app.py` | Page web Gradio (bonus) |
| `modele/detecteur.onnx` | Détecteur YOLOv8n entraîné, au format ONNX (sans PyTorch) |
| `modele/classifieur.keras` | Classifieur EfficientNetB0 entraîné sur les billets découpés |
| `modele/config.json` | Réglages : classes, taille d'image, seuils, marge de découpe |
| `modele/v1/` | Modèle de la version 1, gardé pour la comparaison |
| `entrainement_v2/` | Annotations des 260 photos et scripts d'entraînement de la v2 |
| `notebooks/entrainement.ipynb` | Version 1 : données, comparaison des modèles, choix du seuil (Google Colab, GPU) |
| `data/images/` | Mes 260 photos, rangées par valeur |
| `data/terrain/` | 8 photos de 2 billets absents du jeu de données (test « terrain ») |
| `data/metadata.csv` | Une ligne par photo : fichier, valeur, billet physique, numéro de série |
| `docs/RESULTATS.md` | Résultats, comparaison v1 / v2 et erreurs expliquées |

## La démarche

1. **Photos** : 260 photos de 24 billets physiques, prises au téléphone, recto et verso, sur des fonds, des distances et des lumières différentes, billets neufs ou usés, à plat, pliés ou tenus en main.
2. **Séparation par billet physique** grâce au numéro de série : 14 billets pour l'entraînement, 5 pour la validation, 5 pour le test. Un billet n'est jamais dans deux ensembles (pas de fuite de données). Le test sert seulement à mesurer.
3. **Version 1** (notebook) : comparaison d'un CNN construit de zéro, de MobileNetV2 (gelé et fine-tuning) puis d'EfficientNetB0 ; recadrage central, couleurs douces, choix du seuil sur la validation.
4. **Version 2** (`entrainement_v2/`) :
   - **Annotation** d'un rectangle autour du billet sur les 260 photos. Une boîte est d'abord proposée automatiquement (GrabCut ou FastSAM), puis vérifiée photo par photo ; 70 boîtes ont été retracées à la main.
   - **Détecteur YOLOv8n** entraîné sur ces boîtes, avec les mêmes billets en train / validation / test.
   - **Classifieur** entraîné sur les billets découpés ; à l'évaluation, le découpage vient du détecteur, pas de l'annotation (mesure de bout en bout).
   - **Comparaison honnête** : la v1 est réentraînée avec exactement la même recette ; seule la détection change.

## Choix techniques

- **Deux modèles plutôt qu'un.** Le détecteur retire le décor : le classifieur ne voit plus que le billet, quel que soit le fond ou la distance.
- **Transfer learning dans les deux étapes.** Avec seulement 14 billets d'entraînement, apprendre de zéro ne marche pas (21 % pour un CNN de zéro en v1). YOLOv8n part de COCO, EfficientNetB0 d'ImageNet.
- **Annotation assistée puis vérifiée.** Des outils automatiques font gagner du temps, mais une boîte fausse apprend des erreurs au détecteur : chaque boîte a été contrôlée.
- **ONNX pour le détecteur** : `predire.py` n'a besoin que d'`onnxruntime`, pas de PyTorch.
- **Deux seuils** : sous 0,25 de confiance de détection → « Aucun billet trouvé » ; sous 0,5 de confiance sur la valeur → « Reprends la photo ».
- **Pas de miroir** dans l'augmentation : un billet vu en miroir n'existe pas.

## Limites

- **Peu de billets physiques** (4 à 6 par valeur) : c'est toujours la principale limite. Les scores du test reposent sur 1 billet par valeur.
- **Billets tout petits dans la photo** (pris de très loin) : le détecteur les manque parfois (4 photos sur 51 au test) ; le programme demande alors de reprendre la photo.
- **Le test sur les nouveaux billets ne compte que 8 photos** (dans `data/terrain/`, 2 billets) : le gain est net, mais à confirmer sur plus de photos.
- Le modèle **ne détecte pas les faux billets** et lit **un seul billet par photo** (le plus visible).

**Avec plus de temps :** photographier plus de billets différents, détecter plusieurs billets dans la même photo (pour additionner un montant), et repérer les zones clés du billet (chiffre de la valeur, motif central) pour reconnaître aussi un billet plié.
