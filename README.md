# Reconnaître un billet FCFA sur une photo

Test pratique **QuanTech** · stage Intelligence Artificielle · Jonathan Seka Kouame

On prend un billet BCEAO en photo avec un téléphone, et le programme répond sa valeur : **500, 1 000, 2 000, 5 000 ou 10 000 F**. S'il n'est pas assez sûr, il répond **« Reprends la photo »**.

**Résultat :** sur des billets jamais vus pendant l'entraînement, le modèle reconnaît **88,2 %** des photos de test (45 / 51). Avec le seuil de confiance, il répond pour 84 % des photos, et 86 % de ces réponses sont justes.

➡️ **Résultats détaillés : [docs/RESULTATS.md](docs/RESULTATS.md)**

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
Billet de 5 000 F
(confiance : 93%)
```

**Bonus : page web** (prendre la photo avec la webcam ou importer une image) :

```bash
python app.py
```

puis ouvrir l'adresse affichée (par défaut http://127.0.0.1:7860).

**Conseil pour la photo :** le billet doit remplir la plus grande partie de l'image.

## Contenu du dépôt

| Fichier | Rôle |
|---|---|
| `predire.py` | Script demandé : `python predire.py photo.jpg` |
| `app.py` | Page web Gradio (bonus) |
| `notebooks/entrainement.ipynb` | Préparation des données, comparaison des modèles, entraînement final, évaluation (Google Colab, GPU) |
| `modele/billets.keras` | Modèle entraîné |
| `modele/config.json` | Réglages lus par `predire.py` : classes, taille d'image, seuil, recadrage |
| `data/images/` | Mes 260 photos, rangées par valeur |
| `data/metadata.csv` | Une ligne par photo : fichier, valeur, billet physique, numéro de série |
| `docs/RESULTATS.md` | Résultats et erreurs expliquées |

## La démarche en bref

1. **Photos** : 260 photos de 24 billets physiques, prises au téléphone, recto et verso, sur des fonds, des distances et des lumières différentes, billets neufs ou usés, à plat, pliés ou tenus en main.
2. **Séparation par billet physique** grâce au numéro de série : 14 billets pour l'entraînement, 5 pour la validation, 5 pour le test (un billet par valeur, environ 10 photos). Un billet n'est jamais dans deux ensembles, pour éviter une fuite de données. Le test n'a servi qu'à mesurer, jamais à choisir.
3. **Comparaison de 3 modèles** sur la validation, avec 3 graines chacun : un CNN construit de zéro, MobileNetV2 pré-entraîné (base gelée) et MobileNetV2 avec fine-tuning.
4. **Amélioration** du meilleur modèle, toujours mesurée sur la validation : recadrage au centre de la photo et augmentation des couleurs plus douce.
5. **Changement de modèle pré-entraîné** : EfficientNetB0 à la place de MobileNetV2, comparé sur la validation.
6. **Choix du seuil de confiance** sur la validation.
7. **Évaluation finale** sur le test : taux de bonnes réponses, matrice de confusion, erreurs expliquées.

## Choix techniques

- **Transfer learning, base gelée.** Avec seulement 14 billets d'entraînement, un CNN construit de zéro n'apprend presque rien (21 % sur la validation, à peine mieux que le hasard). Un modèle pré-entraîné sur ImageNet sait déjà reconnaître des formes, des textures et des couleurs. Je garde cette partie gelée et j'entraîne seulement la dernière couche. Le fine-tuning fait moins bien : avec si peu de données, modifier plus de poids favorise le surapprentissage.
- **EfficientNetB0 plutôt que MobileNetV2.** À recette égale, EfficientNetB0 passe de 0,62 à 0,81 de F1 macro sur la validation. Il est plus récent, extrait de meilleures caractéristiques, et reste léger (environ 4 millions de poids).
- **Recadrage des 80 % du centre de la photo.** Le billet est en général au centre, le décor sur les bords. Le modèle regarde ainsi davantage le billet. Le même recadrage est appliqué dans `predire.py`.
- **Augmentation de données** : rotation jusqu'à 180°, zoom, décalage, luminosité et contraste légers (±10 %, pour garder les couleurs qui distinguent les billets). Pas de miroir, car un billet vu en miroir n'existe pas.
- **Classes équilibrées** avec `class_weight`, car il y a plus de photos de 500 que de 5 000.
- **Seuil de confiance 0,5**, choisi sur la validation : le modèle répond pour 75 % des photos de validation, dont 90 % justes.

## Limites

- **Peu de billets physiques** (4 à 6 par valeur) : c'est la principale limite. Le score de test repose sur 1 billet par valeur et a une grande incertitude.
- **Billets très usés, pliés ou pris de loin** : ce sont les principales causes d'erreur (500 pris pour 1 000, 10 000 pour 5 000).
- **Nouveaux billets sous une lumière inhabituelle** : sur 8 photos de deux billets absents du jeu de données, en lumière jaune, le modèle répond juste 2 fois, se trompe 1 fois et demande de reprendre la photo 5 fois.
- **Pas de vraies photos en faible lumière** : la variation de lumière est seulement simulée par l'augmentation.
- **Mêmes fonds** dans tous les ensembles : le modèle pourrait en partie s'appuyer sur le décor.
- Le modèle reconnaît la valeur mais **ne détecte pas les faux billets**, et il attend **un seul billet par photo**.

**Avec plus de temps :** photographier beaucoup plus de billets différents, ajouter de vraies photos en faible lumière, puis réessayer le fine-tuning, qui devrait mieux marcher avec plus de données.
