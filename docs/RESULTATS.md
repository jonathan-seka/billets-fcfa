# Résultats

## Version 2 : détection puis classification

Après la soutenance, j'ai appliqué la remarque du jury : **détecter d'abord le billet**, puis reconnaître sa valeur.

### Étape 1 : le détecteur (YOLOv8n)

- **Annotation** : un rectangle autour du billet sur chacune des 260 photos ([`entrainement_v2/boites_billets.csv`](../entrainement_v2/boites_billets.csv)). Les boîtes ont d'abord été proposées automatiquement (GrabCut : 39 retenues, FastSAM : 131, FastSAM guidé par le classifieur v1 : 20), puis vérifiées une par une ; **70 ont été retracées à la main**.
- **Entraînement** : YOLOv8n pré-entraîné sur COCO, 40 époques, mêmes billets en train / validation / test que la v1.

| Ensemble | mAP50 | mAP50-95 | Précision | Rappel |
|---|---|---|---|---|
| Validation | 0,98 | 0,69 | 0,98 | 0,93 |
| **Test** | **0,98** | **0,72** | **0,98** | **0,92** |

Sur le test, 47 billets sur 51 sont trouvés. Les 4 manqués sont des billets tout petits, pris de très loin (sur une chaise, un ordinateur, tenus en main au milieu de la pièce).

### Étape 2 : comparaison honnête v1 / v2

Pour savoir ce qu'apporte vraiment la détection, j'ai réentraîné les deux versions avec **exactement la même recette** (EfficientNetB0 gelé, mêmes augmentations, même couche de décision, 3 graines). Seule l'entrée change : la photo entière (v1) ou le billet découpé par le détecteur (v2). Chiffres produits par [`entrainement_v2/2_entrainer_classifieur.py`](../entrainement_v2/2_entrainer_classifieur.py) ([détail](../entrainement_v2/comparaison_v1_v2.csv)).

| 3 graines, moyenne ± écart-type | v1 photo entière | v2 détection + classification |
|---|---|---|
| F1 macro, validation | 0,846 ± 0,021 | **0,868 ± 0,010** |
| Bonnes réponses, test (sans seuil) | 93,5 % | 93,5 % |
| Photos qui reçoivent une réponse, test | 97 % | 89 % |
| Réponses justes parmi elles, test | 94,6 % | **97,1 %** |

**Lecture honnête :**
- **Sans seuil, jeu égal** sur le test : les photos du test ressemblent à celles de l'entraînement (mêmes fonds, mêmes lumières).
- **La v2 se trompe moins quand elle répond** (97 % contre 95 %), mais répond un peu moins souvent : quand le billet est trop petit pour être trouvé, elle demande une nouvelle photo au lieu de deviner.
- Cette recette fait mieux que celle du notebook v1 (88,2 % au test) : une partie du gain vient de là, pas seulement de la détection.

### Modèle final v2 (dans `modele/`), mesuré avec `predire.py`

| Test, 51 photos | v1 (entretien) | **v2** |
|---|---|---|
| Bonnes réponses sans seuil | 88,2 % | 88,2 % |
| Photos qui reçoivent une réponse | 84 % | **88 %** |
| Réponses justes parmi elles | 86 % (37 / 43) | **98 % (44 / 45)** |
| Réponses fausses données | 6 | **1** |

Détail des 7 photos sans bonne réponse :

| Photo | Réponse de la v2 | Cause |
|---|---|---|
| [10000_D_08](../data/images/10000/10000_D_08.jpg) | 5 000 F (72 %), **seule erreur** | Billet plié en quatre : on voit surtout le verso, sans le chiffre |
| [10000_D_05](../data/images/10000/10000_D_05.jpg), [10000_D_08b](../data/images/10000/10000_D_08b.jpg) | Reprends la photo | Billet tenu de loin ou plié : confiance sous 50 % |
| [1000_E_09](../data/images/1000/1000_E_09.jpg), [2000_E_08](../data/images/2000/2000_E_08.jpg), [2000_E_09](../data/images/2000/2000_E_09.jpg), [10000_D_09](../data/images/10000/10000_D_09.jpg) | Aucun billet trouvé | Billet minuscule dans la photo (sur un ordinateur, une chaise, au sol) |

### Nouveaux billets (8 photos, lumière jaune, `data/terrain/`)

| | v1 (entretien) | **v2** |
|---|---|---|
| Réponses justes | 2 / 8 | **8 / 8** |
| Réponses fausses | 1 / 8 | **0 / 8** |
| « Reprends la photo » | 5 / 8 | 0 / 8 |

C'est le résultat le plus important : sur des billets que le modèle n'a jamais vus, dans une lumière inhabituelle, **retirer le décor change tout**. À confirmer sur plus de photos (8 seulement, 2 billets).

![Exemples de la v2](exemples_v2.jpg)

---

## Version 1 (soutenance)


Tous les chiffres viennent du notebook [`notebooks/entrainement.ipynb`](../notebooks/entrainement.ipynb).

**En résumé :** le modèle final (EfficientNetB0 pré-entraîné, base gelée) reconnaît **88,2 %** des photos de test (45 / 51), prises sur des billets jamais vus pendant l'entraînement.

## Les données

260 photos de 24 billets physiques. La séparation est faite **par billet** (numéro de série) : toutes les photos d'un billet sont dans le même ensemble.

| Valeur | Billets physiques | Photos d'entraînement | Photos de validation | Photos de test |
|---|---|---|---|---|
| 500 | 6 | 50 | 10 | 10 |
| 1 000 | 5 | 31 | 10 | 10 |
| 2 000 | 5 | 30 | 10 | 10 |
| 5 000 | 4 | 20 | 11 | 9 |
| 10 000 | 4 | 25 | 12 | 12 |
| **Total** | **24** | **156** | **53** | **51** |

La validation et le test contiennent chacun **un billet par valeur**, jamais vu pendant l'entraînement. **Tous les choix** (approche, améliorations, modèle de base, seuil) ont été faits sur la validation.

## Démarche : trois étapes, mesurées sur la validation (3 graines)

### 1. Comparaison de trois approches

| Approche | Accuracy | F1 macro |
|---|---|---|
| CNN construit de zéro | 0,208 ± 0,033 | 0,123 ± 0,039 |
| MobileNetV2, fine-tuning | 0,497 ± 0,011 | 0,433 ± 0,020 |
| **MobileNetV2, base gelée** | **0,541 ± 0,011** | **0,489 ± 0,011** |

Le CNN de zéro a trop de poids à apprendre (1,2 million) pour 14 billets. Le transfer learning avec la base gelée gagne : il n'apprend que la dernière couche. Le fine-tuning, qui modifie plus de poids, apprend davantage par cœur.

### 2. Deux améliorations de la préparation des photos

| Version (MobileNetV2 gelé) | Accuracy | F1 macro |
|---|---|---|
| Référence | 0,541 ± 0,011 | 0,489 ± 0,011 |
| Couleurs douces (luminosité et contraste ±10 % au lieu de ±30 %) | 0,459 ± 0,061 | 0,433 ± 0,060 |
| Recadrage (80 % du centre de la photo) | 0,579 ± 0,022 | 0,578 ± 0,026 |
| **Les deux** | **0,610 ± 0,029** | **0,619 ± 0,029** |

Le recadrage enlève une partie du décor. Une fois le décor réduit, des couleurs moins modifiées aident à distinguer les billets.

### 3. Un meilleur modèle pré-entraîné

Des photos de nouveaux billets, prises sous une lumière d'intérieur jaune, étaient presque toutes mal reconnues par MobileNetV2. J'ai essayé **EfficientNetB0**, un modèle pré-entraîné sur ImageNet plus récent et de taille comparable, avec la même recette (base gelée, recadrage, couleurs douces).

| Modèle de base | Accuracy | F1 macro |
|---|---|---|
| MobileNetV2 | 0,610 ± 0,029 | 0,619 ± 0,029 |
| **EfficientNetB0** | **0,818 ± 0,029** | **0,809 ± 0,030** |

+19 points de F1, bien au-delà de l'écart-type : c'est le plus grand gain du projet.

## Seuil de confiance

Choisi sur la validation, avec un modèle EfficientNetB0 entraîné sans la validation.

| Seuil | Photos avec réponse | Réponses justes |
|---|---|---|
| 0 | 100 % | 85 % |
| 0,4 | 91 % | 88 % |
| **0,5** | **75 %** | **90 %** |
| 0,6 | 43 % | 96 % |
| 0,7 | 26 % | 93 % |
| 0,8 | 6 % | 100 % |

**Seuil choisi : 0,5.** Au-dessus, le modèle demanderait de reprendre plus d'une photo sur deux.

## Résultat final sur le test

Modèle final : EfficientNetB0 gelé + recadrage + couleurs douces, entraîné sur entraînement + validation (19 billets).

- **Taux de bonnes réponses : 88,2 % (45 / 51 photos)**, F1 macro 0,88
- **Avec le seuil 0,5 :** réponse donnée pour 84 % des photos, dont **86 % justes**. Pour les autres, le programme répond « Reprends la photo ».

![Matrice de confusion](matrice_confusion_test.png)

| Valeur | Bien reconnues | Confusions |
|---|---|---|
| 500 | 7 / 10 | 3 prises pour des 1 000 |
| 1 000 | 9 / 10 | 1 prise pour un 2 000 |
| 2 000 | 10 / 10 | |
| 5 000 | 9 / 9 | |
| 10 000 | 10 / 12 | 2 prises pour des 5 000 |

**Évolution sur le même test :** 66,7 % (MobileNetV2 gelé) → 74,5 % (+ recadrage et couleurs douces) → **88,2 % (EfficientNetB0)**. Le test a servi à mesurer chaque version, mais aucun choix n'a été fait en le regardant.

## 3 erreurs expliquées

Les 6 erreurs du test ont toutes une confiance faible (51 à 69 %).

| Photo | Vrai billet | Prédiction | Cause probable |
|---|---|---|---|
| [500_E_08](../data/images/500/500_E_08.jpg) | 500 | 1 000 (69 %) | Billet **plié en quatre** : on ne voit qu'un coin, sans le motif principal. Le modèle a peu d'indices, et la couleur orangée d'un 500 usé ressemble à celle d'un 1 000. |
| [500_E_09](../data/images/500/500_E_09.jpg) | 500 | 1 000 (54 %) | Billet **pris de très loin** : il occupe une toute petite partie de la photo (chaise, cahier rouge, pieds). Même recadrée, l'image contient surtout du décor. |
| [10000_D_04](../data/images/10000/10000_D_04.jpg) | 10 000 | 5 000 (51 %) | Billet posé sur un **pagne à grosses fleurs très colorées**, qui perturbe les couleurs. La confiance est juste au-dessus du seuil : le modèle hésitait. |

Les autres erreurs suivent les mêmes causes : 1000_E_09 et 10000_D_05 sont aussi pris de loin (billet sur un ordinateur, billet tenu en main au milieu d'une pièce).

## Test sur de nouveaux billets

J'ai aussi photographié deux billets absents du jeu de données (un 500 et un 2 000), sous une lumière d'intérieur jaune (8 photos) :

| | MobileNetV2 | EfficientNetB0 |
|---|---|---|
| Réponses justes | 0 / 8 | 2 / 8 |
| Réponses fausses | 6 / 8 | 1 / 8 |
| « Reprends la photo » | 2 / 8 | 5 / 8 |

EfficientNetB0 se trompe beaucoup moins : quand il hésite, il demande une nouvelle photo. Ce test montre aussi la limite principale du projet : avec seulement 4 à 6 billets par valeur, un billet nouveau sous une lumière inhabituelle reste difficile.

## Ce que j'en retiens

- **La quantité de billets différents compte plus que tout** : avec 14 billets d'entraînement, le transfer learning est indispensable.
- **Le choix du modèle pré-entraîné compte beaucoup** : EfficientNetB0 apporte +19 points de F1 sur la validation par rapport à MobileNetV2.
- **Séparer par billet physique** donne un score honnête, proche de ce qui arrive avec de nouveaux billets.
- **Le seuil de confiance** évite une partie des erreurs : quand le modèle hésite, il demande une nouvelle photo.
- **Le cadrage compte** : un billet qui remplit la photo est mieux reconnu.
