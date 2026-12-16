# Résultats

Tous les chiffres viennent du notebook [`notebooks/entrainement.ipynb`](../notebooks/entrainement.ipynb).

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

La validation et le test contiennent chacun **un billet par valeur**, jamais vu pendant l'entraînement.

## Comparaison des modèles (validation, 3 graines)

| Approche | Accuracy | F1 macro |
|---|---|---|
| CNN construit de zéro | 0,208 ± 0,033 | 0,123 ± 0,039 |
| MobileNetV2, fine-tuning | 0,497 ± 0,011 | 0,433 ± 0,020 |
| **MobileNetV2, base gelée** | **0,541 ± 0,011** | **0,489 ± 0,011** |

**Modèle retenu : MobileNetV2, base gelée**, parce qu'il a le meilleur F1 macro sur la validation. Le CNN de zéro a trop de poids à apprendre pour 14 billets. Le fine-tuning modifie plus de poids et apprend davantage par cœur.

## Amélioration du modèle retenu (validation, 3 graines)

| Version | Accuracy | F1 macro |
|---|---|---|
| Référence (base gelée) | 0,541 ± 0,011 | 0,489 ± 0,011 |
| Couleurs douces (luminosité et contraste ±10 % au lieu de ±30 %) | 0,459 ± 0,061 | 0,433 ± 0,060 |
| Recadrage (80 % du centre de la photo) | 0,579 ± 0,022 | 0,578 ± 0,026 |
| **Les deux** | **0,610 ± 0,029** | **0,619 ± 0,029** |

**Version retenue : les deux**, avec un gain bien plus grand que l'écart-type. Le recadrage enlève une partie du décor. Une fois le décor réduit, des couleurs moins modifiées aident à distinguer les billets.

## Seuil de confiance

Le seuil est choisi sur la validation, avec un modèle entraîné sans la validation.

| Seuil | Photos avec réponse | Réponses justes |
|---|---|---|
| 0 | 100 % | 64 % |
| 0,4 | 89 % | 68 % |
| **0,5** | **68 %** | **75 %** |
| 0,6 | 53 % | 79 % |
| 0,7 | 36 % | 79 % |
| 0,8 | 19 % | 80 % |

**Seuil choisi : 0,5.** Au-dessus, on gagne peu en réponses justes mais on demande beaucoup plus souvent de reprendre la photo.

## Résultat final sur le test

Modèle final : base gelée + recadrage + couleurs douces, entraîné sur entraînement + validation (19 billets).

- **Taux de bonnes réponses : 74,5 % (38 / 51 photos)**, F1 macro 0,74
- **Avec le seuil 0,5 :** réponse donnée pour 76 % des photos, dont **79 % justes**. Pour les autres, le programme répond « Reprends la photo ».

![Matrice de confusion](matrice_confusion_test.png)

| Valeur | Bien reconnues | Principales confusions |
|---|---|---|
| 500 | 5 / 10 | billet très usé, pris pour 1 000, 2 000, 5 000 ou 10 000 |
| 1 000 | 9 / 10 | |
| 2 000 | 9 / 10 | |
| 5 000 | 5 / 9 | 4 prises pour des 10 000 |
| 10 000 | 10 / 12 | 2 prises pour des 5 000 |

**Note d'honnêteté :** le test a été évalué deux fois, une fois avec le premier modèle (66,7 %) et une fois avec le modèle amélioré (74,5 %). Le choix de l'amélioration a été fait **uniquement sur la validation**, jamais en regardant le test.

## 3 erreurs expliquées

| Photo | Vrai billet | Prédiction | Cause probable |
|---|---|---|---|
| [500_E_08](../data/images/500/500_E_08.jpg) | 500 | 1 000 (64 %) | Le billet est **plié en quatre** : on ne voit qu'un coin, sans le chiffre ni le motif principal. Le modèle n'a presque aucun indice et se trompe en étant assez confiant, donc le seuil ne l'arrête pas. |
| [500_E_01](../data/images/500/500_E_01.jpg) | 500 | 1 000 (61 %) | Billet **très usé et délavé** : ses couleurs orangées passées le rapprochent du billet de 1 000. Le modèle s'appuie beaucoup sur la couleur. |
| [500_E_04](../data/images/500/500_E_04.jpg) | 500 | 5 000 (36 %) | Photo **prise de très près** : le billet déborde du cadre, et le fond est un **pagne très coloré** (bleu, vert, jaune). Le modèle hésite, avec une confiance de 36 % sous le seuil : `predire.py` répond « Reprends la photo », ce qui est le bon comportement. |

Ces trois erreurs portent sur **le même billet de 500, très abîmé**. Avec un seul billet par valeur dans le test, un billet difficile pèse lourd sur le score.

## Ce que j'en retiens

- **La quantité de billets différents compte plus que tout** : avec 14 billets, le transfer learning est indispensable.
- **Séparer par billet physique** donne un score honnête, proche de ce qui arrivera avec de nouveaux billets.
- **Le seuil de confiance** évite une partie des erreurs : quand le modèle hésite, il demande une nouvelle photo.
- **Le cadrage compte** : un billet qui remplit la photo est mieux reconnu.
