# Mini-Solar-ActivityAgent

Prédiction d'éruptions solaires (classe ≥ M dans les 24 h) à partir des images SDO :
**HMI** (magnétogramme, Personne 1 — Amal) et **AIA** (EUV 94 et 131 Å, Personne 2 — Eya).
Dataset : SDOBenchmark. Tous les réglages communs sont dans `config.yaml`.

## Protocole

- Validation croisée à **5 folds par région active** (`results/splits.csv`), graine 42.
- Fold 0 = validation officielle ; folds 1 à 4 = prédictions hors-pli pour la fusion.
- Métrique principale : **TSS**. Le seuil est choisi sur la validation par `eval.py`.
- Sélection d'epoch : `--select last` (dernière epoch, pas de choix sur la validation).
- **Jeu de test intouchable jusqu'à la semaine 5.**
- Les hyperparamètres sont choisis **séparément pour chaque modèle**, sur le TSS moyen des 5 folds,
  avec une règle de décision fixée avant de voir les résultats.

## Préparation des données (une seule fois)

```bash
python src/data/split.py          # -> results/splits.csv
python src/data/prepare_aia.py    # -> results/index.csv, results/norm_stats.json
```

## Commandes exactes de chaque modèle

> Les noms de fichiers ne contiennent pas les réglages : **la commande ci-dessous fait foi**.

| Modèle | Qui | Commande | TSS moyen (5 folds) |
|---|---|---|---|
| Baselines (régression logistique) | Eya | `python src/baseline.py` | fold 0 : HMI 0.37, AIA 0.58, both 0.60 |
| **A** — petit CNN HMI | Amal | `python src/hmi_cnn.py` | 0.61 |
| CNN AIA | Eya | `python src/train.py --input aia --all-folds` | 0.61 |
| CNN AIA — focal loss | Eya | `python src/train.py --input aia --imbalance focal` | fold 0 : 0.58 |
| CNN AIA — sur-échantillonnage | Eya | `python src/train.py --input aia --imbalance oversample` | fold 0 : 0.60 |
| Encodeur AIA — ResNet-18 | Eya | `python src/train.py --input aia --arch resnet18 --pretrained --all-folds` | 0.55 |
| **B** — encodeur HMI, ResNet-18 | Amal | `python src/train.py --input hmi --arch resnet18 --pretrained --all-folds --epochs 6 --lr 1e-4` | 0.56 |
| **C** — fusion précoce (HMI + AIA, 3 canaux) | Amal | `python src/train.py --input both --all-folds` | 0.61 |

Notation de chaque fold (k = 0 à 4) :
```bash
python src/eval.py --name <nom_du_modele>_fold<k> --val-fold <k>
```

Export des vecteurs encodeurs hors-pli (entrée du modèle D) :
```bash
python src/export_encoder.py --input aia --arch resnet18 --stem aia_cnn_resnet18   # Eya
python src/export_encoder.py --input hmi --arch resnet18 --stem hmi_cnn_resnet18   # Amal
```

## Choix des hyperparamètres (ResNet-18)

| Branche | 20 epochs, lr 1e-3 | 6 epochs, lr 1e-4 | Retenu |
|---|---|---|---|
| HMI (B) | 0.506 | **0.564** | 6 epochs, lr 1e-4 |
| AIA | **0.548** | 0.550 | 20 epochs, lr 1e-3 (pas de gain au-delà du bruit) |

Règle fixée à l'avance : changer de réglages seulement si le TSS moyen gagne environ 0.03,
car les intervalles de confiance à 95 % sur un fold sont larges (± 0.1 à 0.15).
Pour HMI, 20 epochs à lr 1e-3 surapprenaient (loss d'entraînement → 0.25, TSS de validation en baisse après l'epoch 5).

## Où sont les fichiers

| Quoi | Où |
|---|---|
| Code | `src/` |
| Prédictions de validation | `results/preds/<modele>_fold<k>_validation.csv` |
| Scores | `results/results.csv` (une ligne par modèle et par fold) |
| Vecteurs encodeurs | `results/encoders/*.npz` |
| Poids des modèles (`.pt`) | Drive partagé, dossier `models/` (trop lourds pour GitHub) |

## Reste à faire

- [x] Modèle A sur les folds 1 à 4
- [x] Modèle C — fusion précoce (HMI + AIA empilés en 3 canaux)
- [ ] Modèle D — fusion par attention entre les deux encodeurs (semaine 4)
- [ ] Évaluation sur le test, Grad-CAM, démo Gradio (semaines 5 et 6)
