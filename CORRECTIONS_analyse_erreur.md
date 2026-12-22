# Corrections à l'analyse d'erreur (rapport du 21 déc.)

Chiffres recalculés avec `python src/check_report.py`, à partir des prédictions déjà enregistrées.
Aucun réentraînement ; le jeu de test n'a pas été noté.

## À corriger

1. **Fusion tardive : déjà faite** (document « Modèle D », 6 déc.). Moyenne des probabilités AIA CNN et
   HMI ResNet-18 : TSS **0,633**, le meilleur résultat du projet. Ce n'est plus une étape ouverte.
2. **Seuil.** Avec le seuil choisi sur les quatre autres plis, la moyenne fait **0,604** au lieu de 0,633.
3. **Intensité et pli.** Pour rho = 0,975 sur 5 points, le p exact bilatéral est **0,033**, pas 0,12.
   Cinq points restent peu. Au niveau des échantillons (501 positifs, 121 régions), les éruptions détectées
   sont : M1 à M2 79 %, M2 à M5 86 %, M5 et plus 92 %. Écart « plus fortes moins faibles (< M2) » :
   +9,8 points, intervalle 95 % par rééchantillonnage des régions [+3,1 ; +17,1].
4. **Grad-CAM : à terminer.** La galerie montre 4 réussites et 4 cas calmes, choisis avec les probabilités
   les plus extrêmes, avec le modèle B sur un pli. Le plan demandait aussi les fausses alarmes et les ratés.
   La phrase « le modèle a appris la bonne physique » n'est pas établie pour l'instant.
   Script : `src/gradcam_gallery.py` (à lancer sur Kaggle).
5. **« Le problème n'est pas le volume / l'architecture ».** Toutes les images n'ont pas été utilisées :
   les modèles ne lisent que le dernier des 4 pas de temps et 2 canaux AIA. Expériences : `src/train_v2.py`.

## À vérifier avec Amal

- **Modèle A** : `src/hmi_cnn.py` gardait par défaut la meilleure époque sur la validation, contrairement à
  `train.py`. Le défaut est maintenant `last`. Si le 0,61 a été obtenu avec l'ancien défaut, il est optimiste
  et doit être recalculé.
- **Fichiers absents du dépôt** : `results/preds/hmi_cnn_fold1..4_validation.csv` et
  `results/preds/both_cnn_fold0..4_validation.csv`.

## Reste ouvert

- La démo utilise le modèle B (0,564), pas la moyenne (0,633). La changer demande les poids AIA et trois
  images en entrée au lieu d'une ; mieux vaut attendre le résultat des expériences v2.
