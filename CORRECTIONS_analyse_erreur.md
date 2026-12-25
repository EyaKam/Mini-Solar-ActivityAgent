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
5. **Pas de temps, intensité, canaux AIA : testés (22 déc., `src/train_v2.py`, 5 plis).** Les modèles
   précédents ne lisaient que le dernier des 4 pas de temps et 2 canaux AIA. TSS moyen (contrôle 0,619) :
   4 pas de temps 0,622 ; intensité en second objectif 0,620 ; canaux 171, 193, 211 en plus 0,605.
   Aucun n'atteint le gain de +0,03 fixé à l'avance. Une seule graine et une seule forme de chaque idée :
   cela ne prouve pas que ces informations sont inutiles. Le meilleur reste la moyenne à 0,633.

6. **Historique des éruptions (NOAA GOES) : gain modeste (22 déc., `src/flare_history.py`).** Ajouté à AIA + HMI,
   le TSS moyen passe de 0,633 à **0,664** (seuil des autres plis : 0,604 à 0,638 ; AUC 0,879 à 0,892).
   La règle de +0,03 est atteinte de justesse (+0,031), mieux sur 3 plis sur 5, intervalle 95 %
   [−0,017 ; +0,078] : à présenter comme prometteur, pas comme démontré. L'historique seul fait 0,601.
   La liste est incomplète (environ un tiers des éruptions M/X n'ont pas de numéro de région) et s'arrête fin
   juin 2017. Seules les éruptions terminées avant la dernière image sont utilisées.

7. **Même test avec une liste plus complète (NOAA + « SSW Latest Events » du HEK).** Régions connues : 94 % des
   éruptions M/X (contre 71 %). TSS **0,667** (seuil des autres plis 0,638 ; AUC 0,891), soit +0,034 sur 0,633,
   mieux sur les 5 plis ; intervalle 95 % [−0,017 ; +0,084]. NOAA seul : 0,664 ; HEK seul : 0,662. Le gain est
   stable d'une liste à l'autre, mais reste petit. Variables, plis et règle inchangés.

8. **CNN + GRU** (le même petit CNN lit chacune des 4 images, puis un GRU suit leur évolution) : TSS **0,646**
   (seuil des autres plis 0,618 ; AUC 0,885), contre 0,619 pour le témoin : +0,026, mieux sur les 5 plis, mais
   sous la règle de +0,03, donc non retenu. Avec l'historique des éruptions : 0,666 au lieu de 0,667.
9. **Mesures magnétiques** ajoutées au modèle avec historique : 0,656 au lieu de 0,667, non retenu.
10. **Essai combiné** (4 instants et 5 longueurs d'onde AIA à la fois, 24 déc.) : TSS **0,614** (seuil des autres
    plis 0,593), contre 0,619 pour le témoin : non retenu. Avec l'historique des éruptions : 0,658 au lieu de 0,667.

11. **Paramètres SHARP** (JSOC, champ magnétique complet, 25 déc., `src/sharp_features.py`) : 18 paramètres et leur
    évolution sur 24 h, trouvés pour 92 % des échantillons. Seuls : TSS 0,558. Images + SHARP : 0,652 (contre 0,633).
    Avec l'historique des éruptions : 0,658 au lieu de 0,667, non retenu.

## À vérifier avec Amal

- **Modèle A** : `src/hmi_cnn.py` gardait par défaut la meilleure époque sur la validation, contrairement à
  `train.py`. Le défaut est maintenant `last`. Si le 0,61 a été obtenu avec l'ancien défaut, il est optimiste
  et doit être recalculé.
- **Fichiers absents du dépôt** : `results/preds/hmi_cnn_fold1..4_validation.csv` et
  `results/preds/both_cnn_fold0..4_validation.csv`.

## Reste ouvert

- La démo utilise le modèle B (0,564), pas la moyenne (0,633). La changer demande les poids AIA et trois
  images en entrée au lieu d'une.
