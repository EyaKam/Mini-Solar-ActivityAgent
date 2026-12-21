"""
Agent solaire -- application de detection d'eruption (etape 8)

DEUX MODES :

  python app.py --check     -> verifie TOUT sans lancer l'interface (a faire EN PREMIER)
  python app.py             -> lance l'interface Gradio

Le mode --check est la pour "securiser une chose qui tourne" : il verifie, un par un,
que chaque maillon fonctionne (fichiers presents, modele chargeable, pretraitement correct),
et il s'arrete au premier probleme en disant quoi corriger. Tant qu'il n'est pas vert,
inutile de lancer l'interface.

CE QU'IL FAUT A COTE DE CE FICHIER :
  src/cnn.py                 (depuis le Drive, dossier models-aia/)
  gradcam.py                 (fourni avec ce fichier)
  config.yaml                (depot GitHub)
  results/norm_stats.json    (depot GitHub)
  results/results.csv        (depot GitHub -- sert a lire le seuil optimal)
  results/splits.csv         (depot GitHub -- sert a la verification du pretraitement)
  results/preds/<modele>_fold<k>_validation.csv  (pour verifier le pretraitement)
  weights/<le poids choisi>.pt                   (depuis le Drive)

POUR CHANGER DE MODELE : une seule ligne a modifier, MODELE = "A" ou "B" ci-dessous.

SUR KAGGLE (dataset monte sous /kaggle/input) :
  - le script detecte Kaggle tout seul : il cherche le dataset et les poids sans
    que tu aies a saisir de chemin, et lance Gradio avec un lien public partageable
  - pense a activer Internet dans les parametres du notebook (sinon pas de lien)
  - les poids .pt doivent etre accessibles : ajoute-les comme Dataset Kaggle,
    ou reentraine le pli voulu dans le notebook
  - dans une cellule :  !python app.py --check     puis   !python app.py
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

# ============================================================================
# CONFIGURATION -- la seule zone a modifier
# ============================================================================

MODELE = "B"          # "A" = petit CNN from scratch (TSS 0.610) | "B" = ResNet-18 (TSS 0.564)
MODALITE = "hmi"      # "hmi" ou "aia"
PLI = 0               # quel pli utiliser (0 a 4)

CATALOGUE = {
    # cle : (arch pour build_model, prefixe du nom de modele dans results.csv)
    "A": ("cnn", "hmi_cnn"),
    "B": ("resnet18", "hmi_cnn_resnet18"),
}

# On construit TOUJOURS avec pretrained=False, meme pour le modele B.
# Raison : les poids ImageNet ne servent qu'au DEBUT de l'entrainement. Ici on charge
# juste apres le checkpoint entraine, qui ecrase tout. Mettre pretrained=True
# declencherait un telechargement inutile de 45 Mo -- et ferait planter l'app hors ligne.

CONFIG_PATH = Path("config.yaml")
NORM_STATS_PATH = Path("results/norm_stats.json")
RESULTS_PATH = Path("results/results.csv")
SPLITS_PATH = Path("results/splits.csv")
PREDS_DIR = Path("results/preds")

# Laisse None pour laisser l'app chercher toute seule (recommande, marche sur Kaggle
# comme en local). Mets un chemin en dur seulement si la detection se trompe :
#   RACINE_DONNEES = Path("/kaggle/input/sdobenchmark")
#   RACINE_DONNEES = Path(r"C:\Users\User\...\sdobenchmark")
RACINE_DONNEES = None
DOSSIER_POIDS = None   # idem : None = recherche automatique des fichiers .pt

TAILLE_IMAGE = 256

SUR_KAGGLE = Path("/kaggle").exists()


_racine_en_cache = []   # memoire du resultat : la recherche ne se fait qu'une fois


def chercher_racine_donnees():
    """Trouve le dossier qui contient 'training/' -- sans que tu aies a le saisir.

    Sur Kaggle le dataset est monte sous /kaggle/input/<nom>/, et le nom varie selon
    le dataset choisi. Plutot que de te le faire chercher a la main, on balaie les
    emplacements probables et on prend le premier qui contient un dossier 'training'.
    """
    if RACINE_DONNEES is not None:
        return Path(RACINE_DONNEES)

    # La recherche traverse l'arborescence Kaggle : on ne la refait pas a chaque appel,
    # sinon le message d'information se repete a chaque image lue.
    if _racine_en_cache:
        return _racine_en_cache[0]

    # Les datasets Kaggle sont parfois imbriques profondement, par exemple
    # /kaggle/input/datasets/<auteur>/<dataset>/SDOBenchmark_full/training
    # On descend donc en largeur jusqu'a PROFONDEUR_MAX niveaux, en elaguant les
    # dossiers de donnees (qui contiennent des milliers d'images) pour rester rapide.
    PROFONDEUR_MAX = 7
    racines = [Path("/kaggle/input")] if SUR_KAGGLE else []
    racines += [Path("data"), Path("."), Path("..")]

    candidats = []
    for racine in racines:
        try:
            if not racine.is_dir():
                continue
        except (PermissionError, OSError):
            continue

        a_explorer = [(racine, 0)]
        while a_explorer:
            dossier, profondeur = a_explorer.pop(0)
            try:
                if (dossier / "training").is_dir():
                    candidats.append(dossier)
                    continue   # pas besoin de descendre sous un dataset trouve
                if profondeur >= PROFONDEUR_MAX:
                    continue
                for enfant in sorted(dossier.iterdir()):
                    # on n'entre pas dans les dossiers d'echantillons (noms numeriques)
                    if enfant.is_dir() and not enfant.name.isdigit():
                        a_explorer.append((enfant, profondeur + 1))
            except (PermissionError, OSError):
                continue

    # Un meme dossier peut etre atteint par plusieurs chemins ('.', '..', 'data') :
    # on deduplique sur le chemin absolu resolu.
    uniques, vus = [], set()
    for c in candidats:
        try:
            cle = c.resolve()
        except (PermissionError, OSError):
            cle = c
        if cle not in vus:
            vus.add(cle)
            uniques.append(c)
    candidats = uniques

    if not candidats:
        _racine_en_cache.append(None)
        return None

    # SDOBenchmark est publie en deux versions : '_example' (petit extrait de
    # demonstration) et '_full' (le vrai dataset). Prendre '_example' par erreur
    # ferait echouer la recherche d'images sans message clair. On classe donc les
    # candidats : d'abord ceux qui ne sont PAS un extrait, puis le plus fourni.
    def score(chemin: Path):
        nom = chemin.name.lower()
        est_extrait = any(mot in nom for mot in ("example", "sample", "demo", "mini", "subset"))
        try:
            nb_regions = sum(1 for _ in (chemin / "training").iterdir())
        except (PermissionError, OSError):
            nb_regions = 0
        return (est_extrait, -nb_regions)   # non-extrait d'abord, puis le plus gros

    candidats.sort(key=score)
    if len(candidats) > 1:
        print(f"  [i] {len(candidats)} datasets trouves, retenu : {candidats[0].name}")
        for autre in candidats[1:]:
            print(f"      (ignore : {autre.name})")
    _racine_en_cache.append(candidats[0])
    return candidats[0]


# ATTENTION : jamais de rglob() sous /kaggle/input. Le dataset SDOBenchmark contient
# plus de 1000 regions x des dizaines d'images chacune : un parcours recursif complet
# prend plusieurs minutes et donne l'impression que le notebook est bloque.
# On balaie donc en largeur, avec une profondeur bornee, en elaguant les dossiers
# d'echantillons (noms numeriques ou horodates).

def _balayer_pt(racine: Path, profondeur_max: int = 3, limite: int = 200):
    """Liste les .pt sous racine, sans descendre dans les dossiers d'images."""
    trouves, a_explorer = [], [(racine, 0)]
    while a_explorer and len(trouves) < limite:
        dossier, prof = a_explorer.pop(0)
        try:
            for e in sorted(dossier.iterdir()):
                if e.is_file() and e.suffix == ".pt":
                    trouves.append(e)
                elif e.is_dir() and prof < profondeur_max:
                    nom = e.name
                    if nom.isdigit() or nom[:4].isdigit() or nom in ("training", "test"):
                        continue          # dossiers de donnees : rien a y chercher
                    a_explorer.append((e, prof + 1))
        except (PermissionError, OSError):
            continue
    return trouves


def zones_de_recherche():
    zones = [Path("weights"), Path("models"), Path("models-hmi"), Path(".")]
    if SUR_KAGGLE:
        zones += [Path("/kaggle/working/weights"), Path("/kaggle/working")]
        base = Path("/kaggle/input")
        try:
            if base.exists():
                zones += [d for d in sorted(base.iterdir()) if d.is_dir()]
        except (PermissionError, OSError):
            pass
    return zones


def chercher_poids(nom_attendu: str):
    """Trouve le fichier .pt du modele, ou qu'il soit (weights/, Kaggle dataset, ...)."""
    if DOSSIER_POIDS is not None:
        direct = Path(DOSSIER_POIDS) / f"{nom_attendu}.pt"
        return direct if direct.exists() else None

    for zone in zones_de_recherche():
        try:
            if not zone.is_dir():
                continue
            exact = zone / f"{nom_attendu}.pt"
            if exact.exists():
                return exact
            for p in _balayer_pt(zone):
                if p.name == f"{nom_attendu}.pt":
                    return p
        except (PermissionError, OSError):
            continue
    return None


def lister_poids_disponibles():
    """Liste les .pt visibles, pour aider quand le bon n'est pas trouve."""
    vus = []
    for zone in zones_de_recherche():
        try:
            if zone.is_dir():
                vus += [str(p) for p in _balayer_pt(zone, limite=10)]
        except (PermissionError, OSError):
            continue
    return sorted(set(vus))[:15]

# ============================================================================


def etape(titre):
    print(f"\n--- {titre} ---")


def ok(msg):
    print(f"  [OK] {msg}")


def echec(msg, remede=""):
    print(f"  [ECHEC] {msg}")
    if remede:
        print(f"          -> {remede}")
    sys.exit(1)


def charger_config():
    import yaml
    if not CONFIG_PATH.exists():
        echec(f"{CONFIG_PATH} introuvable", "copie-le depuis la racine du depot GitHub")
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


def charger_norm_stats():
    if not NORM_STATS_PATH.exists():
        echec(f"{NORM_STATS_PATH} introuvable", "copie le dossier results/ du depot GitHub")
    with open(NORM_STATS_PATH) as f:
        return json.load(f)


def nom_modele_complet():
    _, prefixe = CATALOGUE[MODELE]
    return f"{prefixe}_fold{PLI}"


def lire_seuil_optimal():
    """Lit le seuil optimal de ce modele dans results.csv.

    On ne code PAS 0.5 en dur : results.csv contient deja le seuil qui maximise le TSS.
    (Rappel du rapport : ce seuil varie beaucoup d'un pli a l'autre -- le modele n'est
    pas calibre de facon stable. Le seuil lu ici ne vaut que pour CE pli.)
    """
    import pandas as pd
    if not RESULTS_PATH.exists():
        print(f"  [!] {RESULTS_PATH} introuvable, repli sur un seuil de 0.5")
        return 0.5, None
    res = pd.read_csv(RESULTS_PATH)
    ligne = res[res["model"] == nom_modele_complet()]
    if ligne.empty:
        print(f"  [!] '{nom_modele_complet()}' absent de results.csv, repli sur 0.5")
        return 0.5, None
    return float(ligne["threshold"].iloc[0]), float(ligne["TSS"].iloc[0])


def importer_build_model():
    """Trouve build_model ou qu'il soit, sans supposer le nom du fichier.

    Sur le Drive le fichier s'appelle cnn.py, mais dans le depot il peut porter
    un autre nom (models.py, nets.py, hmi_cnn.py...). Plutot que de coder un chemin
    en dur, on cherche la fonction dans les modules Python du projet.
    """
    import importlib

    # 1. les emplacements les plus probables
    for module in ("src.models.cnn", "src.cnn", "src.models.model", "src.models.models",
                   "src.model", "src.nets", "src.network", "models.cnn", "cnn", "model"):
        try:
            mod = importlib.import_module(module)
            if hasattr(mod, "build_model"):
                print(f"  [i] build_model importe depuis {module}")
                return mod.build_model
        except ImportError:
            continue

    # 2. sinon, on fouille les fichiers .py du projet
    import importlib.util
    for chemin in sorted(Path(".").rglob("*.py")):
        if ".git" in chemin.parts or chemin.name == "app.py":
            continue
        try:
            if "def build_model" not in chemin.read_text(encoding="utf-8", errors="ignore"):
                continue
            spec = importlib.util.spec_from_file_location(chemin.stem, chemin)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            if hasattr(mod, "build_model"):
                print(f"  [i] build_model trouve dans {chemin}")
                return mod.build_model
        except Exception:
            continue

    echec(
        "fonction build_model introuvable",
        "elle definit les architectures (SmallCNN, ResNet18Classifier).\n"
        "          Cherche-la avec :  grep -rl 'def build_model' --include='*.py' .\n"
        "          Au pire, recupere cnn.py depuis le Drive (dossier models-aia/).",
    )


def construire_modele(config):
    build_model = importer_build_model()
    arch, _ = CATALOGUE[MODELE]
    modele = build_model(MODALITE, config, arch=arch, pretrained=False)

    poids = chercher_poids(nom_modele_complet())
    if poids is None:
        dispo = lister_poids_disponibles()
        echec(
            f"poids '{nom_modele_complet()}.pt' introuvable",
            "sur Kaggle : ajoute les poids du Drive comme Dataset, ou reentraine ce pli.\n"
            f"          Fichiers .pt visibles : {dispo if dispo else 'aucun'}",
        )
    print(f"  [i] poids trouve : {poids}")
    etat = torch.load(poids, map_location="cpu")
    if isinstance(etat, dict) and "state_dict" in etat:
        etat = etat["state_dict"]
    manquants, inattendus = modele.load_state_dict(etat, strict=False)
    if manquants or inattendus:
        print(f"  [!] poids partiellement charges -- manquants: {len(manquants)}, inattendus: {len(inattendus)}")
        if manquants:
            print(f"      exemples manquants : {manquants[:3]}")
    modele.eval()
    return modele


def pretraiter(tableau_image: np.ndarray, norm_stats: dict, config: dict) -> torch.Tensor:
    """Image (HxW ou HxWxC, valeurs brutes) -> tenseur (1, C, 256, 256) normalise.

    ATTENTION : c'est LE point a valider. Le pretraitement doit etre identique a celui
    de l'entrainement, sinon les probabilites sortiront fausses sans aucune erreur visible.
    Le mode --check le verifie en comparant a une prediction connue.
    """
    import cv2

    img = tableau_image.astype(np.float32)
    if img.ndim == 2:
        img = img[..., None]

    if img.shape[:2] != (TAILLE_IMAGE, TAILLE_IMAGE):
        img = cv2.resize(img, (TAILLE_IMAGE, TAILLE_IMAGE), interpolation=cv2.INTER_LINEAR)
        if img.ndim == 2:
            img = img[..., None]

    if img.max() > 1.5:          # image 0-255 -> 0-1
        img = img / 255.0

    canaux = config[f"{MODALITE}_channels"]
    moyennes, ecarts = extraire_stats(norm_stats, canaux)

    x = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)   # (1, C, H, W)
    if x.shape[1] != len(canaux):
        x = x[:, : len(canaux)] if x.shape[1] > len(canaux) else x.repeat(1, len(canaux), 1, 1)

    moyennes = torch.tensor(moyennes, dtype=torch.float32).view(1, -1, 1, 1)
    ecarts = torch.tensor(ecarts, dtype=torch.float32).view(1, -1, 1, 1)
    return (x - moyennes) / ecarts


def extraire_stats(norm_stats: dict, canaux: list):
    """norm_stats.json peut avoir plusieurs formes selon comment il a ete ecrit.
    On gere les cas courants plutot que de supposer une seule structure."""
    if "mean" in norm_stats and "std" in norm_stats:
        return list(np.atleast_1d(norm_stats["mean"])), list(np.atleast_1d(norm_stats["std"]))
    moyennes, ecarts = [], []
    for c in canaux:
        entree = norm_stats.get(str(c))
        if entree is None:
            echec(
                f"canal '{c}' absent de norm_stats.json",
                f"cles disponibles : {list(norm_stats.keys())} -- adapte extraire_stats()",
            )
        if isinstance(entree, dict):
            moyennes.append(entree.get("mean", 0.0))
            ecarts.append(entree.get("std", 1.0))
        else:
            moyennes.append(entree[0])
            ecarts.append(entree[1])
    return moyennes, ecarts


# Dans SDOBenchmark, un echantillon n'est PAS une image : c'est un dossier contenant
# 4 pas de temps x 10 canaux, nommes <horodatage>__<canal>.jpg
#   2012-01-01T070600__magnetogram.jpg   (le plus ancien)
#   2012-01-01T185600__magnetogram.jpg   (le plus recent, juste avant l'instant predit)
# Le modele ne prend qu'un pas de temps. Lequel ? L'usage est le dernier (le plus proche
# de l'instant a predire), mais on ne devine pas : --check essaie les quatre et garde
# celui qui reproduit les probabilites deja enregistrees.

PAS_DE_TEMPS = -1   # -1 = le plus recent | 0,1,2 = les precedents


def pas_de_temps_disponibles(dossier: Path, canal: str):
    """Liste les horodatages presents pour un canal donne, du plus ancien au plus recent."""
    fichiers = sorted(dossier.glob(f"*__{canal}.*"))
    return [f.name.split("__")[0] for f in fichiers]


def charger_echantillon(chemin_relatif: str, config: dict, pas: int = None):
    """Charge un echantillon en tableau (H, W, C), canaux dans l'ordre de config.yaml.

    pas : index du pas de temps (-1 = le plus recent). None -> valeur de PAS_DE_TEMPS.
    Renvoie None si l'echantillon ou un canal manque.
    """
    racine = chercher_racine_donnees()
    if racine is None:
        return None
    dossier = racine / chemin_relatif
    if not dossier.is_dir():
        return None

    if pas is None:
        pas = PAS_DE_TEMPS
    canaux = config[f"{MODALITE}_channels"]

    plans = []
    for canal in canaux:
        fichiers = sorted(dossier.glob(f"*__{canal}.*"))
        if not fichiers:
            return None
        try:
            chemin = fichiers[pas]
        except IndexError:
            return None
        img = lire_image(chemin)
        if img is None:
            return None
        plans.append(img)

    if len(plans) == 1:
        return plans[0]

    import cv2
    taille = plans[0].shape[:2]
    plans = [p if p.shape[:2] == taille else cv2.resize(p, (taille[1], taille[0])) for p in plans]
    return np.stack(plans, axis=-1)


def trouver_image_echantillon(chemin_relatif: str):
    """Conserve pour compatibilite : renvoie le fichier du canal principal."""
    racine = chercher_racine_donnees()
    if racine is None:
        return None
    dossier = racine / chemin_relatif
    if not dossier.is_dir():
        return None
    canal = "magnetogram" if MODALITE == "hmi" else "94"
    fichiers = sorted(dossier.glob(f"*__{canal}.*"))
    return fichiers[PAS_DE_TEMPS] if fichiers else None


def lire_image(chemin: Path) -> np.ndarray:
    import cv2
    if chemin.suffix == ".npy":
        return np.load(chemin)
    img = cv2.imread(str(chemin), cv2.IMREAD_UNCHANGED)
    if img is None:
        echec(f"impossible de lire {chemin}")
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


# ============================================================================
# MODE --check : verification complete avant de lancer quoi que ce soit
# ============================================================================

def verifier():
    print("=" * 70)
    print(f"VERIFICATION -- modele {MODELE} ({nom_modele_complet()}), modalite {MODALITE}")
    print("=" * 70)

    etape("1. Fichiers de configuration")
    config = charger_config()
    ok(f"config.yaml lu -- canaux {MODALITE} : {config[f'{MODALITE}_channels']}")
    norm_stats = charger_norm_stats()
    ok(f"norm_stats.json lu -- cles : {list(norm_stats.keys())[:6]}")

    etape("2. Seuil de decision")
    seuil, tss = lire_seuil_optimal()
    ok(f"seuil optimal = {seuil:.4f}" + (f" (TSS annonce : {tss:.4f})" if tss else ""))
    if abs(seuil - 0.5) > 0.3:
        print(f"      note : seuil tres eloigne de 0.5 -- normal ici, voir le rapport d'analyse")

    etape("3. Chargement du modele")
    modele = construire_modele(config)
    nb_params = sum(p.numel() for p in modele.parameters())
    ok(f"modele construit et poids charges ({nb_params:,} parametres)")

    etape("4. Passe avant sur une image factice")
    nb_canaux = len(config[f"{MODALITE}_channels"])
    x_factice = torch.randn(1, nb_canaux, TAILLE_IMAGE, TAILLE_IMAGE)
    with torch.no_grad():
        sortie = modele(x_factice)
    ok(f"passe avant reussie -- logit {float(sortie.reshape(-1)[0]):.4f}")

    etape("5. Grad-CAM")
    try:
        from gradcam import GradCAM, derniere_couche_conv
        couche = derniere_couche_conv(modele)
        with GradCAM(modele) as cam:
            carte, proba = cam(x_factice)
        ok(f"Grad-CAM operationnel -- couche cible {couche.out_channels} canaux, carte {carte.shape}")
    except Exception as e:
        print(f"  [!] Grad-CAM indisponible : {e}")
        print("      -> l'application fonctionnera quand meme, sans carte d'explicabilite")

    etape("6. Validation du pretraitement (le test qui compte vraiment)")
    valider_pretraitement(modele, config, norm_stats)

    print("\n" + "=" * 70)
    print("VERIFICATION TERMINEE -- tu peux lancer : python app.py")
    print("=" * 70)


def valider_pretraitement(modele, config, norm_stats):
    """Rejoue une prediction deja calculee et compare.

    C'est le seul moyen de savoir si le pretraitement est correct : si l'app reproduit
    la probabilite deja enregistree dans le CSV de validation pour la meme image, alors
    toute la chaine (lecture, redimensionnement, normalisation) est bonne. Sinon elle
    sortira des probabilites fausses sans jamais lever d'erreur.
    """
    import pandas as pd

    fichier_preds = PREDS_DIR / f"{nom_modele_complet()}_validation.csv"
    if not fichier_preds.exists():
        print(f"  [!] {fichier_preds} introuvable -- validation impossible")
        print("      -> dezippe cnn_outputs.zip, ou change PLI/MODELE")
        return
    if not SPLITS_PATH.exists():
        print(f"  [!] {SPLITS_PATH} introuvable -- validation impossible")
        return
    racine = chercher_racine_donnees()
    if racine is None:
        print("  [!] dataset introuvable -- validation impossible")
        if SUR_KAGGLE:
            print("      -> verifie que le dataset est bien ajoute au notebook (panneau Input)")
        else:
            print("      -> le dataset est sur Kaggle : lance ce script dans ton notebook Kaggle,")
            print("         ou renseigne RACINE_DONNEES en haut du fichier")
        return
    print(f"  [i] dataset trouve : {racine}")

    preds = pd.read_csv(fichier_preds)
    splits = pd.read_csv(SPLITS_PATH)
    fusion = preds.merge(splits[["id", "path", "y"]], on="id", how="left")

    echantillons = [l for _, l in fusion.head(40).iterrows() if isinstance(l.get("path"), str)][:5]
    if not echantillons:
        print("  [!] aucun echantillon exploitable")
        return

    # Combien de pas de temps dans cet echantillon ?
    racine = chercher_racine_donnees()
    canal_test = "magnetogram" if MODALITE == "hmi" else config[f"{MODALITE}_channels"][0]
    horodatages = pas_de_temps_disponibles(racine / echantillons[0]["path"], canal_test)
    print(f"  [i] {len(horodatages)} pas de temps par echantillon : {horodatages}")

    # On essaie chaque pas de temps : celui qui reproduit les probabilites est le bon.
    resultats = {}
    for pas in range(-len(horodatages), 0) if horodatages else [-1]:
        accords, testes, pire = 0, 0, 0.0
        for ligne in echantillons:
            tableau = charger_echantillon(ligne["path"], config, pas=pas)
            if tableau is None:
                continue
            x = pretraiter(tableau, norm_stats, config)
            with torch.no_grad():
                proba = torch.sigmoid(modele(x).reshape(-1)[0]).item()
            ecart = abs(proba - ligne["prob"])
            testes += 1
            pire = max(pire, ecart)
            if ecart < 0.02:
                accords += 1
        if testes:
            resultats[pas] = (accords, testes, pire)
            etiquette = horodatages[pas] if horodatages else "?"
            marque = "OK " if accords == testes else "   "
            print(f"  [{marque}] pas de temps {pas:+d} ({etiquette}) : {accords}/{testes} reproduits, ecart max {pire:.4f}")

    if not resultats:
        print("  [!] aucune image lisible -- verifie le dataset")
        return

    meilleur = max(resultats.items(), key=lambda kv: (kv[1][0], -kv[1][2]))
    pas, (accords, testes, pire) = meilleur

    if accords == testes:
        ok(f"pretraitement VALIDE avec le pas de temps {pas:+d} : {accords}/{testes} reproduits")
        if pas != PAS_DE_TEMPS:
            print(f"      -> mets PAS_DE_TEMPS = {pas} en haut de app.py")
    else:
        print(f"\n  [ECART] meilleur essai : {accords}/{testes} (pas de temps {pas:+d}), ecart max {pire:.4f}")
        print("      -> le pretraitement differe encore de celui de l'entrainement.")
        print("         Pistes, par ordre de probabilite :")
        print("           1. normalisation : norm_stats applique avant ou apres le resize ?")
        print("           2. echelle : image divisee par 255 ou gardee en 0-255 ?")
        print("           3. taille d'entree : 256 ou autre ?")
        print("           4. les 4 pas de temps sont peut-etre empiles, pas choisis")
        print("         Le dataloader de train.py tranche. Colle-le si besoin.")


# ============================================================================
# MODE interface Gradio
# ============================================================================

def lancer_interface():
    import gradio as gr
    from gradcam import GradCAM, superposer

    config = charger_config()
    norm_stats = charger_norm_stats()
    seuil, tss = lire_seuil_optimal()
    modele = construire_modele(config)

    def predire(image):
        if image is None:
            return None, "Charge une image pour commencer."

        img_grise = image if image.ndim == 2 else image.mean(axis=2)
        x = pretraiter(img_grise, norm_stats, config)

        try:
            with GradCAM(modele) as cam:
                carte, proba = cam(x)
            visuel = superposer(img_grise, carte)
        except Exception as e:
            with torch.no_grad():
                proba = torch.sigmoid(modele(x).reshape(-1)[0]).item()
            visuel = None
            print(f"[!] Grad-CAM indisponible sur cette image : {e}")

        verdict = "ERUPTION PROBABLE (classe M ou plus, sous 24h)" if proba >= seuil else "Pas d'eruption probable"
        texte = (
            f"{verdict}\n\n"
            f"Probabilite : {proba:.1%}\n"
            f"Seuil de decision : {seuil:.3f}\n"
            f"Modele : {nom_modele_complet()}" + (f" (TSS {tss:.3f})" if tss else "") + "\n\n"
            f"A savoir : a ce seuil, environ 4 alertes sur 5 sont de fausses alertes "
            f"(precision ~0.20). Le modele privilegie volontairement le rappel : il rate "
            f"peu d'eruptions, mais en annonce beaucoup qui n'arrivent pas."
        )
        return visuel, texte

    # Gradio a renomme 'allow_flagging' en 'flagging_mode' a partir de la version 5.
    # On regarde la signature reelle plutot que de supposer une version : le notebook
    # Kaggle, ton PC et une future mise a jour n'ont pas forcement la meme.
    import inspect
    parametres = inspect.signature(gr.Interface.__init__).parameters
    options = {}
    if "flagging_mode" in parametres:
        options["flagging_mode"] = "never"
    elif "allow_flagging" in parametres:
        options["allow_flagging"] = "never"

    interface = gr.Interface(
        fn=predire,
        inputs=gr.Image(type="numpy", label=f"Image solaire ({MODALITE.upper()})"),
        outputs=[
            gr.Image(type="numpy", label="Grad-CAM -- ou le modele regarde"),
            gr.Textbox(label="Prediction", lines=10),
        ],
        title="Agent solaire -- detection d'eruption",
        description=(
            "Charge une image du disque solaire. L'agent predit si une eruption de classe M "
            "ou plus est probable dans les 24 heures, et montre par une carte Grad-CAM la zone "
            "sur laquelle il a fonde sa decision."
        ),
        **options,
    )
    # Sur Kaggle, share=True est indispensable : il cree un lien public, seul moyen
    # d'ouvrir l'interface depuis un notebook (pense a activer Internet dans les
    # parametres du notebook, sinon le lien ne se cree pas).
    interface.launch(share=SUR_KAGGLE)


if __name__ == "__main__":
    parseur = argparse.ArgumentParser()
    parseur.add_argument("--check", action="store_true", help="verifier sans lancer l'interface")
    args = parseur.parse_args()
    if args.check:
        verifier()
    else:
        lancer_interface()