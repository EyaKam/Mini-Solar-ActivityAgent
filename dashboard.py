"""
Tableau de bord — Analyse d'erreur de l'agent solaire (etape 6)

Lancement, depuis la racine du depot Mini-Solar-ActivityAgent :

    pip install streamlit plotly pandas
    streamlit run dashboard.py

Ne lit que results/results.csv et results/splits.csv : deux petits fichiers.
Aucun poids, aucune image du dataset n'est necessaire.
"""
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# --- Palette validee (contrastes et daltonisme verifies) ---
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
TEXTE = "#191919"
TEXTE_2 = "#666666"
GRILLE = "#e8e8e8"

st.set_page_config(page_title="Agent solaire — analyse d'erreur", layout="wide")

MISE_EN_FORME = dict(
    plot_bgcolor="white",
    paper_bgcolor="white",
    font=dict(color=TEXTE, size=13),
    margin=dict(l=10, r=10, t=50, b=10),
    hovermode="closest",
)


@st.cache_data
def charger():
    res = pd.read_csv("results/results.csv")
    res["base"] = res["model"].str.replace(r"_fold\d+$", "", regex=True)
    res["fold"] = res["model"].str.extract(r"fold(\d+)$").astype("Int64")
    splits = None
    if Path("results/splits.csv").exists():
        splits = pd.read_csv("results/splits.csv")
    return res, splits


NOMS = {
    "hmi_cnn": "A — CNN HMI",
    "hmi_cnn_resnet18": "B — ResNet-18 HMI",
    "both_cnn": "C — fusion précoce",
    "aia_cnn": "CNN AIA",
    "aia_cnn_resnet18": "ResNet-18 AIA",
}

try:
    res, splits = charger()
except FileNotFoundError:
    st.error("results/results.csv introuvable. Lance ce tableau de bord "
             "depuis la racine du dépôt Mini-Solar-ActivityAgent.")
    st.stop()

plis = res[res["fold"].notna()].copy()
complets = plis.groupby("base").filter(lambda g: len(g) == 5)

st.sidebar.title("Agent solaire")
st.sidebar.caption("Analyse d'erreur — atelier Computer Vision")
page = st.sidebar.radio(
    "Section",
    ["Synthèse", "1 · Seuil de décision", "2 · Fusion et architectures",
     "3 · Difficulté des plis", "4 · Grad-CAM", "5 · Démo — l'agent"],
)


# =====================================================================
if page == "Synthèse":
    st.title("Pourquoi les performances plafonnent à TSS ≈ 0.61")
    st.caption("Analyse de 30 entraînements — 5 modèles, 5 plis, deux modalités")

    moyennes = complets.groupby("base")["TSS"].mean().sort_values(ascending=False)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Meilleur modèle", NOMS.get(moyennes.index[0], moyennes.index[0]),
              f"TSS {moyennes.iloc[0]:.3f}")
    c2.metric("Baseline simple (pli 0)", "TSS 0.602",
              "au niveau des CNN", delta_color="off")
    c3.metric("Apport de la fusion précoce", "+0.001",
              "négligeable", delta_color="off")
    c4.metric("Écart entre plis", "0.167",
              "27× l'apport de la fusion", delta_color="inverse")

    st.markdown("### Les cinq découvertes")
    st.table(pd.DataFrame({
        "Découverte": [
            "Le seuil est déjà optimisé, mais varie d'un facteur 6 entre plis",
            "La fusion précoce apporte +0.001 de TSS sur le mono-modal",
            "La baseline simple atteint 0.602, au niveau des CNN",
            "Tous les modèles s'effondrent sur le pli 4",
            "Le Grad-CAM se fixe sur la ligne d'inversion de polarité",
        ],
        "Ce que ça implique": [
            "Pas de gain gratuit ; le TSS rapporté est optimiste",
            "Empiler HMI et AIA en canaux ne sert à rien en l'état",
            "Les CNN n'apportent pas de valeur mesurable ici",
            "Le problème est dans les données, pas l'architecture",
            "Le modèle a appris la bonne physique : pas de raccourci",
        ],
    }))
    st.info("Aucune de ces cinq découvertes ne met en cause l'architecture. "
            "La découverte 5 écarte explicitement cette piste ; les autres pointent "
            "vers les données et le protocole d'évaluation.")


# =====================================================================
elif page == "1 · Seuil de décision":
    st.title("Le seuil est déjà optimisé — mais instable")
    st.caption("Les TSS publiés sont mesurés au seuil optimal, pas à 0.5")

    fig = go.Figure()
    for i, (base, g) in enumerate(complets.groupby("base")):
        g = g.sort_values("fold")
        fig.add_trace(go.Scatter(
            x=g["fold"], y=g["threshold"], name=NOMS.get(base, base),
            mode="lines+markers+text",
            line=dict(width=2, color=SERIES[i % len(SERIES)]),
            marker=dict(size=9, color=SERIES[i % len(SERIES)],
                        line=dict(width=2, color="white")),
            text=[f"{v:.2f}" for v in g["threshold"]],
            textposition="top center",
            textfont=dict(size=10, color=TEXTE_2),
            hovertemplate="%{fullData.name}<br>pli %{x} · seuil %{y:.4f}<extra></extra>",
        ))
    fig.update_layout(title="Seuil optimal par pli", height=440, **MISE_EN_FORME)
    fig.update_xaxes(title="Pli", gridcolor=GRILLE, dtick=1)
    fig.update_yaxes(title="Seuil de décision", gridcolor=GRILLE, rangemode="tozero")
    st.plotly_chart(fig, use_container_width=True)

    etendue = complets.groupby("base")["threshold"].agg(["min", "max"])
    etendue["rapport"] = (etendue["max"] / etendue["min"]).round(1)
    etendue.index = [NOMS.get(i, i) for i in etendue.index]
    st.markdown("### Amplitude du seuil optimal")
    st.dataframe(etendue.rename(columns={"min": "minimum", "max": "maximum"}).round(4),
                 use_container_width=True)

    st.warning(
        "**Deux conséquences.** Le modèle n'est pas calibré : un seuil optimal qui bouge "
        "d'un facteur 6 selon le pli signifie que les probabilités de sortie ne sont pas "
        "comparables d'un entraînement à l'autre. Et le TSS rapporté est optimiste, car le "
        "seuil est choisi sur l'ensemble de validation puis évalué sur ce même ensemble."
    )


# =====================================================================
elif page == "2 · Fusion et architectures":
    st.title("La fusion précoce n'apporte rien")

    moyennes = complets.groupby("base")["TSS"].agg(["mean", "min", "max"]).sort_values("mean")
    noms = [NOMS.get(i, i) for i in moyennes.index]

    fig = go.Figure(go.Bar(
        x=moyennes["mean"], y=noms, orientation="h",
        marker=dict(color=SERIES[0], cornerradius=4),
        text=[f"{v:.3f}" for v in moyennes["mean"]],
        textposition="outside", textfont=dict(size=12, color=TEXTE),
        hovertemplate="%{y}<br>TSS moyen %{x:.3f}<extra></extra>",
    ))
    fig.add_vline(x=0.602, line=dict(color=TEXTE_2, width=2, dash="dash"),
                  annotation_text="baseline simple (0.602, pli 0)",
                  annotation_position="top")
    fig.update_layout(title="TSS moyen sur les 5 plis", height=400, **MISE_EN_FORME)
    fig.update_xaxes(title="TSS moyen", gridcolor=GRILLE, range=[0, 0.75])
    fig.update_yaxes(gridcolor=GRILLE)
    st.plotly_chart(fig, use_container_width=True)

    g1, g2 = st.columns(2)
    g1.error("**La fusion n'apporte rien.** 0.611 pour la fusion précoce contre 0.610 "
             "pour HMI seul : un écart de 0.001, soit du bruit face aux 0.195 d'écart "
             "entre plis d'un même modèle.")
    g2.error("**Le pré-entraînement nuit.** Les ResNet-18 ImageNet font moins bien que "
             "les petits CNN entraînés de zéro (0.564 contre 0.610 côté HMI). Le transfert "
             "depuis des photos naturelles n'aide pas sur des images solaires.")

    st.markdown("### Détail")
    tableau = moyennes.sort_values("mean", ascending=False).round(3)
    tableau.index = [NOMS.get(i, i) for i in tableau.index]
    st.dataframe(tableau.rename(columns={"mean": "TSS moyen", "min": "pire pli",
                                         "max": "meilleur pli"}),
                 use_container_width=True)


# =====================================================================
elif page == "3 · Difficulté des plis":
    st.title("Tous les modèles s'effondrent sur le pli 4")

    fig = go.Figure()
    for i, (base, g) in enumerate(complets.groupby("base")):
        g = g.sort_values("fold")
        fig.add_trace(go.Scatter(
            x=g["fold"], y=g["TSS"], name=NOMS.get(base, base),
            mode="lines+markers", line=dict(width=2, color=SERIES[i % len(SERIES)]),
            marker=dict(size=9, color=SERIES[i % len(SERIES)],
                        line=dict(width=2, color="white")),
            hovertemplate="%{fullData.name}<br>pli %{x} · TSS %{y:.3f}<extra></extra>",
        ))
    moy = complets.groupby("fold")["TSS"].mean()
    fig.add_trace(go.Scatter(
        x=moy.index, y=moy.values, name="moyenne",
        mode="lines+markers+text", line=dict(width=4, color=TEXTE),
        marker=dict(size=11, color=TEXTE, line=dict(width=2, color="white")),
        text=[f"{v:.3f}" for v in moy.values], textposition="bottom center",
        textfont=dict(size=11, color=TEXTE),
        hovertemplate="moyenne<br>pli %{x} · TSS %{y:.3f}<extra></extra>",
    ))
    fig.update_layout(title="TSS par pli — l'effondrement est commun à tous les modèles",
                      height=460, **MISE_EN_FORME)
    fig.update_xaxes(title="Pli", gridcolor=GRILLE, dtick=1)
    fig.update_yaxes(title="TSS", gridcolor=GRILLE)
    st.plotly_chart(fig, use_container_width=True)

    st.info("Quand *tous* les modèles échouent au même endroit — HMI comme AIA, "
            "de zéro comme pré-entraînés — la cause ne peut pas être l'architecture.")

    if splits is not None:
        st.markdown("### L'explication : l'intensité des éruptions")
        pos = splits[(splits.y == 1) & (splits.fold >= 0)]
        intensite = pos.groupby("fold")["peak_flux"].median()
        tss_pli = complets.groupby("fold")["TSS"].mean()
        joint = pd.DataFrame({"flux_median": intensite, "TSS": tss_pli}).dropna()

        fig2 = go.Figure(go.Scatter(
            x=joint["flux_median"] / 1e-5, y=joint["TSS"],
            mode="markers+text",
            marker=dict(size=16, color=SERIES[0], line=dict(width=2, color="white")),
            text=[f"pli {int(i)}" for i in joint.index],
            textposition="top center", textfont=dict(size=12, color=TEXTE),
            hovertemplate="pli %{text}<br>médiane M%{x:.1f} · TSS %{y:.3f}<extra></extra>",
        ))
        fig2.update_layout(
            title="Plus les éruptions d'un pli sont faibles, plus son TSS est bas",
            height=420, showlegend=False, **MISE_EN_FORME)
        fig2.update_xaxes(title="Intensité médiane des éruptions (classe M)", gridcolor=GRILLE)
        fig2.update_yaxes(title="TSS moyen du pli", gridcolor=GRILLE)
        st.plotly_chart(fig2, use_container_width=True)

        rho = joint["flux_median"].corr(joint["TSS"], method="spearman")
        st.success(
            f"**Corrélation de rang : {rho:+.3f}.** Le classement des plis par intensité "
            "médiane reproduit presque exactement leur classement par TSS. Le seuil de la "
            "tâche étant « classe M ou plus », une éruption M1.6 ressemble énormément à une "
            "C9 qui compte comme négative — et le pli 4 concentre ces cas limites."
        )
        st.caption("Réserve : cinq plis seulement, donc aucune significativité statistique. "
                   "Corrélation de rang frappante, pas une preuve.")

        st.markdown("### Composition des plis")
        compo = splits[splits.fold >= 0].groupby("fold").agg(
            echantillons=("id", "count"), regions=("ar", "nunique"), positifs=("y", "sum"))
        compo["taux_positifs"] = (compo.positifs / compo.echantillons * 100).round(2)
        compo["flux_median_M"] = (pos.groupby("fold")["peak_flux"].median() / 1e-5).round(1)
        compo["TSS_moyen"] = tss_pli.round(3)
        st.dataframe(compo, use_container_width=True)


# =====================================================================
elif page == "4 · Grad-CAM":
    st.title("Le modèle a appris la bonne physique")

    images = sorted(Path(".").glob("galerie_gradcam*.png")) + sorted(Path("captures").glob("*.png")) \
        if Path("captures").exists() else sorted(Path(".").glob("galerie_gradcam*.png"))

    if images:
        for img in images:
            st.image(str(img), use_container_width=True, caption=img.name)
    else:
        st.info("Aucune image trouvée. Dépose `galerie_gradcam.png` à côté de ce fichier, "
                "ou tes captures d'écran dans un dossier `captures/`.")

    st.markdown("""
Sur un cas positif réel (classe M, probabilité prédite 98.3 %), la carte Grad-CAM se
concentre **sur la frontière entre les deux polarités magnétiques** — la *ligne
d'inversion de polarité*, là où le champ est le plus cisaillé et où naissent
effectivement les éruptions.

**Ce que cela élimine.** L'hypothèse du raccourci appris. Un CNN qui plafonne exploite
souvent un artefact — bord du disque, fond, horodatage gravé. Ce n'est pas le cas ici.

**Ce que cela implique.** Le plafond ne vient pas d'un modèle qui aurait appris n'importe
quoi. Les trois autres pistes s'en trouvent renforcées : calibration instable, fragilité
du découpage en plis, et limite intrinsèque des données.
    """)

    st.warning("**Précaution de lecture.** Le Grad-CAM n'est interprétable que sur les "
               "prédictions positives. Sur un cas négatif confiant, la carte désigne la "
               "région « la moins négative », pas une zone de risque.")


# =====================================================================
elif page == "5 · Démo — l'agent":
    st.title("L'agent en fonctionnement")
    st.caption("Charge un magnétogramme HMI : l'agent prédit l'éruption et montre où il a regardé")

    @st.cache_resource
    def charger_agent(modele_choisi, pli_choisi):
        """Reutilise app.py : son pretraitement est valide (5/5 predictions reproduites).

        Mis en cache par Streamlit : le modele n'est charge qu'une fois, pas a chaque
        interaction (sans quoi chaque clic rechargerait 11 millions de parametres).
        """
        import importlib.util

        spec = importlib.util.spec_from_file_location("app", "app.py")
        app = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(app)
        app.MODELE = modele_choisi
        app.PLI = pli_choisi

        config = app.charger_config()
        norm_stats = app.charger_norm_stats()
        seuil, tss = app.lire_seuil_optimal()
        modele = app.construire_modele(config)
        return app, config, norm_stats, seuil, tss, modele

    # --- verification des prerequis, sans faire planter le reste du tableau de bord ---
    manque = []
    try:
        import torch  # noqa: F401
    except ImportError:
        manque.append("**PyTorch** — `pip install torch torchvision`")
    for f in ("app.py", "gradcam.py", "config.yaml"):
        if not Path(f).exists():
            manque.append(f"`{f}` — à récupérer depuis le dépôt")

    if manque:
        st.warning("Cette page a besoin de quelques éléments avant de fonctionner :")
        for m in manque:
            st.markdown(f"- {m}")
        st.caption("Les autres pages du tableau de bord fonctionnent sans cela.")
        st.stop()

    # On ne propose que les modeles et plis dont le poids est reellement present :
    # un menu qui offre un choix impossible produit une erreur a chaque essai.
    import re

    PREFIXES = {"A": "hmi_cnn", "B": "hmi_cnn_resnet18"}
    poids_presents = {}
    for p in Path("weights").glob("*.pt") if Path("weights").is_dir() else []:
        m = re.fullmatch(r"(.+)_fold(\d+)", p.stem)
        if not m:
            continue
        for cle, prefixe in PREFIXES.items():
            if m.group(1) == prefixe:
                poids_presents.setdefault(cle, []).append(int(m.group(2)))

    if not poids_presents:
        st.error("Aucun poids trouvé dans `weights/`. Place au moins un fichier "
                 "`hmi_cnn_fold*.pt` ou `hmi_cnn_resnet18_fold*.pt` pour utiliser la démo.")
        st.stop()

    ETIQUETTES = {"A": "A — petit CNN (meilleur, TSS moyen 0.610)",
                  "B": "B — ResNet-18 (TSS moyen 0.564)"}
    c1, c2 = st.columns([1, 1])
    choix_modele = c1.selectbox("Modèle", sorted(poids_presents),
                                format_func=lambda k: ETIQUETTES[k])
    plis_dispo = sorted(poids_presents[choix_modele])
    choix_pli = c2.selectbox("Pli", plis_dispo,
                             format_func=lambda p: f"pli {p}")

    try:
        app, config, norm_stats, seuil, tss, modele = charger_agent(choix_modele, choix_pli)
    except SystemExit:
        st.error(f"Poids introuvable pour le modèle {choix_modele}, pli {choix_pli}. "
                 "Place le fichier `.pt` correspondant dans `weights/`.")
        st.stop()
    except Exception as e:
        st.error(f"Chargement impossible : {e}")
        st.stop()

    st.caption(f"Modèle chargé : `{app.nom_modele_complet()}` · "
               f"seuil {seuil:.4f}" + (f" · TSS {tss:.3f}" if tss else ""))

    # --- source de l'image : exemples locaux ou fichier televerse ---
    exemples = sorted(Path("exemples").glob("*.jpg")) if Path("exemples").is_dir() else []
    source = None

    if exemples:
        g1, g2 = st.columns([2, 1])
        choix = g1.selectbox("Exemple du jeu de validation",
                             ["— choisir —"] + [p.name for p in exemples])
        if choix != "— choisir —":
            source = Path("exemples") / choix
        g2.caption("Les noms indiquent la vérité terrain : `eruption_` ou `calme_`")

    fichier = st.file_uploader("…ou charge ton propre magnétogramme",
                               type=["jpg", "jpeg", "png"])

    import numpy as np

    image = None
    if fichier is not None:
        import cv2
        donnees = np.frombuffer(fichier.read(), np.uint8)
        image = cv2.imdecode(donnees, cv2.IMREAD_GRAYSCALE)
    elif source is not None:
        image = app.lire_image(source)

    if image is None:
        st.info("Choisis un exemple ou charge une image pour lancer la prédiction.")
        st.stop()

    import torch
    from gradcam import GradCAM, superposer

    x = app.pretraiter(image, norm_stats, config)
    try:
        with GradCAM(modele) as cam:
            carte, proba = cam(x)
        visuel = superposer(image, carte)
    except Exception as e:
        with torch.no_grad():
            proba = torch.sigmoid(modele(x).reshape(-1)[0]).item()
        visuel = None
        st.caption(f"Grad-CAM indisponible sur cette image : {e}")

    i1, i2 = st.columns(2)
    i1.image(image, caption="Magnétogramme HMI", use_container_width=True, clamp=True)
    if visuel is not None:
        i2.image(visuel, caption="Grad-CAM — où le modèle a regardé",
                 use_container_width=True)

    positif = proba >= seuil
    r1, r2 = st.columns([1, 2])
    r1.metric("Probabilité d'éruption", f"{proba:.1%}", f"seuil {seuil:.3f}",
              delta_color="off")
    if positif:
        r2.error(f"**ÉRUPTION PROBABLE** — classe M ou plus, sous 24 h")
    else:
        r2.success(f"**Pas d'éruption probable** sous 24 h")

    if source is not None:
        verite = source.name.startswith(("eruption", "RATE"))
        if verite == positif:
            st.success("Prédiction **correcte** au regard de la vérité terrain.")
        else:
            st.warning("Prédiction **erronée** — c'est un cas d'échec, utile pour l'analyse.")

    st.caption(
        f"À ce seuil, environ 4 alertes sur 5 sont fausses (précision ≈ 0.20). "
        f"Le modèle privilégie le rappel : il rate peu d'éruptions mais en annonce "
        f"beaucoup qui n'arrivent pas. Voir la section « Seuil de décision »."
    )


st.sidebar.markdown("---")
st.sidebar.caption("Données : results/results.csv et results/splits.csv")
