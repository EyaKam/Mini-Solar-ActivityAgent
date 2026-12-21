import pandas as pd
import glob

# --- A. Où sont les labels ? ---
for nom in ["results/index.csv", "results/splits.csv"]:
    df = pd.read_csv(nom)
    print(f"\n=== {nom} ===")
    print("Colonnes :", list(df.columns))
    print("Lignes :", len(df))
    print(df.head(3))

# --- B. Quels modèles sont complets ? ---
print("\n=== Fichiers HMI disponibles ===")
for f in sorted(glob.glob("results/preds/hmi*_validation.csv")):
    print("  ", f)
print("\n=== Fichiers de fusion (both) ===")
for f in sorted(glob.glob("results/preds/*both*_validation.csv")):
    print("  ", f)

# --- C. Que dit le tableau de résultats ? ---
res = pd.read_csv("results/results.csv")
print("\n=== results.csv ===")
print(res.to_string())