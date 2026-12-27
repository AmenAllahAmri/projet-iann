import os
import tempfile
from datetime import datetime

import numpy as np
import pandas as pd
import gradio as gr
from fpdf import FPDF

# ---------- 1. Charger le modèle ----------
M = np.load("iann_model.npz")
W1, b1, W2, b2 = M["W1"], M["b1"], M["W2"], M["b2"]
dmin, dmax = np.ravel(M["data_min"]), np.ravel(M["data_max"])
names = [str(n) for n in M["feature_names"]]
moyennes = np.ravel(M["mean"])
ex_malin, ex_benin = np.ravel(M["ex_malin"]), np.ravel(M["ex_benin"])

MARGE = 0.05
borne_min = np.maximum(dmin - MARGE * (dmax - dmin), 0)
borne_max = dmax + MARGE * (dmax - dmin)

HISTORIQUE = "historique.csv"
COLONNES = ["date", "patient", "p_malin", "resultat"]
AVERTISSEMENT = "Outil d'aide au diagnostic : ne remplace pas l'avis d'un médecin."


# ---------- 2. Réseau de neurones ----------
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def predict_proba(x):
    xs = (x - dmin) / (dmax - dmin) * 2 - 1
    z = sigmoid(xs @ W1 + b1) @ W2 + b2
    e = np.exp(z - z.max())
    return e / e.sum()                      # [P(bénin), P(malin)]


def expliquer(x, n=5):
    """Effet de chaque mesure : variation de P(malin) par rapport à la valeur moyenne."""
    p = predict_proba(x)[1]
    effets = []
    for i in range(len(x)):
        x_ref = x.copy()
        x_ref[i] = moyennes[i]
        effets.append(p - predict_proba(x_ref)[1])
    ordre = np.argsort(np.abs(effets))[::-1][:n]
    return pd.DataFrame(
        [[names[i], float(f"{x[i]:.4g}"), float(f"{moyennes[i]:.4g}"),
          f"{100 * effets[i]:+.1f}"] for i in ordre],
        columns=["Mesure", "Valeur", "Moyenne", "Effet sur le risque (points)"])


# ---------- 3. Contrôle des saisies ----------
def verifier(valeurs):
    erreurs = []
    for i, v in enumerate(valeurs):
        if v is None or not np.isfinite(v):
            erreurs.append(f"{names[i]} : valeur manquante ou invalide")
        elif not borne_min[i] <= v <= borne_max[i]:
            erreurs.append(f"{names[i]} : {v:g} hors de "
                           f"[{borne_min[i]:.4g} ; {borne_max[i]:.4g}]")
    if not erreurs:
        for i in range(10):
            if valeurs[i + 20] < valeurs[i]:
                erreurs.append(f"{names[i + 20]} doit être >= {names[i]}")
    return erreurs


def nettoyer_id(patient):
    """Identifiant limité à des caractères sûrs (CSV, PDF, nom de fichier)."""
    propre = "".join(c for c in str(patient or "") if c.isalnum() and c.isascii() or c in "-_")
    return propre[:30] or "anonyme"


def libelle(p_malin):
    return "Malin (suspect)" if p_malin >= 0.5 else "Bénin"


# ---------- 4. Historique ----------
def lire_historique():
    if os.path.exists(HISTORIQUE):
        return pd.read_csv(HISTORIQUE, dtype={"patient": str})
    return pd.DataFrame(columns=COLONNES)


def enregistrer(lignes):
    pd.DataFrame(lignes, columns=COLONNES).to_csv(
        HISTORIQUE, mode="a", header=not os.path.exists(HISTORIQUE), index=False)


# ---------- 5. Rapport PDF ----------
def creer_pdf(patient, x, p_malin, explication):
    pdf = FPDF()
    pdf.add_page()

    def ligne(texte, taille=11, style="", h=7):
        pdf.set_font("Helvetica", style, taille)
        texte = texte.encode("latin-1", "replace").decode("latin-1")
        pdf.multi_cell(0, h, texte, new_x="LMARGIN", new_y="NEXT")

    ligne("Rapport d'analyse - cancer du sein (WDBC)", 16, "B", 10)
    ligne(f"Patient : {patient}    Date : {datetime.now():%d/%m/%Y %H:%M}")
    ligne(f"Résultat : {libelle(p_malin)} - risque de malignité estimé : {100 * p_malin:.1f} %",
          13, "B", 9)
    ligne("Mesures qui influencent le plus le résultat", 12, "B", 9)
    for _, r in explication.iterrows():
        ligne(f"- {r.iloc[0]} : {r.iloc[1]:g} (moyenne {r.iloc[2]:g}), effet {r.iloc[3]} points", 10, "", 5)
    ligne("Toutes les valeurs saisies", 12, "B", 9)
    for i in range(len(x)):
        ligne(f"{names[i]} : {x[i]:g}", 8, "", 3.6)
    pdf.ln(3)
    ligne(AVERTISSEMENT, 9, "I", 5)

    dossier = tempfile.mkdtemp()
    chemin = os.path.join(dossier, f"rapport_{patient}.pdf")
    pdf.output(chemin)
    return chemin


# ---------- 6. Actions ----------
def analyser(*valeurs):
    erreurs = verifier(valeurs)
    if erreurs:
        message = " | ".join(erreurs[:5])
        if len(erreurs) > 5:
            message += f" | ... et {len(erreurs) - 5} autre(s)"
        raise gr.Error(message)

    patient = f"P{len(lire_historique()) + 1:03d}"    # numéro automatique
    x = np.array(valeurs, dtype=float)
    p = predict_proba(x)
    explication = expliquer(x)
    enregistrer([[f"{datetime.now():%Y-%m-%d %H:%M:%S}", patient,
                  round(float(p[1]), 4), libelle(p[1])]])
    resultat = {"Cancer (malin)": float(p[1]), "Bénin (normal)": float(p[0])}
    return resultat, explication, creer_pdf(patient, x, p[1], explication)


def modele_csv():
    chemin = os.path.join(tempfile.mkdtemp(), "modele_import.csv")
    pd.DataFrame([["P001", *ex_malin], ["P002", *ex_benin]],
                 columns=["patient", *names]).to_csv(chemin, index=False)
    return chemin


def importer(fichier):
    if fichier is None:
        raise gr.Error("Choisis d'abord un fichier CSV.")
    try:
        df = pd.read_csv(fichier, sep=None, engine="python", dtype=str, encoding="utf-8-sig")
    except Exception:
        raise gr.Error("Fichier CSV illisible (encodage attendu : UTF-8).")
    df.columns = [c.strip() for c in df.columns]
    manquantes = [n for n in names if n not in df.columns]
    if manquantes:
        raise gr.Error(f"{len(manquantes)} colonne(s) manquante(s), par ex. : {manquantes[0]}")

    lignes, nouvelles = [], []
    for k, r in df.iterrows():
        patient = nettoyer_id(r.get("patient", f"ligne{k + 1}"))
        # accepte la virgule décimale (Excel en français)
        x = pd.to_numeric(r[names].str.replace(",", "."), errors="coerce").to_numpy(dtype=float)
        erreurs = verifier(x)
        if erreurs:
            lignes.append([patient, None, "Rejeté", erreurs[0]])
            continue
        p = float(predict_proba(x)[1])
        lignes.append([patient, round(p, 4), libelle(p), ""])
        nouvelles.append([f"{datetime.now():%Y-%m-%d %H:%M:%S}", patient, round(p, 4), libelle(p)])

    if nouvelles:
        enregistrer(nouvelles)
    res = pd.DataFrame(lignes, columns=["patient", "p_malin", "resultat", "erreur"])
    chemin = os.path.join(tempfile.mkdtemp(), "resultats.csv")
    res.to_csv(chemin, index=False, encoding="utf-8-sig")
    return res, chemin


def tableau_de_bord():
    h = lire_historique()
    total = len(h)
    malins = int((h["resultat"] == libelle(1)).sum())
    moyenne = f"{100 * h['p_malin'].mean():.1f} %" if total else "-"
    stats = (f"### Analyses : {total} | Malins : {malins} | "
             f"Bénins : {total - malins} | Risque moyen : {moyenne}")
    graphe = pd.DataFrame({"Résultat": ["Bénin", "Malin"], "Nombre": [total - malins, malins]})
    haut = max(malins, total - malins, 1) * 1.1       # axe vertical à partir de 0
    return (stats, gr.BarPlot(value=graphe, y_lim=[0, haut]),
            h.iloc[::-1], (HISTORIQUE if total else None))


# ---------- 7. Interface : les 4 modules ----------
with gr.Blocks(title="Aide au diagnostic - cancer du sein") as demo:
    gr.Markdown("# Plateforme d'aide au diagnostic - cancer du sein\n" + AVERTISSEMENT)

    with gr.Tab("Analyse"):
        inputs = []
        groupes = ["Moyennes (mean)", "Erreurs standard (error)", "Pires valeurs (worst)"]
        with gr.Tabs():
            for g, titre in enumerate(groupes):
                with gr.Tab(titre):
                    for i in range(g * 10, g * 10 + 10):
                        inputs.append(gr.Number(
                            label=names[i], value=float(moyennes[i]),
                            info=f"Entre {borne_min[i]:.4g} et {borne_max[i]:.4g}"))
        with gr.Row():
            btn_malin = gr.Button("Exemple : cas malin")
            btn_benin = gr.Button("Exemple : cas bénin")
            btn_pred = gr.Button("Analyser", variant="primary")
        sortie = gr.Label(label="Risque")
        explication = gr.Dataframe(label="Explication : les 5 mesures les plus influentes")
        rapport = gr.File(label="Rapport PDF")

    with gr.Tab("Import / Export"):
        btn_modele = gr.Button("Obtenir un modèle CSV")
        fichier_modele = gr.File(label="Modèle CSV")
        fichier = gr.File(label="Fichier CSV des patients", file_types=[".csv"], type="filepath")
        btn_import = gr.Button("Analyser le fichier", variant="primary")
        table_import = gr.Dataframe(label="Résultats")
        export = gr.File(label="Télécharger les résultats (CSV)")

    with gr.Tab("Tableau de bord") as onglet_bord:
        stats = gr.Markdown()
        graphe = gr.BarPlot(x="Résultat", y="Nombre", label="Répartition")
        historique = gr.Dataframe(label="Historique")
        export_hist = gr.File(label="Exporter l'historique (CSV)")

    btn_malin.click(lambda: [float(v) for v in ex_malin], outputs=inputs)
    btn_benin.click(lambda: [float(v) for v in ex_benin], outputs=inputs)
    btn_pred.click(analyser, inputs=inputs, outputs=[sortie, explication, rapport])
    btn_modele.click(modele_csv, outputs=fichier_modele)
    btn_import.click(importer, inputs=fichier, outputs=[table_import, export])
    onglet_bord.select(tableau_de_bord, outputs=[stats, graphe, historique, export_hist])

if __name__ == "__main__":
    demo.launch()