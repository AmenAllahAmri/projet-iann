import base64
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
    return e / e.sum()


def expliquer(x, n=5):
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

    patient = f"P{len(lire_historique()) + 1:03d}"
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
    haut = max(malins, total - malins, 1) * 1.1
    return (stats, gr.BarPlot(value=graphe, y_lim=[0, haut]),
            h.iloc[::-1], (HISTORIQUE if total else None))


# ---------- 7. Theme RoseScan ----------
ROSE = "#E8688F"
BLEU_NUIT = "#12355B"
TURQUOISE = "#0E9AA7"
BLANC_CASSE = "#F7FAFC"
GRIS_FONCE = "#2D3748"

theme = gr.themes.Soft(
    primary_hue="pink",
    secondary_hue="cyan",
    neutral_hue="slate",
)

CUSTOM_CSS = f"""
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Montserrat:wght@600;700;800&display=swap');

header, footer:not(.rs-footer) {{
  display: none !important;
}}

body, .gradio-container {{
  background: {BLANC_CASSE} !important;
  color: {GRIS_FONCE} !important;
  font-family: 'Inter', sans-serif !important;
  margin: 0 !important;
}}

h1, h2, h3, h4, .prose h1, .prose h2, .prose h3 {{
  font-family: 'Montserrat', sans-serif !important;
  color: {BLEU_NUIT} !important;
  letter-spacing: -0.01em;
}}

.gradio-container {{
  max-width: 1120px !important;
  margin: 0 auto !important;
  padding: 0 24px !important;
}}
.gradio-container > .main,
.gradio-container > .main > .wrap,
.gradio-container .contain {{
  max-width: 1120px !important;
  margin: 0 auto !important;
  padding: 0 !important;
}}

/* --- SINGLE NAVBAR --- */
.rs-nav {{
  background: #ffffff;
  border: 1px solid #E3ECF3;
  border-radius: 16px;
  padding: 12px 24px;
  margin: 18px 0 14px 0;
  display: flex;
  align-items: center;
  justify-content: space-between;
  box-shadow: 0 4px 18px rgba(18,53,91,0.04);
}}
.rs-logo {{
  display: flex;
  align-items: center;
  gap: 12px;
}}
.rs-logo img {{
  height: 48px;
  width: auto;
  display: block;
}}
.rs-logo-text {{
  font-family: 'Montserrat', sans-serif;
  font-weight: 800;
  font-size: 1.35rem;
  color: {BLEU_NUIT};
}}
.rs-logo-text .dot {{ color: {ROSE}; }}
.rs-logo .sub {{
  font-family: 'Inter', sans-serif;
  font-size: 0.62rem;
  font-weight: 600;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  color: {TURQUOISE};
  line-height: 1.25;
}}
.rs-nav-links {{
  display: flex;
  gap: 28px;
  font-size: 0.9rem;
  font-weight: 500;
}}
.rs-nav-links a {{
  color: {BLEU_NUIT};
  text-decoration: none;
  transition: color 0.2s;
}}
.rs-nav-links a:hover {{ color: {ROSE}; }}

/* --- TABS --- */
.tabs > .tab-nav {{
  margin: 0 0 22px 0 !important;
  padding: 0 !important;
  border-bottom: 1px solid #E3ECF3 !important;
  gap: 4px !important;
}}
.tabs > .tab-nav button {{
  font-family: 'Montserrat', sans-serif !important;
  font-weight: 600 !important;
  font-size: 0.92rem !important;
  color: {BLEU_NUIT} !important;
  padding: 12px 18px !important;
  border-radius: 10px 10px 0 0 !important;
}}
.tabs > .tab-nav button.selected {{
  color: {ROSE} !important;
  border-bottom: 3px solid {ROSE} !important;
  background: rgba(232,104,143,0.06) !important;
}}

/* --- HERO --- */
.rs-hero {{
  background:
    radial-gradient(900px 500px at 85% -10%, rgba(232,104,143,0.12), transparent 60%),
    radial-gradient(700px 400px at 10% 110%, rgba(14,154,167,0.10), transparent 60%),
    linear-gradient(180deg, #FFFFFF 0%, #F7FAFC 100%);
  padding: 80px 32px 70px;
  text-align: center;
  border-radius: 20px;
  border: 1px solid #E8F0F7;
}}
.rs-kicker {{
  display: inline-flex;
  align-items: center;
  gap: 8px;
  background: rgba(14,154,167,0.10);
  color: {TURQUOISE};
  font-weight: 600;
  font-size: 0.74rem;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  padding: 8px 16px;
  border-radius: 999px;
  margin-bottom: 22px;
}}
.rs-kicker .pulse {{
  width: 7px; height: 7px; border-radius: 50%;
  background: {TURQUOISE};
}}
.rs-hero h1 {{
  font-family: 'Montserrat', sans-serif;
  font-size: clamp(2.2rem, 4vw, 3.2rem);
  font-weight: 800;
  line-height: 1.14;
  margin: 0 auto 20px;
  max-width: 820px;
}}
.rs-hero h1 .rose {{ color: {ROSE}; }}
.rs-hero .lead {{
  font-size: 1.08rem;
  line-height: 1.65;
  color: #52627a;
  max-width: 640px;
  margin: 0 auto 32px;
}}
.rs-cta-row {{
  display: flex;
  justify-content: center;
  gap: 14px;
  flex-wrap: wrap;
}}
.rs-cta {{
  display: inline-flex;
  align-items: center;
  gap: 8px;
  background: {ROSE};
  color: #fff !important;
  padding: 13px 28px;
  border-radius: 12px;
  font-weight: 600;
  font-size: 0.95rem;
  text-decoration: none;
  box-shadow: 0 10px 24px rgba(232,104,143,0.26);
}}
.rs-cta.secondary {{
  background: #fff;
  color: {BLEU_NUIT} !important;
  border: 1.5px solid #D8E4EE;
  box-shadow: none;
}}

/* --- STAT STRIP --- */
.rs-strip {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
  gap: 16px;
  margin-top: 42px;
}}
.rs-stat {{
  background: #fff;
  border: 1px solid #E3ECF3;
  border-radius: 14px;
  padding: 18px 20px;
  text-align: left;
}}
.rs-stat .num {{
  font-family: 'Montserrat', sans-serif;
  font-size: 1.55rem;
  font-weight: 800;
  color: {BLEU_NUIT};
  line-height: 1;
  margin-bottom: 6px;
}}
.rs-stat .num.rose {{ color: {ROSE}; }}
.rs-stat .num.turq {{ color: {TURQUOISE}; }}
.rs-stat .lbl {{
  font-size: 0.8rem;
  color: #6b7c94;
  font-weight: 500;
}}

/* --- SECTIONS --- */
.rs-section {{
  padding: 56px 0 0 0;
}}
.rs-section-head {{ margin-bottom: 30px; }}
.rs-section-head .eyebrow {{
  font-size: 0.74rem;
  font-weight: 700;
  letter-spacing: 0.16em;
  text-transform: uppercase;
  color: {TURQUOISE};
  margin-bottom: 8px;
}}
.rs-section-head h2 {{
  font-family: 'Montserrat', sans-serif;
  font-size: 1.8rem;
  font-weight: 700;
  color: {BLEU_NUIT};
  margin: 0 0 10px;
}}
.rs-section-head p {{
  color: #64748b;
  font-size: 0.98rem;
  line-height: 1.6;
  max-width: 620px;
  margin: 0;
}}

/* --- CARDS --- */
.rs-grid {{
  display: grid;
  gap: 18px;
  grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
}}
.rs-card {{
  background: #fff;
  border: 1px solid #E3ECF3;
  border-radius: 16px;
  padding: 24px 22px;
}}
.rs-card .ico {{
  width: 42px; height: 42px;
  border-radius: 12px;
  display: flex;
  align-items: center;
  justify-content: center;
  margin-bottom: 16px;
}}
.rs-card .ico svg {{
  width: 22px; height: 22px;
}}
.rs-card h3 {{
  font-family: 'Montserrat', sans-serif;
  font-size: 1.02rem;
  font-weight: 700;
  margin: 0 0 8px;
  color: {BLEU_NUIT};
}}
.rs-card p {{
  margin: 0;
  color: #55657c;
  font-size: 0.92rem;
  line-height: 1.6;
}}

/* --- TRUST BANNER --- */
.rs-banner {{
  margin-top: 48px;
}}
.rs-banner-inner {{
  background: linear-gradient(135deg, {BLEU_NUIT} 0%, #1b4777 100%);
  border-radius: 20px;
  padding: 40px 42px;
  display: grid;
  grid-template-columns: 1.15fr 1fr;
  gap: 32px;
  align-items: center;
}}
.rs-banner h3 {{
  font-family: 'Montserrat', sans-serif;
  font-size: 1.45rem;
  font-weight: 700;
  color: #fff !important;
  margin: 0 0 10px;
}}
.rs-banner p {{
  color: #C3D6E8;
  margin: 0;
  line-height: 1.6;
  font-size: 0.93rem;
}}
.rs-pills {{
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
}}
.rs-pill {{
  background: rgba(255,255,255,0.10);
  border: 1px solid rgba(255,255,255,0.18);
  padding: 8px 14px;
  border-radius: 999px;
  font-size: 0.8rem;
  color: #EAF4FB;
  font-weight: 500;
}}

/* --- FOOTER --- */
.rs-footer {{
  margin-top: 64px;
  background: #0C233D;
  color: #9FB8D0;
  border-radius: 18px 18px 0 0;
  padding: 34px 34px 24px;
  font-size: 0.85rem;
}}
.rs-footer .row {{
  display: flex;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 20px;
  border-bottom: 1px solid rgba(255,255,255,0.08);
  padding-bottom: 20px;
  margin-bottom: 16px;
}}
.rs-footer .brand {{
  font-family: 'Montserrat', sans-serif;
  font-weight: 800;
  font-size: 1.1rem;
  color: #fff;
}}
.rs-footer .brand .dot {{ color: {ROSE}; }}
.rs-footer .warn {{ max-width: 500px; line-height: 1.55; }}
.rs-footer .bottom {{
  display: flex;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 12px;
  opacity: 0.8;
}}
"""


# ---------- 8. SVG icons (real icons, no emojis) ----------
SVG_HEART = """<svg viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.8"
  stroke-linecap="round" stroke-linejoin="round">
  <path d="M20.8 4.6a5.5 5.5 0 0 0-7.8 0L12 5.6l-1-1a5.5 5.5 0 0 0-7.8 7.8l1 1L12 21l7.8-7.6 1-1a5.5 5.5 0 0 0 0-7.8z"/>
</svg>"""

SVG_MICRO = """<svg viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.8"
  stroke-linecap="round" stroke-linejoin="round">
  <path d="M6 18h8"/><path d="M3 22h18"/>
  <path d="M14 22a7 7 0 1 0 0-14h-1"/>
  <path d="M9 14h2"/><path d="M9 12a2 2 0 0 1-2-2V6h6v4a2 2 0 0 1-2 2Z"/>
  <path d="M12 6V3a1 1 0 0 0-1-1H9a1 1 0 0 0-1 1v3"/>
</svg>"""

SVG_HANDS = """<svg viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.8"
  stroke-linecap="round" stroke-linejoin="round">
  <path d="M11 15h2a2 2 0 1 0 0-4h-3c-.6 0-1.1.2-1.4.6L3 17"/>
  <path d="m7 21 1.6-1.4c.3-.4.8-.6 1.4-.6h4c1.1 0 2.1-.4 2.8-1.2l4.6-4.4a2 2 0 0 0-2.75-2.91l-4.2 3.9"/>
  <path d="m2 16 6 6"/>
</svg>"""

SVG_LIST = """<svg viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.8"
  stroke-linecap="round" stroke-linejoin="round">
  <path d="M8 6h13"/><path d="M8 12h13"/><path d="M8 18h13"/>
  <path d="M3 6h.01"/><path d="M3 12h.01"/><path d="M3 18h.01"/>
</svg>"""

SVG_CHART = """<svg viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.8"
  stroke-linecap="round" stroke-linejoin="round">
  <path d="M3 3v18h18"/>
  <path d="M7 16v-5"/><path d="M12 16V8"/><path d="M17 16v-8"/>
</svg>"""

SVG_FILE = """<svg viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.8"
  stroke-linecap="round" stroke-linejoin="round">
  <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>
  <path d="M14 2v6h6"/>
  <path d="M8 13h8"/><path d="M8 17h6"/>
</svg>"""


def logo_data_uri():
    """Encode logo.png en base64 pour l'afficher sans problème de permissions Gradio."""
    if os.path.exists("logo.png"):
        with open("logo.png", "rb") as f:
            b64 = base64.b64encode(f.read()).decode("ascii")
        return f"data:image/png;base64,{b64}"
    return None


# ---------- 9. HTML builders ----------
def navbar():
    uri = logo_data_uri()
    if uri:
        logo_html = f'<img src="{uri}" alt="RoseScan logo">'
    else:
        logo_html = (
            '<span class="rs-logo-text">Rose<span class="dot">Scan</span></span>'
            '<span class="sub">Un second avis<br>en toute clarté</span>'
        )
    return f"""
    <nav class="rs-nav">
      <div class="rs-logo">
        {logo_html}
      </div>
      <div class="rs-nav-links">
        <a href="#accueil">Accueil</a>
        <a href="#contexte">Contexte</a>
        <a href="#demarche">Démarche</a>
        <a href="#confiance">Confiance</a>
      </div>
    </nav>
    """


def hero():
    return f"""
    <section class="rs-hero" id="accueil">
      <div class="rs-kicker"><span class="pulse"></span> Intelligence artificielle & santé</div>
      <h1>Un second avis,<br>en toute <span class="rose">clarté</span></h1>
      <p class="lead">
        RoseScan assiste le médecin dans l'analyse des caractéristiques cytologiques
        du cancer du sein. Chaque résultat est expliqué — sans boîte noire — pour
        éclairer la décision médicale, jamais la remplacer.
      </p>
      <div class="rs-cta-row">
        <a class="rs-cta" href="#analyse">Commencer une analyse</a>
        <a class="rs-cta secondary" href="#contexte">Découvrir la démarche</a>
      </div>
      <div class="rs-strip">
        <div class="rs-stat">
          <div class="num rose">30</div>
          <div class="lbl">caractéristiques cytologiques analysées</div>
        </div>
        <div class="rs-stat">
          <div class="num turq">2</div>
          <div class="lbl">catégories : bénin / malin suspect</div>
        </div>
        <div class="rs-stat">
          <div class="num">PDF</div>
          <div class="lbl">rapport d'analyse téléchargeable</div>
        </div>
        <div class="rs-stat">
          <div class="num">100%</div>
          <div class="lbl">des résultats expliqués en clair</div>
        </div>
      </div>
    </section>
    """


def context_section():
    return f"""
    <section class="rs-section" id="contexte">
      <div class="rs-section-head">
        <div class="eyebrow">Le contexte</div>
        <h2>Pourquoi une aide au diagnostic ?</h2>
        <p>Le cancer du sein est le cancer le plus fréquent chez la femme. Un diagnostic
        précoce change radicalement le pronostic — mais l'interprétation des mesures
        cytologiques reste complexe et chronophage.</p>
      </div>
      <div class="rs-grid">
        <div class="rs-card">
          <div class="ico" style="background:rgba(232,104,143,0.12);">{SVG_HEART.format(c=ROSE)}</div>
          <h3>Un enjeu de santé publique</h3>
          <p>Détecter tôt, c'est augmenter significativement les chances de traitement
          et de survie. Chaque aide à l'interprétation compte.</p>
        </div>
        <div class="rs-card">
          <div class="ico" style="background:rgba(14,154,167,0.12);">{SVG_MICRO.format(c=TURQUOISE)}</div>
          <h3>Des données complexes</h3>
          <p>30 mesures (moyennes, erreurs standard, pires valeurs) sont difficiles à
          interpréter rapidement sans outil d'aide.</p>
        </div>
        <div class="rs-card">
          <div class="ico" style="background:rgba(18,53,91,0.10);">{SVG_HANDS.format(c=BLEU_NUIT)}</div>
          <h3>Une décision éclairée</h3>
          <p>L'objectif n'est jamais de remplacer le médecin, mais de fournir un second
          avis fiable, traçable et explicable.</p>
        </div>
      </div>
    </section>
    """


def process_section():
    return f"""
    <section class="rs-section" id="demarche">
      <div class="rs-section-head">
        <div class="eyebrow">La démarche</div>
        <h2>De la mesure au rapport, en trois étapes</h2>
        <p>Un flux simple, pensé pour le praticien : saisir, analyser, documenter.</p>
      </div>
      <div class="rs-grid">
        <div class="rs-card">
          <div class="ico" style="background:rgba(232,104,143,0.12);">{SVG_LIST.format(c=ROSE)}</div>
          <h3>Saisie ou import</h3>
          <p>Renseignez les 30 caractéristiques manuellement, ou importez un fichier CSV
          de patients. Les valeurs sont contrôlées automatiquement.</p>
        </div>
        <div class="rs-card">
          <div class="ico" style="background:rgba(14,154,167,0.12);">{SVG_CHART.format(c=TURQUOISE)}</div>
          <h3>Analyse expliquée</h3>
          <p>Le réseau de neurones estime la probabilité de malignité et met en évidence
          les 5 mesures qui influencent le plus le résultat.</p>
        </div>
        <div class="rs-card">
          <div class="ico" style="background:rgba(18,53,91,0.10);">{SVG_FILE.format(c=BLEU_NUIT)}</div>
          <h3>Rapport & suivi</h3>
          <p>Téléchargez un rapport PDF complet, consultez l'historique et suivez les
          statistiques dans le tableau de bord.</p>
        </div>
      </div>
    </section>
    """


def trust_section():
    return f"""
    <div class="rs-banner" id="confiance">
      <div class="rs-banner-inner">
        <div>
          <h3>Un second avis, en toute clarté</h3>
          <p>Chaque décision est accompagnée de la probabilité estimée et des
          caractéristiques qui l'ont guidée. Pas de boîte noire : le médecin voit
          pourquoi le modèle a répondu ce qu'il a répondu.</p>
        </div>
        <div class="rs-pills">
          <span class="rs-pill">Explicabilité</span>
          <span class="rs-pill">Traçabilité</span>
          <span class="rs-pill">Rapport PDF</span>
          <span class="rs-pill">Import CSV</span>
          <span class="rs-pill">Tableau de bord</span>
          <span class="rs-pill">Aide à la décision</span>
        </div>
      </div>
    </div>
    """


def footer():
    return f"""
    <footer class="rs-footer">
      <div class="row">
        <div>
          <div class="brand">Rose<span class="dot">Scan</span></div>
          <div style="margin-top:6px;">Un second avis, en toute clarté.</div>
        </div>
        <div class="warn">{AVERTISSEMENT}</div>
      </div>
      <div class="bottom">
        <span>© {datetime.now().year} RoseScan — Projet IA & Santé</span>
        <span>Rose #E8688F · Bleu nuit #12355B · Turquoise #0E9AA7</span>
      </div>
    </footer>
    """


# ---------- 10. App ----------
with gr.Blocks(title="RoseScan — Aide au diagnostic du cancer du sein",
               theme=theme, css=CUSTOM_CSS) as demo:
    gr.HTML(navbar())

    # ===== HOME =====
    with gr.Tab("Accueil"):
        gr.HTML(hero())
        gr.HTML(context_section())
        gr.HTML(process_section())
        gr.HTML(trust_section())

    # ===== ANALYSE =====
    with gr.Tab("Analyse") as onglet_analyse:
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

    # ===== IMPORT / EXPORT =====
    with gr.Tab("Import / Export"):
        btn_modele = gr.Button("Obtenir un modèle CSV")
        fichier_modele = gr.File(label="Modèle CSV")
        fichier = gr.File(label="Fichier CSV des patients", file_types=[".csv"], type="filepath")
        btn_import = gr.Button("Analyser le fichier", variant="primary")
        table_import = gr.Dataframe(label="Résultats")
        export = gr.File(label="Télécharger les résultats (CSV)")

    # ===== DASHBOARD =====
    with gr.Tab("Tableau de bord") as onglet_bord:
        stats = gr.Markdown()
        graphe = gr.BarPlot(x="Résultat", y="Nombre", label="Répartition")
        historique = gr.Dataframe(label="Historique")
        export_hist = gr.File(label="Exporter l'historique (CSV)")

    # ===== EVENTS =====
    btn_malin.click(lambda: [float(v) for v in ex_malin], outputs=inputs)
    btn_benin.click(lambda: [float(v) for v in ex_benin], outputs=inputs)
    btn_pred.click(analyser, inputs=inputs, outputs=[sortie, explication, rapport])
    btn_modele.click(modele_csv, outputs=fichier_modele)
    btn_import.click(importer, inputs=fichier, outputs=[table_import, export])
    onglet_bord.select(tableau_de_bord, outputs=[stats, graphe, historique, export_hist])

    gr.HTML(footer())

if __name__ == "__main__":
    demo.launch()