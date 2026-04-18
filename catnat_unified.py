"""
═══════════════════════════════════════════════════════════════════════════════
  CATNAT ALGÉRIE — DASHBOARD UNIFIÉ
  ├── Onglet 1 : Analyse d'exposition au risque sismique (RPA99)
  └── Onglet 2 : Simulation Monte Carlo — Profil de Perte Maximale Possible
═══════════════════════════════════════════════════════════════════════════════
"""

import pathlib, warnings
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy import stats
from scipy.special import ndtr
import dash
from dash import dcc, html, dash_table, Input, Output, State

warnings.filterwarnings("ignore")
np.random.seed(42)

# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 0 — CHEMINS (robustes quel que soit le dossier de lancement)
# ══════════════════════════════════════════════════════════════════════════════

_BASE          = pathlib.Path(__file__).parent
DATA_FILE_XLSX = str(_BASE / "SIG_Communes_Zonage_RPA99.xlsx")
DATA_FILE_JSON = str(_BASE / "catnat_data.json")

# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 1 — PALETTE & CONSTANTES COMMUNES
# ══════════════════════════════════════════════════════════════════════════════

C = {
    "primary":   "#1a3a5c",
    "secondary": "#2e6da4",
    "accent":    "#e8a020",
    "danger":    "#c0392b",
    "success":   "#27ae60",
    "bg":        "#f4f4f4",
    "card":      "#ffffff",
    "text":      "#2c3e50",
    "muted":     "#7f8c8d",
    "z0":        "#3498db",
    "zI":        "#2ecc71",
    "zIIa":      "#f1c40f",
    "zIIb":      "#e67e22",
    "zIII":      "#c0392b",
}

ZONE_ORDER  = ["0", "I", "IIa", "IIb", "III"]
ZONE_COLORS = {"0": C["z0"], "I": C["zI"], "IIa": C["zIIa"],
               "IIb": C["zIIb"], "III": C["zIII"]}
SEUIL_CRITIQUE = 500_000_000   # 500 M DZD

# ── Paramètres de vulnérabilité Beta (μ, σ) ──────────────────────────────────
VULN = {
    ("0",   "Immobilier"):  (0.005, 0.003),
    ("0",   "Commercial"):  (0.006, 0.003),
    ("0",   "Industriel"):  (0.008, 0.004),
    ("I",   "Immobilier"):  (0.020, 0.012),
    ("I",   "Commercial"):  (0.028, 0.016),
    ("I",   "Industriel"):  (0.038, 0.022),
    ("IIa", "Immobilier"):  (0.070, 0.038),
    ("IIa", "Commercial"):  (0.090, 0.048),
    ("IIa", "Industriel"):  (0.115, 0.058),
    ("IIb", "Immobilier"):  (0.135, 0.068),
    ("IIb", "Commercial"):  (0.165, 0.082),
    ("IIb", "Industriel"):  (0.205, 0.098),
    ("III", "Immobilier"):  (0.260, 0.118),
    ("III", "Commercial"):  (0.310, 0.138),
    ("III", "Industriel"):  (0.385, 0.158),
}

SCENARIOS = {
    "S1": {
        "label":  "Scénario 1 — Séisme Localisé (Mw 5.5 – Zone III)",
        "desc":   "Réplique type du séisme de Boumerdès 2003. Seules les polices en Zone III sont affectées.",
        "zones":  {"III": 1.0},
        "color":  C["zIIb"],
        "period": "10–50 ans",
        "badge":  "MODÉRÉ",
    },
    "S2": {
        "label":  "Scénario 2 — Séisme Régional (Mw 6.5 – Zones IIb + III)",
        "desc":   "Séisme significatif impactant une wilaya entière. Zones IIb et III activées.",
        "zones":  {"IIb": 0.8, "III": 1.30},
        "color":  C["zIIb"],
        "period": "100–250 ans",
        "badge":  "SIGNIFICATIF",
    },
    "S3": {
        "label":  "Scénario 3 — Séisme Majeur Catastrophique (Mw 7.2 – Toutes Zones)",
        "desc":   "Événement extrême type El Asnam 1980. Correspond au NDE du RPA99.",
        "zones":  {"0": 0.3, "I": 0.6, "IIa": 1.0, "IIb": 1.40, "III": 1.65},
        "color":  C["danger"],
        "period": "475–975 ans",
        "badge":  "CATASTROPHIQUE",
    },
}

RETURN_PERIODS = [10, 50, 100, 200, 250, 475, 975]

# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 2 — CHARGEMENT & NETTOYAGE
# ══════════════════════════════════════════════════════════════════════════════

def _normalize_type(val):
    if pd.isna(val): return "Autre"
    v = str(val).strip().lower()
    if "industriel" in v: return "Industriel"
    if "commercial" in v: return "Commercial"
    if "immobilier" in v: return "Immobilier"
    return "Autre"

def _parse_year(val):
    if pd.isna(val): return 0
    s = str(val).strip()
    for fmt in ("%d/%m/%Y", "%Y-%m-%d", "%m/%d/%Y", "%d-%m-%Y"):
        try: return pd.to_datetime(s, format=fmt).year
        except: continue
    try: return pd.to_datetime(s, dayfirst=True).year
    except: return 0

def _normalize_zone(val):
    return "Inconnu" if pd.isna(val) else str(val).strip()

SAMPLE_JSON = [
    {"N_POLICE":"00001","ANNEE":2023,"WILAYA":"ALGER",    "COMMUNE":"CHERAGA","ZONE_RPA":"IIb","TYPE":"Immobilier","CAPITAL":5_000_000,"PRIME":25_000},
    {"N_POLICE":"00002","ANNEE":2023,"WILAYA":"ORAN",     "COMMUNE":"ORAN",   "ZONE_RPA":"III","TYPE":"Industriel","CAPITAL":12_000_000,"PRIME":85_000},
    {"N_POLICE":"00003","ANNEE":2024,"WILAYA":"SETIF",    "COMMUNE":"SETIF",  "ZONE_RPA":"IIa","TYPE":"Commercial","CAPITAL":3_500_000,"PRIME":17_000},
    {"N_POLICE":"00004","ANNEE":2024,"WILAYA":"BATNA",    "COMMUNE":"BATNA",  "ZONE_RPA":"IIb","TYPE":"Immobilier","CAPITAL":4_200_000,"PRIME":21_000},
    {"N_POLICE":"00005","ANNEE":2025,"WILAYA":"TIZI OUZOU","COMMUNE":"TO",    "ZONE_RPA":"III","TYPE":"Industriel","CAPITAL":8_700_000,"PRIME":60_000},
]

def load_policies() -> pd.DataFrame:
    """Charge et nettoie les polices individuelles (pour l'onglet 1)."""
    import os
    if os.path.exists(DATA_FILE_XLSX):
        print("[INFO] Lecture du fichier Excel …")
        df = pd.read_excel(DATA_FILE_XLSX)
    elif os.path.exists(DATA_FILE_JSON):
        df = pd.read_json(DATA_FILE_JSON, orient="records")
        return df
    else:
        print("[WARN] Fichier introuvable — données exemple utilisées.")
        return pd.DataFrame(SAMPLE_JSON)

    df["COMMUNE"]  = df["Commune (RPA)"].fillna(df["Commune (Source)"]).str.strip().str.upper()
    df["WILAYA"]   = df["Wilaya (RPA)"].fillna(df["Wilaya (Source)"]).str.strip().str.upper()
    df["ZONE_RPA"] = df["Zone RPA"].apply(_normalize_zone)
    df["TYPE"]     = df["Type"].apply(_normalize_type)
    df["CAPITAL"]  = pd.to_numeric(df["Capital Assuré"], errors="coerce").fillna(0)
    df["PRIME"]    = pd.to_numeric(df["Prime Nette"],    errors="coerce").fillna(0)
    df["N_POLICE"] = df["N° Police"].astype(str).str.strip()
    df["ANNEE"]    = df["Date Effet"].apply(_parse_year).astype(int)
    df = df[df["ANNEE"].isin([2023, 2024, 2025]) & df["ZONE_RPA"].isin(ZONE_ORDER)]

    df.to_json(DATA_FILE_JSON, orient="records", force_ascii=False)
    print(f"[INFO] {len(df):,} polices chargées.")
    return df[["N_POLICE","ANNEE","WILAYA","COMMUNE","ZONE_RPA","TYPE","CAPITAL","PRIME"]].reset_index(drop=True)


def load_cells(df: pd.DataFrame) -> pd.DataFrame:
    """Agrège les polices en cellules (zone × type × wilaya) pour le MC."""
    return (
        df[df["TYPE"].isin(["Immobilier","Commercial","Industriel"])]
        .groupby(["ZONE_RPA","TYPE","WILAYA"])["CAPITAL"]
        .sum().reset_index()
        .rename(columns={"CAPITAL":"EXPOSITION"})
    )


DF_POLICIES = load_policies()
DF_CELLS    = load_cells(DF_POLICIES)
WILAYAS_ALL = sorted(DF_POLICIES["WILAYA"].dropna().unique())
ANNEES_ALL  = sorted(DF_POLICIES["ANNEE"].dropna().unique())

print(f"[INFO] {len(DF_CELLS)} cellules d'exposition | Capital : {DF_CELLS['EXPOSITION'].sum()/1e9:.1f} Mrd DZD")

# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 3 — HELPERS UI
# ══════════════════════════════════════════════════════════════════════════════

def fmt(v):
    if v >= 1e9: return f"{v/1e9:.2f} Mrd DZD"
    if v >= 1e6: return f"{v/1e6:.1f} M DZD"
    return f"{v:,.0f} DZD"

def card(extra=None):
    s = {"background":C["card"],"borderRadius":"12px",
         "boxShadow":"0 2px 12px rgba(0,0,0,0.08)","padding":"20px"}
    if extra: s.update(extra)
    return s

def sec_title(text):
    return html.Div(text, style={
        "color":C["primary"],"fontWeight":"700","fontSize":"13px",
        "letterSpacing":"1px","textTransform":"uppercase","marginBottom":"12px",
        "borderLeft":f"4px solid {C['accent']}","paddingLeft":"10px",
    })

LABEL = {"fontSize":"11px","color":C["muted"],"fontWeight":"600",
         "display":"block","marginBottom":"4px"}

DD_STYLE = {"borderRadius":"8px","border":"1px solid #dce3ec","fontSize":"13px"}

# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 4 — GRAPHIQUES ONGLET 1 (EXPOSITION)
# ══════════════════════════════════════════════════════════════════════════════

def g_donut(df):
    grp = df.groupby("ZONE_RPA")["CAPITAL"].sum().reindex(ZONE_ORDER).fillna(0)
    fig = go.Figure(go.Pie(
        labels=grp.index.tolist(), values=grp.values, hole=0.58,
        marker=dict(colors=[ZONE_COLORS[z] for z in grp.index]),
        textinfo="label+percent", pull=[0.05 if z=="III" else 0 for z in grp.index],
        hovertemplate="<b>Zone %{label}</b><br>Capital : %{value:,.0f} DZD<extra></extra>",
    ))
    fig.add_annotation(text=f"<b>{fmt(grp.sum())}</b><br><span style='font-size:10px'>Total</span>",
                       x=0.5, y=0.5, showarrow=False,
                       font=dict(size=13, color=C["primary"]), align="center")
    fig.update_layout(margin=dict(t=10,b=10,l=10,r=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      showlegend=True, legend=dict(orientation="h",y=-0.1,font=dict(size=11)), height=280)
    return fig

def g_bar_stacked(df):
    grp = (df[df["TYPE"].isin(["Industriel","Commercial","Immobilier"])]
           .groupby(["WILAYA","TYPE"])["CAPITAL"].sum().reset_index())
    pivot = grp.pivot(index="WILAYA", columns="TYPE", values="CAPITAL").fillna(0)
    pivot["TOT"] = pivot.sum(axis=1)
    pivot = pivot.nlargest(15,"TOT").drop(columns="TOT")
    tc = {"Industriel":C["zIII"],"Commercial":C["zIIb"],"Immobilier":C["secondary"]}
    fig = go.Figure()
    for t in ["Industriel","Commercial","Immobilier"]:
        if t in pivot.columns:
            fig.add_trace(go.Bar(name=t, x=pivot.index, y=pivot[t],
                                 marker_color=tc[t],
                                 hovertemplate=f"<b>{t}</b><br>%{{x}}<br>%{{y:,.0f}} DZD<extra></extra>"))
    fig.update_layout(barmode="stack", margin=dict(t=10,b=80,l=10,r=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      xaxis=dict(tickangle=-35,tickfont=dict(size=10),showgrid=False),
                      yaxis=dict(showgrid=True,gridcolor="#eee"),
                      legend=dict(orientation="h",y=1.05), height=280, font=dict(color=C["text"]))
    return fig

def g_gauge(df):
    cap3 = df[df["ZONE_RPA"]=="III"]["CAPITAL"].sum()
    mx   = max(cap3*1.5, SEUIL_CRITIQUE*2)
    fig  = go.Figure(go.Indicator(
        mode="gauge+number+delta", value=cap3/1e6,
        number=dict(suffix=" M DZD", font=dict(size=18,color=C["primary"])),
        delta=dict(reference=SEUIL_CRITIQUE/1e6, relative=False,
                   increasing=dict(color=C["danger"]), decreasing=dict(color=C["success"])),
        gauge=dict(axis=dict(range=[0,mx/1e6],tickfont=dict(size=10)),
                   bar=dict(color=C["zIII"]),
                   steps=[dict(range=[0,SEUIL_CRITIQUE*0.6/1e6],color="#d5f5e3"),
                           dict(range=[SEUIL_CRITIQUE*0.6/1e6,SEUIL_CRITIQUE/1e6],color="#fdebd0"),
                           dict(range=[SEUIL_CRITIQUE/1e6,mx/1e6],color="#fadbd8")],
                   threshold=dict(line=dict(color=C["danger"],width=3),thickness=0.85,value=SEUIL_CRITIQUE/1e6)),
        title=dict(text="Zone III — Alerte Capacité<br><sup>Seuil : 500 M DZD</sup>",
                   font=dict(size=12,color=C["text"])),
    ))
    fig.update_layout(margin=dict(t=30,b=0,l=20,r=20),
                      paper_bgcolor="rgba(0,0,0,0)", height=260)
    return fig

def compute_recs(df):
    ct  = df["CAPITAL"].sum()
    c3  = df[df["ZONE_RPA"]=="III"]["CAPITAL"].sum()
    r3  = c3/ct if ct>0 else 0
    n3  = int(df[df["ZONE_RPA"]=="III"]["N_POLICE"].count())
    cl  = df[df["ZONE_RPA"].isin(["0","I"])]["CAPITAL"].sum()
    recs=[]
    if r3>0.30:
        recs.append(("🔴 CRITIQUE", f"Zone III = {r3*100:.1f}% du capital ({fmt(c3)}). Rétrocession immédiate recommandée."))
    elif r3>0.15:
        recs.append(("🟠 VIGILANCE", f"Ratio Zone III ({r3*100:.1f}%) approche le seuil. Renforcer les conditions de souscription."))
    else:
        recs.append(("🟢 MAÎTRISÉ", f"Concentration Zone III ({r3*100:.1f}%) sous contrôle."))
    if n3>5000:
        recs.append(("📊 ACCUMULATION", f"{n3:,} polices en Zone III. Mettre en place un suivi PML par commune."))
    if cl>c3*0.5:
        recs.append(("💡 OPPORTUNITÉ", f"{fmt(cl)} en Zones 0 & I — portefeuille sous-concentré."))
    recs.append(("📋 RÉGLEMENTAIRE","Vérifier la conformité RPA99 v2003 : attestation parasismique, étages max, distance murs."))
    return recs

# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 5 — MOTEUR MONTE CARLO
# ══════════════════════════════════════════════════════════════════════════════

def _beta_params(mu, sigma):
    mu    = np.clip(mu, 1e-4, 0.9999)
    sigma = min(sigma, np.sqrt(mu*(1-mu))*0.98)
    v = sigma**2
    a = mu*(mu*(1-mu)/v - 1)
    b = (1-mu)*(mu*(1-mu)/v - 1)
    return max(a, 0.05), max(b, 0.05)

def run_mc(cells, scenario_id, n_sim=10_000, rho=0.40):
    scen       = SCENARIOS[scenario_id]
    zones_mult = scen["zones"]
    active     = cells[cells["ZONE_RPA"].isin(zones_mult)].copy()
    active["MULT"] = active["ZONE_RPA"].map(zones_mult)
    if active.empty: return {"error": "Aucune cellule active."}

    N         = len(active)
    alphas    = np.zeros(N); betas_ = np.zeros(N)
    for i, row in enumerate(active.itertuples()):
        mu, sg = VULN.get((row.ZONE_RPA, row.TYPE), (0.05, 0.03))
        mu = min(mu * row.MULT, 0.95)
        sg = min(sg * (0.5 + 0.5*row.MULT), mu*0.9)
        alphas[i], betas_[i] = _beta_params(mu, sg)

    expos      = active["EXPOSITION"].values
    zone_ids   = active["ZONE_RPA"].values
    type_ids   = active["TYPE"].values
    uniq_zones = list(set(zone_ids))
    zone_mask  = {z: zone_ids == z for z in uniq_zones}

    tl         = np.zeros(n_sim)
    zl         = {z: np.zeros(n_sim) for z in uniq_zones}
    typel      = {t: np.zeros(n_sim) for t in ["Immobilier","Commercial","Industriel"]}

    BATCH = 500
    for s in range(0, n_sim, BATCH):
        e = min(s+BATCH, n_sim); b = e-s
        Zc = {z: np.random.standard_normal(b) for z in uniq_zones}
        Zi = np.random.standard_normal((N, b))
        U  = np.zeros((N, b))
        for i, z in enumerate(zone_ids):
            U[i,:] = ndtr(np.sqrt(rho)*Zc[z] + np.sqrt(1-rho)*Zi[i,:])
            U[i,:] = np.clip(U[i,:], 1e-6, 1-1e-6)
        DR = np.array([stats.beta.ppf(U[i,:], alphas[i], betas_[i]) for i in range(N)])
        L  = expos[:,None] * DR
        tl[s:e] = L.sum(axis=0)
        for z in uniq_zones:
            zl[z][s:e] = L[zone_mask[z],:].sum(axis=0)
        for t in ["Immobilier","Commercial","Industriel"]:
            m = type_ids==t
            typel[t][s:e] = L[m,:].sum(axis=0) if m.any() else 0

    var_l  = {p: float(np.percentile(tl, p)) for p in [50,75,90,95,99,99.5]}
    tvar_l = {p: float(tl[tl>=v].mean()) for p,v in var_l.items()}
    pml_l  = {T: float(np.percentile(tl, max(0,1-1/T)*100)) for T in RETURN_PERIODS}

    return dict(
        scenario_id=scenario_id, n_sim=n_sim, rho=rho,
        total_losses=tl, zone_losses=zl, type_losses=typel,
        var_levels=var_l, tvar_levels=tvar_l, pml_levels=pml_l,
        el=float(tl.mean()), std=float(tl.std()), max_loss=float(tl.max()),
        cap_total=float(active["EXPOSITION"].sum()),
    )

# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 6 — GRAPHIQUES ONGLET 2 (SIMULATION MC)
# ══════════════════════════════════════════════════════════════════════════════

def g_histogram(tl, var_l, el):
    tl_m = tl/1e6
    fig  = go.Figure(go.Histogram(
        x=tl_m, nbinsx=80, marker_color=C["secondary"], opacity=0.75,
        hovertemplate="Perte : %{x:.0f} M DZD<br>Fréquence : %{y}<extra></extra>"))
    for v, lbl, col, dash in [
        (el/1e6,         "E[L]",    C["success"], "dot"),
        (var_l[95]/1e6,  "VaR 95%", C["accent"],  "dash"),
        (var_l[99]/1e6,  "VaR 99%", C["danger"],  "dashdot"),
    ]:
        fig.add_vline(x=v, line_color=col, line_dash=dash, line_width=2,
                      annotation_text=f" {lbl} — {v:.0f} M",
                      annotation_font_color=col, annotation_font_size=10)
    fig.update_layout(
        title=dict(text="Distribution empirique des pertes simulées (M DZD)", font=dict(size=12)),
        xaxis_title="Perte simulée (M DZD)", yaxis_title="Fréquence",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=40,b=40,l=50,r=20), height=300, showlegend=False,
        xaxis=dict(showgrid=True,gridcolor="#eee"), yaxis=dict(showgrid=True,gridcolor="#eee"),
        font=dict(color=C["text"]))
    return fig

def g_exceedance(tl):
    s   = np.sort(tl)/1e6
    n   = len(s)
    ep  = 1 - np.arange(1,n+1)/n
    msk = ep>0
    s, ep = s[msk], ep[msk]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=s, y=ep*100, mode="lines",
                             line=dict(color=C["primary"],width=2.5),
                             fill="tozeroy", fillcolor="rgba(26,58,92,0.08)",
                             hovertemplate="Perte : %{x:.0f} M DZD<br>P(X>x) : %{y:.2f}%<extra></extra>"))
    fig.update_layout(
        title=dict(text="Courbe d'Excédence de Probabilité (CEP)", font=dict(size=12)),
        xaxis_title="Perte (M DZD)", yaxis_title="P(X > x) [%]",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=40,b=40,l=60,r=20), height=300, font=dict(color=C["text"]),
        xaxis=dict(showgrid=True,gridcolor="#eee"),
        yaxis=dict(showgrid=True,gridcolor="#eee",type="log",
                   tickvals=[0.1,0.5,1,2,5,10,25,50],
                   ticktext=["0.1","0.5","1","2","5","10","25","50"]))
    return fig

def g_zone_contrib(zone_losses):
    zones = sorted(zone_losses.keys(), key=lambda z: ZONE_ORDER.index(z) if z in ZONE_ORDER else 99)
    means = [zone_losses[z].mean()/1e6 for z in zones]
    stds  = [zone_losses[z].std()/1e6  for z in zones]
    fig   = go.Figure(go.Bar(
        x=zones, y=means, error_y=dict(type="data",array=stds,visible=True,color="#aaa"),
        marker_color=[ZONE_COLORS.get(z,C["muted"]) for z in zones],
        hovertemplate="Zone %{x}<br>E[L] : %{y:.0f} M DZD<extra></extra>"))
    fig.update_layout(
        title=dict(text="Contribution par Zone RPA — E[L] ± σ", font=dict(size=12)),
        xaxis_title="Zone RPA", yaxis_title="Perte moyenne (M DZD)",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=35,b=35,l=55,r=10), height=260, font=dict(color=C["text"]),
        yaxis=dict(showgrid=True,gridcolor="#eee"), xaxis=dict(showgrid=False))
    return fig

def g_type_contrib(type_losses):
    types = ["Immobilier","Commercial","Industriel"]
    tc    = {"Immobilier":C["secondary"],"Commercial":C["zIIb"],"Industriel":C["danger"]}
    means = [type_losses.get(t,np.array([0])).mean()/1e6 for t in types]
    p95s  = [np.percentile(type_losses.get(t,np.array([0])),95)/1e6 for t in types]
    fig   = go.Figure()
    fig.add_trace(go.Bar(name="E[L]",    x=types, y=means, marker_color=[tc[t] for t in types], opacity=0.85))
    fig.add_trace(go.Bar(name="VaR 95%", x=types, y=p95s,  marker_color=[tc[t] for t in types],
                         marker_pattern_shape="/", opacity=0.5))
    fig.update_layout(barmode="group",
        title=dict(text="Perte par Nature de Risque", font=dict(size=12)),
        xaxis_title="Type", yaxis_title="Perte (M DZD)",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=35,b=35,l=55,r=10), height=260, font=dict(color=C["text"]),
        legend=dict(orientation="h",y=1.12,font=dict(size=10)),
        yaxis=dict(showgrid=True,gridcolor="#eee"))
    return fig

def pml_df(pml_l, cap):
    rows=[]
    labels={10:"Fréquent — provisionnement courant",50:"Probable — rétention acceptable",
            100:"Seuil réassurantiel usuel",200:"⚠️ Significant — transfert requis",
            250:"⚠️ Probable Maximum Loss",475:"🔴 RPA99 NDE — seuil réglementaire",
            975:"🔴 Extrême — réassurance obligatoire"}
    for T in RETURN_PERIODS:
        v  = pml_l.get(T,0)
        lr = v/cap*100 if cap>0 else 0
        rows.append({"Période de Retour":f"{T} ans","PML (M DZD)":f"{v/1e6:,.1f}",
                     "Taux de Perte (%)":f"{lr:.2f}%","Interprétation":labels.get(T,"")})
    return pd.DataFrame(rows)

# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 7 — LAYOUT DASH
# ══════════════════════════════════════════════════════════════════════════════

app = dash.Dash(
    __name__,
    title="CATNAT — Dashboard Sismique | Algérie",
    meta_tags=[{"name":"viewport","content":"width=device-width, initial-scale=1"}],
    suppress_callback_exceptions=True,
)

# ── Header commun ─────────────────────────────────────────────────────────────
HEADER = html.Div(
    style={"background":f"linear-gradient(135deg,{C['primary']} 0%,{C['secondary']} 100%)",
           "padding":"18px 32px","boxShadow":"0 4px 16px rgba(0,0,0,0.18)",
           "display":"flex","alignItems":"center","justifyContent":"space-between"},
    children=[
        html.Div([
            html.Div("🏢  CATNAT — Portefeuille Sismique Algérie | RPA99",
                     style={"color":"#fff","fontWeight":"700","fontSize":"20px"}),
            html.Div("Analyse d'exposition & Simulation Monte Carlo — Profil de Perte Maximale",
                     style={"color":"rgba(255,255,255,0.7)","fontSize":"11px","marginTop":"2px"}),
        ]),
        html.Div("🔵 LIVE", style={"background":C["accent"],"color":"#fff",
                                    "padding":"4px 12px","borderRadius":"20px",
                                    "fontSize":"11px","fontWeight":"700"}),
    ],
)

# ── Onglets ───────────────────────────────────────────────────────────────────
TAB_STYLE = {
    "borderRadius":"8px 8px 0 0","padding":"10px 24px",
    "fontWeight":"600","fontSize":"13px","border":"none",
    "background":"#dce3ec","color":C["muted"],"cursor":"pointer",
}
TAB_SELECTED = {
    **TAB_STYLE,
    "background":C["primary"],"color":"#fff",
    "borderTop":f"3px solid {C['accent']}",
}

app.layout = html.Div(
    style={"background":C["bg"],"minHeight":"100vh","fontFamily":"'Segoe UI', sans-serif"},
    children=[
        HEADER,
        dcc.Tabs(
            id="main-tabs", value="tab-exposition",
            style={"padding":"0 32px","marginTop":"0","background":C["bg"]},
            children=[
                dcc.Tab(label="📊  Analyse d'Exposition", value="tab-exposition",
                        style=TAB_STYLE, selected_style=TAB_SELECTED),
                dcc.Tab(label="🎲  Simulation Monte Carlo — PMP", value="tab-mc",
                        style=TAB_STYLE, selected_style=TAB_SELECTED),
            ],
        ),
        html.Div(id="tab-content"),

        # Footer
        html.Div("CATNAT Dashboard | Zonage RPA99 — Algérie | Données confidentielles — usage interne",
                 style={"background":C["primary"],"color":"rgba(255,255,255,0.55)",
                        "textAlign":"center","padding":"10px","fontSize":"11px","marginTop":"8px"}),
    ],
)

# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 8 — CALLBACKS
# ══════════════════════════════════════════════════════════════════════════════

# ── Routage des onglets ───────────────────────────────────────────────────────
@app.callback(Output("tab-content","children"), Input("main-tabs","value"))
def render_tab(tab):
    if tab == "tab-exposition":
        return _layout_tab1()
    return _layout_tab2()


# ─────────────────────────────────────────────────────────────────────────────
#  ONGLET 1 — LAYOUT & CALLBACK
# ─────────────────────────────────────────────────────────────────────────────

def _layout_tab1():
    KPI_CARD = {**card(),"flex":"1","minWidth":"220px","display":"flex","flexDirection":"column","gap":"6px"}
    return html.Div(style={"padding":"0 32px"}, children=[

        # Filtres
        html.Div(style={"padding":"16px 0 0","display":"flex","gap":"16px","flexWrap":"wrap"},children=[
            html.Div([html.Label("Année",   style=LABEL),
                      dcc.Dropdown(id="f1-annee", options=[{"label":str(a),"value":a} for a in ANNEES_ALL],
                                   value=None, placeholder="Toutes", clearable=True,
                                   style={**DD_STYLE,"width":"160px"})]),
            html.Div([html.Label("Wilaya",  style=LABEL),
                      dcc.Dropdown(id="f1-wilaya", options=[{"label":w,"value":w} for w in WILAYAS_ALL],
                                   value=None, placeholder="Toutes", clearable=True, multi=True,
                                   style={**DD_STYLE,"minWidth":"260px"})]),
            html.Div([html.Label("Zone RPA",style=LABEL),
                      dcc.Dropdown(id="f1-zone", options=[{"label":f"Zone {z}","value":z} for z in ZONE_ORDER],
                                   value=None, placeholder="Toutes", clearable=True, multi=True,
                                   style={**DD_STYLE,"minWidth":"200px"})]),
        ]),

        # KPI
        html.Div(style={"padding":"16px 0 0"},children=[
            sec_title("Phase I — Indicateurs Clés de Performance"),
            html.Div(style={"display":"flex","gap":"14px","flexWrap":"wrap"},children=[
                html.Div(id="t1-kpi-cap",    style=KPI_CARD),
                html.Div(id="t1-kpi-ratio",  style=KPI_CARD),
                html.Div(id="t1-kpi-polices",style=KPI_CARD),
            ]),
        ]),

        # Graphiques Phase II
        html.Div(style={"padding":"16px 0 0"},children=[
            sec_title("Phase II — Concentration & Alerte Capacité"),
            html.Div(style={"display":"grid","gridTemplateColumns":"1fr 1.6fr 1fr","gap":"14px"},children=[
                html.Div(style=card(),children=[
                    html.Div("Répartition Capital par Zone RPA",
                             style={"fontWeight":"600","fontSize":"12px","color":C["primary"],"marginBottom":"8px"}),
                    dcc.Graph(id="t1-donut",  config={"displayModeBar":False}),
                ]),
                html.Div(style=card(),children=[
                    html.Div("Capital par Wilaya — Nature du Risque",
                             style={"fontWeight":"600","fontSize":"12px","color":C["primary"],"marginBottom":"8px"}),
                    dcc.Graph(id="t1-bar",    config={"displayModeBar":False}),
                ]),
                html.Div(style=card(),children=[
                    dcc.Graph(id="t1-gauge",  config={"displayModeBar":False}),
                    html.Div(id="t1-gauge-alert",
                             style={"marginTop":"8px","textAlign":"center","fontSize":"12px","fontWeight":"600"}),
                ]),
            ]),
        ]),

        # Diagnostic Phase III
        html.Div(style={"padding":"16px 0 24px"},children=[
            sec_title("Phase III — Diagnostic Stratégique"),
            html.Div(style={"display":"grid","gridTemplateColumns":"1.5fr 1fr","gap":"14px"},children=[
                html.Div(style={"display":"flex","flexDirection":"column","gap":"14px"},children=[
                    html.Div(style=card(),children=[
                        html.Div("🔥 Top 10 Points Chauds — Communes les Plus Exposées",
                                 style={"fontWeight":"700","fontSize":"12px","color":C["danger"],"marginBottom":"10px"}),
                        dash_table.DataTable(
                            id="t1-hotspot",
                            style_table={"overflowX":"auto"},
                            style_header={"backgroundColor":C["primary"],"color":"white","fontWeight":"700",
                                          "fontSize":"12px","textAlign":"center","border":"none"},
                            style_cell={"textAlign":"center","fontSize":"12px",
                                        "fontFamily":"'Segoe UI', sans-serif","padding":"8px 12px","border":"1px solid #eee"},
                            style_data_conditional=[
                                {"if":{"row_index":"odd"},"backgroundColor":"#f8fafc"},
                                {"if":{"filter_query":'{Zone RPA} = "III"'},
                                 "backgroundColor":"#fde8e8","color":C["danger"],"fontWeight":"700"},
                            ], page_size=10),
                    ]),
                    html.Div(style=card(),children=[
                        html.Div("💡 Wilayas en Sous-Concentration (Zones 0 & I) — Opportunités",
                                 style={"fontWeight":"700","fontSize":"12px","color":C["success"],"marginBottom":"10px"}),
                        html.Div(id="t1-low"),
                    ]),
                ]),
                html.Div(style=card(),children=[
                    html.Div("📋 Recommandations Stratégiques",
                             style={"fontWeight":"700","fontSize":"13px","color":C["primary"],"marginBottom":"12px"}),
                    html.Div(id="t1-reco"),
                ]),
            ]),
        ]),
    ])


@app.callback(
    [Output("t1-kpi-cap","children"), Output("t1-kpi-ratio","children"),
     Output("t1-kpi-polices","children"), Output("t1-donut","figure"),
     Output("t1-bar","figure"), Output("t1-gauge","figure"),
     Output("t1-gauge-alert","children"), Output("t1-gauge-alert","style"),
     Output("t1-hotspot","data"), Output("t1-hotspot","columns"),
     Output("t1-low","children"), Output("t1-reco","children")],
    [Input("f1-annee","value"), Input("f1-wilaya","value"), Input("f1-zone","value")],
)
def update_tab1(annee, wilayas, zones):
    df = DF_POLICIES.copy()
    if annee:   df = df[df["ANNEE"]==annee]
    if wilayas: df = df[df["WILAYA"].isin(wilayas)]
    if zones:   df = df[df["ZONE_RPA"].isin(zones)]

    ct  = df["CAPITAL"].sum()
    c3  = df[df["ZONE_RPA"]=="III"]["CAPITAL"].sum()
    r3  = c3/ct if ct>0 else 0
    n3  = int(df[df["ZONE_RPA"]=="III"]["N_POLICE"].count())

    def kpi(icon, label, val, sub, color=C["primary"]):
        return [html.Div(f"{icon} {label}", style={"fontSize":"11px","color":C["muted"],"fontWeight":"600","textTransform":"uppercase"}),
                html.Div(val, style={"fontSize":"22px","fontWeight":"800","color":color,"margin":"4px 0"}),
                html.Div(sub, style={"fontSize":"11px","color":C["muted"]})]

    kpi1 = kpi("💰","Capital Total Exposé", fmt(ct), f"{len(df):,} polices actives")
    kpi2 = kpi("⚠️","Ratio Vulnérabilité Zone III", f"{r3*100:.1f}%",
               f"{fmt(c3)} en Zone III", C["danger"] if r3>0.20 else C["accent"])
    kpi3 = kpi("📄","Polices en Zone III", f"{n3:,}",
               f"Prime Zone III : {fmt(df[df['ZONE_RPA']=='III']['PRIME'].sum())}", C["zIII"])

    c3v = df[df["ZONE_RPA"]=="III"]["CAPITAL"].sum()
    al_txt  = f"⚠️ SEUIL CRITIQUE DÉPASSÉ — {fmt(c3v)}" if c3v>=SEUIL_CRITIQUE else f"✅ Sous seuil — marge : {fmt(SEUIL_CRITIQUE-c3v)}"
    al_sty  = {"marginTop":"8px","textAlign":"center","fontSize":"12px","fontWeight":"700","borderRadius":"8px","padding":"6px",
               "color":C["danger"],"background":"#fde8e8"} if c3v>=SEUIL_CRITIQUE else \
              {"marginTop":"8px","textAlign":"center","fontSize":"12px","fontWeight":"700","borderRadius":"8px","padding":"6px",
               "color":C["success"],"background":"#d5f5e3"}

    # Hotspot
    grp = (df.groupby("COMMUNE").agg(CAP=("CAPITAL","sum"),NB=("N_POLICE","count"),
            ZONE=("ZONE_RPA",lambda x:x.value_counts().idxmax())).reset_index()
           .nlargest(10,"CAP").reset_index(drop=True))
    grp.index+=1; grp["#"]=grp.index
    grp["CAP_FMT"]=grp["CAP"].apply(fmt)
    ht_data = grp[["#","COMMUNE","ZONE","NB","CAP_FMT"]].rename(
        columns={"COMMUNE":"Commune","ZONE":"Zone RPA","NB":"Nb Polices","CAP_FMT":"Capital Exposé"}).to_dict("records")
    ht_cols = [{"name":c,"id":c} for c in ["#","Commune","Zone RPA","Nb Polices","Capital Exposé"]]

    # Low risk
    low = df[df["ZONE_RPA"].isin(["0","I"])].groupby("WILAYA").agg(CAP=("CAPITAL","sum"),NB=("N_POLICE","count")).reset_index().nlargest(8,"CAP")
    low_items=[]
    for _,r in low.iterrows():
        low_items.append(html.Div(style={"display":"flex","justifyContent":"space-between","alignItems":"center",
                                          "padding":"7px 12px","marginBottom":"5px","background":"#f0faf4",
                                          "borderRadius":"8px","borderLeft":f"4px solid {C['success']}"},
            children=[html.Span(r["WILAYA"],style={"fontWeight":"600","fontSize":"12px","color":C["primary"]}),
                       html.Div([html.Span(fmt(r["CAP"]),style={"fontSize":"12px","color":C["success"],"fontWeight":"700","marginRight":"8px"}),
                                  html.Span(f"{int(r['NB'])} pol.",style={"fontSize":"11px","color":C["muted"]})])]))

    # Recommandations
    recs = compute_recs(df)
    RC   = {"🔴 CRITIQUE":C["danger"],"🟠 VIGILANCE":C["zIIb"],"🟢 MAÎTRISÉ":C["success"],
            "📊 ACCUMULATION":C["secondary"],"💡 OPPORTUNITÉ":"#8e44ad","📋 RÉGLEMENTAIRE":C["primary"]}
    reco_el = [html.Div(style={"marginBottom":"10px","padding":"10px","background":"#f8fafc",
                                "borderRadius":"8px","borderLeft":f"4px solid {RC.get(lv,C['primary'])}"},
                children=[html.Div(lv,style={"fontWeight":"700","fontSize":"12px","color":RC.get(lv,C['primary']),"marginBottom":"3px"}),
                           html.Div(tx,style={"fontSize":"12px","color":C["text"],"lineHeight":"1.5"})]) for lv,tx in recs]

    return kpi1,kpi2,kpi3,g_donut(df),g_bar_stacked(df),g_gauge(df),al_txt,al_sty,ht_data,ht_cols,low_items,reco_el


# ─────────────────────────────────────────────────────────────────────────────
#  ONGLET 2 — LAYOUT & CALLBACKS
# ─────────────────────────────────────────────────────────────────────────────

def _layout_tab2():
    return html.Div(style={"padding":"0 32px"}, children=[

        # Panneau de contrôle
        html.Div(style={"padding":"16px 0 0","display":"flex","gap":"24px","flexWrap":"wrap","alignItems":"flex-end"},children=[
            html.Div([html.Label("Scénario Sismique",style=LABEL),
                      dcc.Dropdown(id="mc-scenario",
                                   options=[{"label":v["label"],"value":k} for k,v in SCENARIOS.items()],
                                   value="S2", clearable=False, style={**DD_STYLE,"minWidth":"420px"})]),
            html.Div([html.Label("Nombre de simulations",style=LABEL),
                      dcc.Dropdown(id="mc-nsim",
                                   options=[{"label":f"{n:,}","value":n} for n in [1_000,5_000,10_000,25_000,50_000]],
                                   value=10_000, clearable=False, style={**DD_STYLE,"width":"140px"})]),
            html.Div([html.Label("Corrélation intra-zone (ρ)",style=LABEL),
                      html.Div(dcc.Slider(id="mc-rho",min=0,max=0.9,step=0.1,value=0.4,
                                          marks={i/10:str(round(i/10,1)) for i in range(0,10,2)},
                                          tooltip={"placement":"bottom","always_visible":False}),
                               style={"width":"220px"})]),
            html.Button("▶  Lancer la Simulation", id="mc-run",
                        style={"background":C["accent"],"color":"#fff","border":"none","borderRadius":"8px",
                               "padding":"10px 24px","fontWeight":"700","fontSize":"13px","cursor":"pointer",
                               "boxShadow":"0 2px 8px rgba(232,160,32,0.4)"}),
        ]),

        # Info scénario
        html.Div(id="mc-scenario-info", style={"marginTop":"12px"}),

        # Loading + contenu
        dcc.Loading(type="circle", children=[
            html.Div(id="mc-kpis",    style={"marginTop":"12px"}),
            html.Div(id="mc-charts",  style={"marginTop":"12px"}),
            html.Div(id="mc-pml",     style={"marginTop":"12px"}),
        ]),

        # Méthodologie
        html.Div(style={**card(),"marginTop":"12px","marginBottom":"24px","background":"#f0f4fa",
                        "borderLeft":f"4px solid {C['primary']}"},children=[
            html.Div("📐 Méthodologie — Modèle Monte Carlo",
                     style={"fontWeight":"700","color":C["primary"],"fontSize":"13px","marginBottom":"8px"}),
            html.Div([
                html.Span("① Exposition : ",style={"fontWeight":"700"}),
                "117 341 polices agrégées en 149 cellules (Zone × Type × Wilaya). ",
                html.Span("② Vulnérabilité : ",style={"fontWeight":"700"}),
                "Taux de dommage β(α,β) calibré HAZUS-MH / RPA99. ",
                html.Span("③ Corrélation : ",style={"fontWeight":"700"}),
                "Copule Gaussienne intra-zone : DR_i = F⁻¹_β(Φ(√ρ·Z_zone + √(1-ρ)·Z_i)). ",
                html.Span("④ Perte : ",style={"fontWeight":"700"}),
                "L = Σ Exposition_i × DR_i. ",
                html.Span("⑤ Métriques : ",style={"fontWeight":"700"}),
                "E[L], VaR(p), TVaR(p), Courbe d'Excédence de Probabilité.",
            ],style={"fontSize":"12px","color":C["text"],"lineHeight":"1.8"}),
        ]),

        dcc.Store(id="mc-store"),
    ])


@app.callback(
    Output("mc-store","data"),
    Input("mc-run","n_clicks"),
    State("mc-scenario","value"),
    State("mc-nsim","value"),
    State("mc-rho","value"),
    prevent_initial_call=False,
)
def run_simulation(_, scenario_id, n_sim, rho):
    res = run_mc(DF_CELLS, scenario_id, n_sim=n_sim or 10_000, rho=rho or 0.4)
    if "error" in res: return {"error": res["error"]}
    return dict(
        scenario_id=res["scenario_id"], n_sim=res["n_sim"], rho=res["rho"],
        el=res["el"], std=res["std"], max_loss=res["max_loss"], cap_total=res["cap_total"],
        var_levels={str(k):v for k,v in res["var_levels"].items()},
        tvar_levels={str(k):v for k,v in res["tvar_levels"].items()},
        pml_levels={str(k):v for k,v in res["pml_levels"].items()},
        total_losses_list=res["total_losses"].tolist(),
        zone_losses_full={z:a.tolist() for z,a in res["zone_losses"].items()},
        type_losses_full={t:a.tolist() for t,a in res["type_losses"].items()},
    )


@app.callback(
    [Output("mc-scenario-info","children"),
     Output("mc-kpis","children"),
     Output("mc-charts","children"),
     Output("mc-pml","children")],
    Input("mc-store","data"),
)
def display_mc(data):
    placeholder = html.Div("Configurez les paramètres et cliquez sur ▶ Lancer la Simulation.",
                            style={**card(),"color":C["muted"],"textAlign":"center",
                                   "fontSize":"14px","padding":"40px"})
    if not data or "error" in data:
        return html.Div(), html.Div(), placeholder, html.Div()

    scen   = SCENARIOS[data["scenario_id"]]
    tl     = np.array(data["total_losses_list"])
    el     = data["el"]; std = data["std"]
    cap    = data["cap_total"]
    var_l  = {float(k):v for k,v in data["var_levels"].items()}
    pml_l  = {int(k):v for k,v in data["pml_levels"].items()}
    tvar99 = data["tvar_levels"]["99"]
    bc     = {"MODÉRÉ":C["zIIb"],"SIGNIFICATIF":C["accent"],"CATASTROPHIQUE":C["danger"]}.get(scen["badge"],C["primary"])

    # Scénario info
    info = html.Div(style={**card(),"background":"#f0f4fa","borderLeft":f"4px solid {scen['color']}",
                            "display":"flex","gap":"16px","alignItems":"center"},children=[
        html.Div(scen["badge"],style={"background":bc,"color":"#fff","fontWeight":"800",
                                       "padding":"4px 12px","borderRadius":"20px","fontSize":"11px","whiteSpace":"nowrap"}),
        html.Div([html.Div(scen["label"],style={"fontWeight":"700","fontSize":"13px","color":C["primary"]}),
                  html.Div(scen["desc"], style={"fontSize":"11px","color":C["muted"],"marginTop":"2px"})]),
        html.Div([html.Div("Période de retour",style={"fontSize":"10px","color":C["muted"]}),
                  html.Div(scen["period"],style={"fontWeight":"700","color":scen["color"],"fontSize":"13px"})],
                 style={"marginLeft":"auto","textAlign":"right","whiteSpace":"nowrap"}),
    ])

    # KPIs
    def kpi(icon, label, val, sub, color=C["primary"]):
        return html.Div(style={**card(),"flex":"1","minWidth":"180px"},children=[
            html.Div(f"{icon}  {label}",style={"fontSize":"11px","color":C["muted"],"fontWeight":"600","textTransform":"uppercase"}),
            html.Div(val,style={"fontSize":"22px","fontWeight":"800","color":color,"margin":"4px 0"}),
            html.Div(sub,style={"fontSize":"11px","color":C["muted"]}),
        ])

    lr  = el/cap*100 if cap>0 else 0
    cv  = std/el if el>0 else 0
    kpis = html.Div(style={"display":"flex","gap":"14px","flexWrap":"wrap"},children=[
        kpi("💰","Perte Espérée E[L]",   fmt(el),   f"Taux de perte : {lr:.2f}%", C["primary"]),
        kpi("📊","VaR 95%",              fmt(var_l[95]), f"σ = {fmt(std)}",         C["accent"]),
        kpi("⚠️","VaR 99%",             fmt(var_l[99]), f"TVaR 99% = {fmt(tvar99)}",C["danger"]),
        kpi("🔴","Perte Max Simulée",    fmt(data["max_loss"]), f"N={data['n_sim']:,} | ρ={data['rho']}", C["zIII"]),
        kpi("📈","Coeff. de Variation",  f"{cv:.2f}", "σ/E[L] — dispersion",       C["secondary"]),
    ])

    # Graphiques
    zl = {z: np.array(a) for z, a in data["zone_losses_full"].items()}
    tyl= {t: np.array(a) for t, a in data["type_losses_full"].items()}
    charts = html.Div([
        html.Div(style={"display":"grid","gridTemplateColumns":"1.3fr 1fr","gap":"14px","marginBottom":"14px"},children=[
            html.Div(style=card(),children=[dcc.Graph(figure=g_histogram(tl,var_l,el),config={"displayModeBar":False})]),
            html.Div(style=card(),children=[dcc.Graph(figure=g_exceedance(tl),config={"displayModeBar":False})]),
        ]),
        html.Div(style={"display":"grid","gridTemplateColumns":"1fr 1fr","gap":"14px"},children=[
            html.Div(style=card(),children=[dcc.Graph(figure=g_zone_contrib(zl),config={"displayModeBar":False})]),
            html.Div(style=card(),children=[dcc.Graph(figure=g_type_contrib(tyl),config={"displayModeBar":False})]),
        ]),
    ])

    # Table PML
    pdf = pml_df(pml_l, cap)
    pml = html.Div(style={**card(),"marginBottom":"0"},children=[
        html.Div("📋 Profil de Perte Maximale Possible (PMP) par Période de Retour",
                 style={"fontWeight":"700","color":C["primary"],"fontSize":"13px","marginBottom":"12px",
                        "borderLeft":f"4px solid {C['accent']}","paddingLeft":"10px"}),
        dash_table.DataTable(
            data=pdf.to_dict("records"),
            columns=[{"name":c,"id":c} for c in pdf.columns],
            style_table={"overflowX":"auto"},
            style_header={"backgroundColor":C["primary"],"color":"white","fontWeight":"700","fontSize":"12px","textAlign":"center"},
            style_cell={"textAlign":"center","fontSize":"12px","padding":"10px 16px",
                        "fontFamily":"'Segoe UI', sans-serif","border":"1px solid #eee"},
            style_data_conditional=[
                {"if":{"row_index":"odd"},"backgroundColor":"#f8fafc"},
                {"if":{"filter_query":'{Période de Retour} = "475 ans"'},
                 "backgroundColor":"#fde8e8","fontWeight":"700","color":C["danger"]},
                {"if":{"filter_query":'{Période de Retour} = "975 ans"'},
                 "backgroundColor":"#fde8e8","fontWeight":"700","color":C["danger"]},
            ],
        ),
        html.Div("⚠️ Seuil NDE RPA99 = 475 ans — exigence réglementaire minimale pour ouvrages catégorie II/III.",
                 style={"fontSize":"11px","color":C["muted"],"marginTop":"10px","fontStyle":"italic"}),
    ])

    return info, kpis, charts, pml


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 9 — LANCEMENT
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 65)
    print("  CATNAT Dashboard Unifié — Exposition + Monte Carlo")
    print("  Ouvrir : http://127.0.0.1:8050")
    print("=" * 65)
    app.run(debug=True, host="0.0.0.0", port=8050)
