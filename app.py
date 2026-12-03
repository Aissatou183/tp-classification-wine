import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, f1_score)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="TP Classification - Wine", page_icon="🍷", layout="wide")


# ---------- Données ----------
@st.cache_data
def charger():
    wine = load_wine(as_frame=True)
    return wine.data, wine.target, list(wine.target_names)


X, y, noms_classes = charger()

# 2. Découpage adapté : stratifié (classes déséquilibrées : 59 / 71 / 48)
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)


# ---------- Modèles + réglage par validation croisée ----------
@st.cache_resource
def entrainer():
    grilles = {
        "k-NN": (
            make_pipeline(StandardScaler(), KNeighborsClassifier()),
            {"kneighborsclassifier__n_neighbors": [1, 3, 5, 7, 9, 11, 15]},
        ),
        "Forêt aléatoire": (
            RandomForestClassifier(random_state=0),
            {"n_estimators": [50, 100, 200], "max_depth": [None, 3, 5]},
        ),
        "Régression logistique": (
            make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
            {"logisticregression__C": [0.01, 0.1, 1, 10, 100]},
        ),
    }
    resultats = {}
    for nom, (modele, grille) in grilles.items():
        gs = GridSearchCV(modele, grille, cv=5, scoring="f1_macro")
        gs.fit(X_tr, y_tr)
        p = gs.predict(X_te)
        resultats[nom] = {
            "gs": gs,
            "pred": p,
            "cv": gs.best_score_,
            "acc": accuracy_score(y_te, p),
            "f1": f1_score(y_te, p, average="macro"),
        }
    return resultats


res = entrainer()

# ---------- Interface ----------
st.title("🍷 TP Classification – Jeu de données Wine")
st.caption("Université Assane Seck de Ziguinchor · Master 2 Génie logiciel · Étape 10")

onglets = st.tabs(
    ["1. Exploration", "2. Comparaison", "3. Évaluation finale", "4. Prédire un vin", "5. Justification"]
)

# 1. Exploration
with onglets[0]:
    st.subheader("Exploration rapide")
    c1, c2, c3 = st.columns(3)
    c1.metric("Vins", X.shape[0])
    c2.metric("Variables", X.shape[1])
    c3.metric("Valeurs manquantes", int(X.isna().sum().sum()))

    st.write("**Répartition des classes**")
    comptes = y.map(dict(enumerate(noms_classes))).value_counts()
    st.bar_chart(comptes)
    st.write(
        f"Les classes ne sont pas parfaitement équilibrées "
        f"({', '.join(f'{k} : {v}' for k, v in comptes.items())}) : on utilise `stratify=y`."
    )

    st.write("**Échelles des variables** (describe)")
    st.dataframe(X.describe().T[["min", "max", "mean", "std"]])
    st.info(
        "Les échelles sont très différentes (ex. `proline` ≈ 300–1700, `hue` ≈ 0,5–1,7) : "
        "la standardisation est indispensable pour k-NN et la régression logistique."
    )
    with st.expander("Aperçu des données"):
        st.dataframe(X.head(10))

# 2. Comparaison
with onglets[1]:
    st.subheader("Trois modèles, hyperparamètre réglé par validation croisée (5 plis, F1 macro)")
    tableau = pd.DataFrame(
        {
            nom: {
                "Meilleurs paramètres": str(
                    {k.split("__")[-1]: v for k, v in r["gs"].best_params_.items()}
                ),
                "F1 macro (CV, entraînement)": round(r["cv"], 3),
                "Exactitude (test)": round(r["acc"], 3),
                "F1 macro (test)": round(r["f1"], 3),
            }
            for nom, r in res.items()
        }
    ).T
    st.dataframe(tableau, use_container_width=True)

    st.write("**Effet de k sur le k-NN (validation croisée)**")
    cv = res["k-NN"]["gs"].cv_results_
    st.line_chart(
        pd.DataFrame(
            {"F1 macro (CV)": cv["mean_test_score"]},
            index=[p["kneighborsclassifier__n_neighbors"] for p in cv["params"]],
        )
    )

# 3. Évaluation finale
with onglets[2]:
    st.subheader("Évaluation finale sur le jeu de test")
    choix = st.selectbox("Modèle", list(res.keys()), index=0)
    r = res[choix]
    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots()
        ConfusionMatrixDisplay.from_predictions(
            y_te, r["pred"], display_labels=noms_classes, ax=ax, cmap="Blues"
        )
        st.pyplot(fig)
    with col2:
        st.text(classification_report(y_te, r["pred"], target_names=noms_classes, digits=3))
        st.metric("F1 macro (test)", f"{r['f1']:.3f}")

# 4. Prédiction
with onglets[3]:
    st.subheader("Prédire la classe d'un vin")
    choix_p = st.selectbox("Modèle utilisé", list(res.keys()), key="pred_model")
    cols = st.columns(4)
    saisie = {}
    for i, c in enumerate(X.columns):
        with cols[i % 4]:
            saisie[c] = st.number_input(
                c,
                min_value=float(X[c].min()),
                max_value=float(X[c].max()),
                value=float(X[c].median()),
                format="%.3f",
            )
    if st.button("Prédire"):
        ligne = pd.DataFrame([saisie])
        modele = res[choix_p]["gs"].best_estimator_
        classe = int(modele.predict(ligne)[0])
        st.success(f"Classe prédite : **{noms_classes[classe]}**")
        if hasattr(modele, "predict_proba"):
            proba = modele.predict_proba(ligne)[0]
            st.bar_chart(pd.Series(proba, index=noms_classes))

# 5. Justification
with onglets[4]:
    st.subheader("Justification des choix")
    st.markdown(
        """
**Prétraitement.** Aucune valeur manquante, mais les variables ont des échelles très
différentes. J'utilise `StandardScaler` dans un `Pipeline` pour k-NN et la régression
logistique : la moyenne et l'écart-type sont appris sur l'entraînement seulement (pas de
fuite de données). La forêt n'en a pas besoin.

**Découpage.** 70 % / 30 % avec `stratify=y` et `random_state=42`, car les 3 classes
n'ont pas la même taille.

**Modèles.** k-NN (réglage de k), régression logistique (réglage de C) et forêt aléatoire
(réglage de `n_estimators` et `max_depth`), chacun réglé par `GridSearchCV` à 5 plis sur
l'entraînement uniquement. Le test n'est utilisé qu'une fois, à la fin.

**Métrique.** Il y a 3 classes et elles sont un peu déséquilibrées : j'utilise le
**F1 macro** (moyenne du F1 de chaque classe), plus informatif que l'exactitude seule.

**Limite.** Seulement 178 vins : le jeu de test contient ~54 exemples, donc un seul vin
mal classé change sensiblement le score. Les résultats sont à interpréter avec prudence.
"""
    )
