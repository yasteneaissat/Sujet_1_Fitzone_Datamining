import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from fitzone.hypotheses import GRAINE, PART_TEST

FORMULES = ["Essentiel", "Premium"]
CRENEAUX = ["midi", "soir", "variable", "non renseigné"]
VARIABLES_COMPORTEMENT = ["anciennete_mois", "seances_coaching", "reclamations"]
EXEMPLES_NOUVEAUX_ABONNES = pd.DataFrame([
    {"formule": "Essentiel", "creneau_habituel": "matin", "distance_km": 3},
    {"formule": "Confort", "creneau_habituel": "soir", "distance_km": 2},
    {"formule": "Premium", "creneau_habituel": "soir", "distance_km": 2},
])


def variables_inscription(donnees):
    variables = pd.DataFrame(index=donnees.index)
    for formule in FORMULES:
        variables[f"formule_{formule}"] = (donnees["formule"] == formule).astype(int)
    for creneau in CRENEAUX:
        variables[f"creneau_{creneau}"] = (donnees["creneau_habituel"] == creneau).astype(int)
    variables["distance_km"] = donnees["distance_km"]
    return variables


def variables_explicatives(donnees):
    variables = variables_inscription(donnees)
    for colonne in VARIABLES_COMPORTEMENT:
        variables[colonne] = donnees[colonne]
    return variables


def afficher(titre, tableau):
    print(f"\n--- {titre} ---")
    print(tableau)


def mesurer(vrai, predit):
    return {
        "rmse": mean_squared_error(vrai, predit) ** 0.5,
        "mae": mean_absolute_error(vrai, predit),
        "r2": r2_score(vrai, predit),
    }


def entrainer_et_noter(variables, cible):
    x_app, x_test, y_app, y_test = train_test_split(
        variables, cible, test_size=PART_TEST, random_state=GRAINE)
    modele = LinearRegression().fit(x_app, y_app)
    predictions_test = modele.predict(x_test)
    residus = y_test - predictions_test
    return {
        "modele": modele,
        "apprentissage": mesurer(y_app, modele.predict(x_app)),
        "test": mesurer(y_test, predictions_test),
        "moyenne": mesurer(y_test, [y_app.mean()] * len(y_test)),
        "predictions_test": predictions_test,
        "residus": residus,
        "bornes_95": np.quantile(residus, [0.025, 0.975]),
    }


def verifier_redondance_prix(donnees):
    tableau = donnees.groupby("formule")["prix_mensuel_eur"].agg(["min", "mean", "max"])
    afficher("Q3 - Prix par formule", tableau.round(1))


def apport_de_chaque_variable(variables, cible, r2_complet):
    groupes = {
        "formule": [c for c in variables if c.startswith("formule_")],
        "creneau_habituel": [c for c in variables if c.startswith("creneau_")],
        "distance_km": ["distance_km"],
    }
    for colonne in VARIABLES_COMPORTEMENT:
        groupes[colonne] = [colonne]
    pertes = {}
    for nom, colonnes in groupes.items():
        r2_sans = entrainer_et_noter(variables.drop(columns=colonnes), cible)["test"]["r2"]
        pertes[nom] = r2_complet - r2_sans
    return pd.Series(pertes, name="r2_perdu_si_retiree").sort_values(ascending=False)


def analyser_q3_q4(donnees):
    verifier_redondance_prix(donnees)
    cible = donnees["visites_par_mois"]

    inscription = variables_inscription(donnees)
    q3 = entrainer_et_noter(inscription, cible)
    explicatif = variables_explicatives(donnees)
    q4 = entrainer_et_noter(explicatif, cible)
    reference = q3["moyenne"]

    metriques = pd.DataFrame({
        "moyenne pour tous (test)": reference,
        "Q3 inscription (apprentissage)": q3["apprentissage"],
        "Q3 inscription (test)": q3["test"],
        "Q4 explicatif (apprentissage)": q4["apprentissage"],
        "Q4 explicatif (test)": q4["test"],
    }).T
    afficher("Q3-Q4 - Mesures d'erreur", metriques.round(3))

    coefficients_q3 = pd.Series(q3["modele"].coef_, index=inscription.columns)
    coefficients_q3["constante"] = q3["modele"].intercept_
    afficher("Q3 - Coefficients (visites)", coefficients_q3.round(2))
    coefficients_q4 = pd.Series(q4["modele"].coef_, index=explicatif.columns)
    afficher("Q4 - Coefficients (visites)", coefficients_q4.round(2))

    apports = apport_de_chaque_variable(explicatif, cible, q4["test"]["r2"])
    afficher("Q4 - R² perdu si on retire chaque variable", apports.round(3))

    marges = pd.DataFrame({"Q3 inscription": q3["bornes_95"], "Q4 explicatif": q4["bornes_95"]},
                          index=["borne_basse_95", "borne_haute_95"]).T
    afficher("Q4 - Marges d'erreur (95 % des abonnés du test)", marges.round(1))

    exemples = EXEMPLES_NOUVEAUX_ABONNES.copy()
    exemples["visites_prevues"] = q3["modele"].predict(variables_inscription(exemples))
    exemples["de"] = exemples["visites_prevues"] + q3["bornes_95"][0]
    exemples["a"] = exemples["visites_prevues"] + q3["bornes_95"][1]
    afficher("Q3 - Exemples de prévisions pour de nouveaux inscrits", exemples.round(1))

    baisse_erreur = 1 - q3["test"]["rmse"] / reference["rmse"]
    resume = [
        f"Q3 - Avec formule, créneau et distance : erreur type {q3['test']['rmse']:.2f} visites "
        f"contre {reference['rmse']:.2f} en donnant la moyenne à tous (-{baisse_erreur:.0%}), "
        f"R² test {q3['test']['r2']:.2f}.",
        f"  Premium {coefficients_q3['formule_Premium']:+.1f} visites, Essentiel "
        f"{coefficients_q3['formule_Essentiel']:+.1f} (par rapport à Confort) ; soir "
        f"{coefficients_q3['creneau_soir']:+.1f} (par rapport au matin) ; "
        f"{coefficients_q3['distance_km']:+.2f} visite par km.",
        f"Q4 - Avec aussi le comportement : R² test {q4['test']['r2']:.2f}, erreur type "
        f"{q4['test']['rmse']:.2f}. Variable dont la fréquentation dépend le plus : "
        f"{apports.index[0]} (R² perdu si on la retire : {apports.iloc[0]:.2f}), "
        f"puis {apports.index[1]} ({apports.iloc[1]:.2f}).",
        f"  Marge d'erreur (95 % des abonnés du test) : de {q3['bornes_95'][0]:.1f} à "
        f"+{q3['bornes_95'][1]:.1f} visites pour un nouvel inscrit, de "
        f"{q4['bornes_95'][0]:.1f} à +{q4['bornes_95'][1]:.1f} pour un abonné déjà connu.",
    ]
    print("\n=== RÉPONSES Q3-Q4 ===")
    for ligne in resume:
        print(ligne)
    return resume
