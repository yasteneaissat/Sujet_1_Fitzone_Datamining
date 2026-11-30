import numpy as np
import pandas as pd

from fitzone.hypotheses import NOMBRE_VOISINS
from fitzone.outils import auc_validation_croisee, creer_variables_resiliation, taux_par_groupe

COLONNES_A_COMPARER = [
    "anciennete_mois", "prix_mensuel_eur", "distance_km", "visites_par_mois",
    "seances_coaching", "reclamations", "surface_m2", "nb_coachs",
]
COLONNES_CORRELATION = [
    "anciennete_mois", "prix_mensuel_eur", "distance_km", "visites_par_mois",
    "seances_coaching", "reclamations", "resilie",
]
TRANCHES = {
    "tranche_anciennete": ("anciennete_mois", [0, 6, 12, 24, 48, np.inf],
                           ["0-6", "6-12", "12-24", "24-48", "48+"]),
    "tranche_visites": ("visites_par_mois", [0, 9, 13, 17, 21, np.inf],
                        ["0-8", "9-12", "13-16", "17-20", "21+"]),
    "tranche_distance": ("distance_km", [0, 1, 2, 3, 5, 8, np.inf],
                         ["0-1", "1-2", "2-3", "3-5", "5-8", "8+"]),
    "niveau_visites": ("visites_par_mois", [0, 13, 17, np.inf], ["0-12", "13-16", "17+"]),
}


def ajouter_tranches(donnees):
    donnees = donnees.copy()
    for nouvelle, (colonne, bornes, noms) in TRANCHES.items():
        donnees[nouvelle] = pd.cut(donnees[colonne], bornes, labels=noms, right=False)
    return donnees


def taux_croise(donnees, lignes, colonnes):
    return donnees.pivot_table(index=lignes, columns=colonnes, values="resilie",
                               aggfunc="mean", observed=True)


def afficher(titre, tableau):
    print(f"\n--- {titre} ---")
    print(tableau)


def analyser_q1(donnees):
    taux_global = donnees["resilie"].mean()

    comparaison = donnees.groupby("a_resilie")[COLONNES_A_COMPARER].mean().T
    comparaison["ecart_partants_moins_restants"] = comparaison["oui"] - comparaison["non"]
    afficher("Q1 - Moyennes des partants et des restants", comparaison.round(2))

    prix_a_formule_egale = donnees.pivot_table(index="formule", columns="a_resilie",
                                               values="prix_mensuel_eur", aggfunc="mean")
    prix_a_formule_egale["ecart_partants_moins_restants"] = (
        prix_a_formule_egale["oui"] - prix_a_formule_egale["non"])
    afficher("Q1 - Prix à formule égale", prix_a_formule_egale.round(2))

    par_creneau = taux_par_groupe(donnees, "creneau_habituel")
    par_formule = taux_par_groupe(donnees, "formule")
    par_anciennete = taux_par_groupe(donnees, "tranche_anciennete")
    par_visites = taux_par_groupe(donnees, "tranche_visites")
    par_reclamations = taux_par_groupe(donnees, "reclamations")
    for tableau, titre in [
        (par_creneau, "créneau"), (par_formule, "formule"), (par_anciennete, "ancienneté (mois)"),
        (par_visites, "visites par mois"), (par_reclamations, "réclamations"),
    ]:
        afficher(f"Q1 - Résiliation par {titre}", tableau.round(3))

    correlations = donnees[COLONNES_CORRELATION].corr()
    afficher("Q1 - Corrélations avec la résiliation", correlations["resilie"].round(2))
    correlation_max = correlations["resilie"].drop("resilie").abs().max()

    taux_reclam = par_reclamations["taux_resiliation"]
    taux_anciennete = par_anciennete["taux_resiliation"]
    facteur_anciennete = taux_anciennete.loc["0-6"] / taux_anciennete.loc["48+"]
    ecart_prix_max = prix_a_formule_egale["ecart_partants_moins_restants"].abs().max()
    return [
        f"Q1 - Taux global de résiliation : {taux_global:.1%}.",
        f"  Théorie « soir » : le soir part à {par_creneau.loc['soir', 'taux_resiliation']:.1%}, "
        "autant que la moyenne -> FAUX.",
        f"  Théorie « prix » : à formule égale, partants et restants paient le même prix "
        f"(écart de {ecart_prix_max:.2f} EUR au plus). Ce qui compte, c'est la FORMULE : "
        f"Essentiel {par_formule.loc['Essentiel', 'taux_resiliation']:.1%}, "
        f"Confort {par_formule.loc['Confort', 'taux_resiliation']:.1%}, "
        f"Premium {par_formule.loc['Premium', 'taux_resiliation']:.1%}.",
        f"  Ancienneté : {taux_anciennete.loc['0-6']:.1%} de départs avant 6 mois, "
        f"{taux_anciennete.loc['48+']:.1%} après 4 ans.",
        f"  Fréquentation : {par_visites.loc['9-12', 'taux_resiliation']:.1%} à 9-12 visites, "
        f"{par_visites.loc['21+', 'taux_resiliation']:.1%} au-delà de 20.",
        f"  Réclamations : {taux_reclam.loc[0]:.1%} sans, {taux_reclam.loc[1]:.1%} avec une, "
        f"{taux_reclam.loc[2]:.1%} avec deux.",
        f"  Piège : aucune corrélation avec la cible ne dépasse {correlation_max:.2f} en valeur "
        f"absolue, alors que le taux varie d'un facteur {facteur_anciennete:.0f} entre la "
        "première et la dernière tranche d'ancienneté.",
    ]


def analyser_q2(donnees):
    par_distance = taux_par_groupe(donnees, "tranche_distance")
    afficher("Q2 - Résiliation par distance (km)", par_distance.round(3))
    afficher("Q2 - Distance à formule égale", taux_croise(donnees, "formule", "tranche_distance").round(3))
    afficher("Q2 - Distance à fréquentation égale",
             taux_croise(donnees, "niveau_visites", "tranche_distance").round(3))

    variables = creer_variables_resiliation(donnees)
    cible = donnees["resilie"]
    modeles = {
        "distance seule": variables[["distance_km"]],
        "toutes les variables": variables,
        "toutes sauf la distance": variables.drop(columns="distance_km"),
    }
    aucs = pd.DataFrame(
        {nom: auc_validation_croisee(colonnes, cible, NOMBRE_VOISINS) for nom, colonnes in modeles.items()},
        index=["auc_moyenne", "ecart_type"],
    ).T
    aucs.loc["hasard"] = [0.5, 0.0]
    afficher("Q2 - AUC des kNN avec et sans la distance", aucs.round(3))

    taux_distance = par_distance["taux_resiliation"]
    seule, complet, sans = (aucs.loc[nom] for nom in modeles)
    return [
        f"Q2 - En univarié la distance compte : {taux_distance.loc['0-1']:.1%} de départs "
        f"à moins d'1 km, {taux_distance.loc['5-8']:.1%} entre 5 et 8 km.",
        f"  Mais seule, elle classe à peine mieux que le hasard : AUC {seule['auc_moyenne']:.3f} "
        f"± {seule['ecart_type']:.3f} (hasard : 0,5). Retirée du modèle complet, l'AUC passe de "
        f"{complet['auc_moyenne']:.3f} à {sans['auc_moyenne']:.3f}, un écart plus petit que "
        f"l'écart-type ({complet['ecart_type']:.3f}) -> elle n'explique pas tout.",
    ]


def analyser_q1_q2(donnees):
    donnees = ajouter_tranches(donnees)
    resume = analyser_q1(donnees) + analyser_q2(donnees)
    print("\n=== RÉPONSES Q1-Q2 ===")
    for ligne in resume:
        print(ligne)
    return resume

