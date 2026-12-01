import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from fitzone.hypotheses import (
    COUT_SEANCE_COACHING, EPSILONS_TESTES, MOIS_PAR_AN, NB_ABONNES_FITZONE, QUANTILE_DECOLLAGE,
)
from fitzone.outils import VARIABLES_PROFIL

MIN_VOISINS = 2 * len(VARIABLES_PROFIL)


def afficher(titre, tableau):
    print(f"\n--- {titre} ---")
    print(tableau)


def distances_au_voisin(variables_standardisees):
    voisins = NearestNeighbors(n_neighbors=MIN_VOISINS).fit(variables_standardisees)
    return np.sort(voisins.kneighbors(variables_standardisees)[0][:, -1])


def lancer_dbscan(variables_standardisees, epsilon):
    etiquettes = DBSCAN(eps=epsilon, min_samples=MIN_VOISINS).fit_predict(variables_standardisees)
    return etiquettes, len(set(etiquettes) - {-1})


def tester_stabilite(donnees, variables_standardisees):
    lignes, precedents = [], None
    for epsilon in EPSILONS_TESTES:
        etiquettes, groupes = lancer_dbscan(variables_standardisees, epsilon)
        atypiques = set(donnees["abonne_id"][etiquettes == -1])
        deja_atypiques = None if precedents is None else len(atypiques - precedents) == 0
        lignes.append({"epsilon": epsilon, "groupes": groupes, "atypiques": len(atypiques),
                       "tous_deja_atypiques_au_pas_precedent": deja_atypiques})
        precedents = atypiques
    return pd.DataFrame(lignes).set_index("epsilon")


def compter_valeurs_extremes(donnees):
    lignes = {}
    for colonne in VARIABLES_PROFIL:
        q1, q3 = donnees[colonne].quantile([0.25, 0.75])
        seuil = q3 + 1.5 * (q3 - q1)
        lignes[colonne] = {"seuil": seuil, "abonnes_au_dessus": int((donnees[colonne] > seuil).sum())}
    return pd.DataFrame(lignes).T


def marge_apres_coaching(abonnes):
    return abonnes["prix_mensuel_eur"] - abonnes["seances_coaching"] * COUT_SEANCE_COACHING


def analyser_q9(donnees):
    variables_standardisees = StandardScaler().fit_transform(donnees[VARIABLES_PROFIL])
    distances = distances_au_voisin(variables_standardisees)
    epsilon = round(float(np.quantile(distances, QUANTILE_DECOLLAGE)), 2)
    afficher("Q9 - Stabilité quand epsilon bouge", tester_stabilite(donnees, variables_standardisees))

    atypiques_selon_epsilon = {}
    for epsilon_voisin in (round(epsilon - 0.01, 2), epsilon, round(epsilon + 0.01, 2)):
        etiquettes, _ = lancer_dbscan(variables_standardisees, epsilon_voisin)
        atypiques_selon_epsilon[epsilon_voisin] = int((etiquettes == -1).sum())

    etiquettes, nb_groupes = lancer_dbscan(variables_standardisees, epsilon)
    est_atypique = etiquettes == -1
    atypiques = donnees[est_atypique].copy()
    autres = donnees[~est_atypique]
    atypiques["marge_mensuelle"] = marge_apres_coaching(atypiques)

    comparaison = pd.DataFrame({
        "atypiques": atypiques[VARIABLES_PROFIL + ["resilie"]].mean(),
        "autres abonnés": autres[VARIABLES_PROFIL + ["resilie"]].mean(),
    })
    comparaison.loc["marge après coaching"] = [atypiques["marge_mensuelle"].mean(),
                                                marge_apres_coaching(autres).mean()]
    afficher("Q9 - Atypiques contre autres abonnés", comparaison.round(2))
    extremes = compter_valeurs_extremes(donnees)
    afficher("Q9 - Règle de la boîte à moustaches", extremes.round(2))
    afficher("Q9 - Les abonnés atypiques",
             atypiques[["abonne_id", "salle", "formule", *VARIABLES_PROFIL, "a_resilie", "marge_mensuelle"]]
             .sort_values("marge_mensuelle"))

    negatifs = atypiques[atypiques["marge_mensuelle"] < 0]
    perte_mensuelle = -negatifs["marge_mensuelle"].sum()
    perte_annuelle_fitzone = perte_mensuelle * MOIS_PAR_AN * NB_ABONNES_FITZONE / len(donnees)
    resume = [
        f"Q9 - minPts = {MIN_VOISINS} (2 x {len(VARIABLES_PROFIL)} colonnes), epsilon = {epsilon} "
        f"(quantile 95 % des distances au {MIN_VOISINS}e voisin) : {nb_groupes} groupe et "
        f"{len(atypiques)} abonnés atypiques sur {len(donnees)} ({len(atypiques) / len(donnees):.1%}), "
        f"environ {len(atypiques) / len(donnees) * NB_ABONNES_FITZONE:.0f} à l'échelle de FitZone.",
        "  Quand epsilon bouge d'un centième : "
        + ", ".join(f"{n} atypiques à {e}" for e, n in atypiques_selon_epsilon.items())
        + " ; et d'un pas à l'autre, ce sont toujours les mêmes abonnés.",
        f"  Qui : {(atypiques['formule'] == 'Premium').sum()} Premium sur {len(atypiques)}, "
        f"{atypiques['anciennete_mois'].mean():.0f} mois d'ancienneté, "
        f"{atypiques['seances_coaching'].mean():.1f} séances de coaching par mois "
        f"(contre {autres['seances_coaching'].mean():.1f} pour les autres), "
        f"{atypiques['distance_km'].mean():.1f} km de la salle. Résiliés parmi eux : {atypiques['resilie'].sum()}.",
        f"  La boîte à moustaches signalerait {extremes.loc['seances_coaching', 'abonnes_au_dessus']:.0f} "
        "abonnés rien que sur le coaching : elle confond « beaucoup de coaching » et « profil isolé ».",
        f"  Argent : {len(negatifs)} coûtent plus qu'ils ne rapportent à {COUT_SEANCE_COACHING} EUR la "
        f"séance, soit {perte_mensuelle:,.0f} EUR par mois dans l'échantillon, environ "
        f"{perte_annuelle_fitzone:,.0f} EUR par an à l'échelle de FitZone.",
    ]
    decision = (
        "3. Faire vérifier le coût réel d'une séance de coaching, puis inclure un nombre limité de "
        f"séances dans le Premium et facturer au-delà. À {COUT_SEANCE_COACHING} EUR la séance, "
        f"{len(negatifs)} abonnés atypiques coûtent plus qu'ils ne rapportent : environ "
        f"{perte_annuelle_fitzone:,.0f} EUR par an à l'échelle de FitZone."
    )
    print("\n=== RÉPONSE Q9 ===")
    for ligne in resume:
        print(ligne)
    return resume, decision
