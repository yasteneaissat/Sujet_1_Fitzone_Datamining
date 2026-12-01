import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from fitzone.hypotheses import (
    GRAINE, MOIS_GAGNES, NB_APPELS, NB_FINS_ENGAGEMENT, NOMBRE_VOISINS, PART_APPELEE,
    PART_TEST, VALEURS_K_TESTEES,
)
from fitzone.outils import (
    VALIDATION_CROISEE, auc_validation_croisee, creer_modele_knn, creer_variables_resiliation,
    gain_campagne_appels, mesurer_appels,
)

COLONNE_GAIN = f"gain sur {MOIS_GAGNES} mois (EUR)"
COLONNES_PROFIL_APPEL = [
    "anciennete_mois", "visites_par_mois", "reclamations", "seances_coaching",
    "distance_km", "prix_mensuel_eur",
]


def afficher(titre, tableau):
    print(f"\n--- {titre} ---")
    print(tableau)


def choisir_nombre_voisins(x_app, y_app):
    lignes = []
    for k in VALEURS_K_TESTEES:
        moyenne, ecart_type = auc_validation_croisee(x_app, y_app, k)
        lignes.append({"k": k, "auc_moyenne": moyenne, "ecart_type": ecart_type})
    return pd.DataFrame(lignes).set_index("k")


def k_est_a_egalite_avec_le_meilleur(tableau, k):
    meilleur = tableau["auc_moyenne"].idxmax()
    ecart = tableau.loc[meilleur, "auc_moyenne"] - tableau.loc[k, "auc_moyenne"]
    return ecart <= tableau.loc[meilleur, "ecart_type"]


def evaluer_une_fois_sur_le_test(x_app, y_app, x_test, y_test):
    modele = creer_modele_knn(NOMBRE_VOISINS).fit(x_app, y_app)
    probabilites = modele.predict_proba(x_test)[:, 1]
    auc = roc_auc_score(y_test, probabilites)
    appels = mesurer_appels(y_test, probabilites, PART_APPELEE)
    appels["auc"] = auc
    return appels


def mesurer_en_cinq_tours(variables, cible):
    lignes, scores = [], np.zeros(len(cible))
    for tour, (lignes_app, lignes_test) in enumerate(VALIDATION_CROISEE.split(variables, cible), start=1):
        modele = creer_modele_knn(NOMBRE_VOISINS).fit(variables.iloc[lignes_app], cible.iloc[lignes_app])
        probabilites = modele.predict_proba(variables.iloc[lignes_test])[:, 1]
        scores[lignes_test] = probabilites
        appels_80 = mesurer_appels(cible.iloc[lignes_test], probabilites, PART_APPELEE)
        appels_160 = mesurer_appels(cible.iloc[lignes_test], probabilites, 2 * PART_APPELEE)
        trouves_en_plus = appels_160["trouves"] - appels_80["trouves"]
        lignes.append({
            "tour": tour,
            "precision 80 premiers appels": appels_80["precision"],
            "precision 80 appels en plus": trouves_en_plus / (appels_160["appeles"] - appels_80["appeles"]),
            "rappel 80 appels": appels_80["rappel"],
            "rappel 160 appels": appels_160["rappel"],
            "multiplicateur": appels_160["trouves"] / appels_80["trouves"],
        })
    return pd.DataFrame(lignes).set_index("tour"), scores


def profil_des_abonnes_a_appeler(donnees, scores):
    classement = donnees.copy()
    classement["score_de_risque"] = scores
    classement = classement.sort_values("score_de_risque", ascending=False, kind="stable")
    a_appeler = classement.head(int(len(classement) * PART_APPELEE))
    profil = pd.DataFrame({"20 % à appeler": a_appeler[COLONNES_PROFIL_APPEL].mean(),
                           "tous les abonnés": classement[COLONNES_PROFIL_APPEL].mean()})
    for formule in ("Essentiel", "Confort", "Premium"):
        profil.loc[f"part {formule}"] = [(a_appeler["formule"] == formule).mean(),
                                         (classement["formule"] == formule).mean()]
    colonnes = ["abonne_id", "salle", "formule", *COLONNES_PROFIL_APPEL, "a_resilie", "score_de_risque"]
    return profil, classement[colonnes]


def prix_moyen_des_partants(abonnes):
    return abonnes.loc[abonnes["a_resilie"] == "oui", "prix_mensuel_eur"].mean()


def chiffrer_campagnes(moyennes, classement, taux_global):
    rang_20 = int(len(classement) * PART_APPELEE)
    joints_hasard = NB_APPELS * taux_global
    joints_80 = NB_APPELS * moyennes["precision 80 premiers appels"]
    joints_en_plus = NB_APPELS * moyennes["precision 80 appels en plus"]
    gains = pd.DataFrame({
        "partants touchés": [joints_hasard, joints_80, joints_en_plus],
        COLONNE_GAIN: [
            gain_campagne_appels(joints_hasard, NB_APPELS, prix_moyen_des_partants(classement)),
            gain_campagne_appels(joints_80, NB_APPELS, prix_moyen_des_partants(classement.iloc[:rang_20])),
            gain_campagne_appels(joints_en_plus, NB_APPELS,
                                 prix_moyen_des_partants(classement.iloc[rang_20:2 * rang_20])),
        ],
    }, index=["80 appels au hasard", "80 appels avec le score", "80 appels en plus (160)"])
    gains["gain par appel (EUR)"] = gains[COLONNE_GAIN] / NB_APPELS
    return gains


def analyser_q5_q6(donnees):
    variables = creer_variables_resiliation(donnees)
    cible = donnees["resilie"]
    taux_global = cible.mean()

    x_app, x_test, y_app, y_test = train_test_split(
        variables, cible, test_size=PART_TEST, stratify=cible, random_state=GRAINE)

    tableau_k = choisir_nombre_voisins(x_app, y_app)
    afficher("Q5 - AUC selon le nombre de voisins k (5 tours)", tableau_k.round(3))
    if not k_est_a_egalite_avec_le_meilleur(tableau_k, NOMBRE_VOISINS):
        print(f"ATTENTION : k = {NOMBRE_VOISINS} n'est plus à égalité avec le meilleur k, "
              "revoir NOMBRE_VOISINS dans hypotheses.py")

    test = evaluer_une_fois_sur_le_test(x_app, y_app, x_test, y_test)
    afficher("Q5 - Évaluation unique sur le test", pd.Series(test).round(3))

    tours, scores = mesurer_en_cinq_tours(variables, cible)
    resume_tours = pd.DataFrame({"moyenne": tours.mean(), "ecart_type": tours.std(ddof=0)})
    afficher("Q6 - Appels mesurés sur chaque tour", pd.concat([tours, resume_tours.T]).round(3))

    profil, classement = profil_des_abonnes_a_appeler(donnees, scores)
    afficher("Q5 - Profil des abonnés à appeler", profil.round(2))
    afficher("Q5 - Les 10 premiers abonnés à appeler", classement.head(10))
    moyennes, ecarts = resume_tours["moyenne"], resume_tours["ecart_type"]
    gains = chiffrer_campagnes(moyennes, classement, taux_global)
    afficher("Q5-Q6 - Gains des campagnes d'appels", gains.round(1))

    precision_80 = moyennes["precision 80 premiers appels"]
    precision_plus = moyennes["precision 80 appels en plus"]
    gain_score = gains.loc["80 appels avec le score", COLONNE_GAIN]
    gain_hasard = gains.loc["80 appels au hasard", COLONNE_GAIN]
    meilleur_k = tableau_k["auc_moyenne"].idxmax()
    auc_meilleur, auc_retenu = tableau_k.loc[meilleur_k], tableau_k.loc[NOMBRE_VOISINS]
    resume = [
        f"Q5 - k = {NOMBRE_VOISINS} voisins : AUC {auc_retenu['auc_moyenne']:.3f} ± "
        f"{auc_retenu['ecart_type']:.3f}, à égalité avec la meilleure moyenne (k = {meilleur_k} : "
        f"{auc_meilleur['auc_moyenne']:.3f} ± {auc_meilleur['ecart_type']:.3f}) mais plus stable. "
        f"Jugé une fois sur le test : AUC {test['auc']:.2f}.",
        f"  Sur 5 tours, parmi les 20 % appelés, {precision_80:.1%} ± "
        f"{ecarts['precision 80 premiers appels']:.1%} sont des partants, contre {taux_global:.1%} "
        f"au hasard (x{precision_80 / taux_global:.1f}).",
        f"  Sur {NB_FINS_ENGAGEMENT} fins d'engagement, {NB_APPELS} appels touchent "
        f"{gains.loc['80 appels avec le score', 'partants touchés']:.0f} partants au lieu de "
        f"{gains.loc['80 appels au hasard', 'partants touchés']:.0f}.",
        f"  Qui appeler : {profil.loc['anciennete_mois', '20 % à appeler']:.0f} mois d'ancienneté, "
        f"{profil.loc['visites_par_mois', '20 % à appeler']:.0f} visites par mois, "
        f"{profil.loc['reclamations', '20 % à appeler']:.1f} réclamation, "
        f"{profil.loc['part Essentiel', '20 % à appeler']:.0%} d'Essentiel.",
        f"  Gain estimé : {gain_score:,.0f} EUR sur {MOIS_GAGNES} mois avec le score contre "
        f"{gain_hasard:,.0f} EUR au hasard, pour le même nombre d'appels.",
        f"Q6 - Doubler les appels multiplie les partants trouvés par "
        f"{moyennes['multiplicateur']:.2f} ± {ecarts['multiplicateur']:.2f}, pas par 2. "
        f"Les 80 premiers appels touchent {precision_80:.0%} de partants, les 80 suivants "
        f"{precision_plus:.0%}.",
        f"  Gain par appel : {gains.loc['80 appels avec le score', 'gain par appel (EUR)']:.0f} EUR "
        f"pour les 80 premiers, {gains.loc['80 appels en plus (160)', 'gain par appel (EUR)']:.0f} EUR "
        "pour les 80 suivants (avant le salaire du renfort).",
    ]
    decision = (
        f"1. Chaque mois, classer les fins d'engagement avec le kNN (k = {NOMBRE_VOISINS}) et "
        f"appeler les {NB_APPELS} premiers : {precision_80:.0%} de partants touchés au lieu de "
        f"{taux_global:.0%}, soit environ {gain_score - gain_hasard:,.0f} EUR de plus sur "
        f"{MOIS_GAGNES} mois par campagne mensuelle. Doubler l'équipe : annoncer "
        f"x{moyennes['multiplicateur']:.1f}, pas x2."
    )
    print("\n=== RÉPONSES Q5-Q6 ===")
    for ligne in resume:
        print(ligne)
    return resume, decision
