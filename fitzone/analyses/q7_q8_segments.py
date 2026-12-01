import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from fitzone.hypotheses import (
    COUT_SEANCE_COACHING, GRAINE, MOIS_PAR_AN, NB_ABONNES_FITZONE, NOMBRE_SEGMENTS,
    NOMBRES_SEGMENTS_TESTES,
)
from fitzone.outils import VARIABLES_PROFIL

SEUIL_PART_PREMIUM = 0.5
SEUIL_RECLAMATIONS = 1.0
SEUIL_DISTANCE_KM = 5.0


def afficher(titre, tableau):
    print(f"\n--- {titre} ---")
    print(tableau)


def modele_kmeans(nombre_groupes):
    return KMeans(n_clusters=nombre_groupes, n_init=10, random_state=GRAINE)


def comparer_nombres_de_groupes(variables_standardisees):
    lignes = []
    for nombre in NOMBRES_SEGMENTS_TESTES:
        modele = modele_kmeans(nombre).fit(variables_standardisees)
        silhouette = (silhouette_score(variables_standardisees, modele.labels_)
                      if nombre >= 2 else float("nan"))
        lignes.append({"nombre_groupes": nombre, "inertie": modele.inertia_, "silhouette": silhouette})
    comparaison = pd.DataFrame(lignes).set_index("nombre_groupes")
    comparaison["gain_par_rapport_au_k_precedent"] = -comparaison["inertie"].diff()
    return comparaison


def decrire_groupes(donnees):
    donnees = donnees.copy()
    donnees["est_premium"] = (donnees["formule"] == "Premium").astype(int)
    donnees["est_essentiel"] = (donnees["formule"] == "Essentiel").astype(int)
    profils = donnees.groupby("groupe")[VARIABLES_PROFIL].mean()
    profils.insert(0, "abonnes", donnees.groupby("groupe")["abonne_id"].count())
    profils["part_premium"] = donnees.groupby("groupe")["est_premium"].mean()
    profils["part_essentiel"] = donnees.groupby("groupe")["est_essentiel"].mean()
    profils["taux_resiliation"] = donnees.groupby("groupe")["resilie"].mean()
    return profils


def nommer_groupes(profils):
    noms = {}
    for numero in profils.index:
        if profils.loc[numero, "part_premium"] > SEUIL_PART_PREMIUM:
            noms[numero] = "Piliers Premium"
        elif profils.loc[numero, "reclamations"] > SEUIL_RECLAMATIONS:
            noms[numero] = "Insatisfaits"
        elif profils.loc[numero, "distance_km"] > SEUIL_DISTANCE_KM:
            noms[numero] = "Éloignés"
        else:
            noms[numero] = "Réguliers tranquilles"
    if len(set(noms.values())) != len(noms):
        print("ATTENTION : deux groupes ont reçu le même nom, relire le tableau des profils")
    return noms


def bilan_economique(donnees):
    bilan = donnees.groupby("segment").agg(
        abonnes=("abonne_id", "count"),
        chiffre_affaires_mensuel=("prix_mensuel_eur", "sum"),
        seances_coaching=("seances_coaching", "sum"),
        taux_resiliation=("resilie", "mean"),
    )
    bilan["cout_coaching_mensuel"] = bilan["seances_coaching"] * COUT_SEANCE_COACHING
    bilan["marge_apres_coaching"] = bilan["chiffre_affaires_mensuel"] - bilan["cout_coaching_mensuel"]
    bilan["marge_par_abonne"] = bilan["marge_apres_coaching"] / bilan["abonnes"]
    partants = donnees[donnees["resilie"] == 1]
    bilan["abonnements_perdus_par_departs"] = (
        partants.groupby("segment")["prix_mensuel_eur"].sum().reindex(bilan.index, fill_value=0))
    bilan["cout_seance_qui_annule_la_marge"] = (
        bilan["chiffre_affaires_mensuel"] / bilan["seances_coaching"])
    bilan["part_du_chiffre_affaires"] = (
        bilan["chiffre_affaires_mensuel"] / bilan["chiffre_affaires_mensuel"].sum())
    return bilan


def gain_si_insatisfaits_partaient_comme_reguliers(donnees, bilan):
    ecart = (bilan.loc["Insatisfaits", "taux_resiliation"]
             - bilan.loc["Réguliers tranquilles", "taux_resiliation"])
    departs_evites = ecart * bilan.loc["Insatisfaits", "abonnes"]
    prix_moyen = donnees.loc[donnees["segment"] == "Insatisfaits", "prix_mensuel_eur"].mean()
    echelle = NB_ABONNES_FITZONE / len(donnees)
    return departs_evites, departs_evites * prix_moyen * MOIS_PAR_AN * echelle


def analyser_q7_q8(donnees):
    variables_standardisees = StandardScaler().fit_transform(donnees[VARIABLES_PROFIL])
    comparaison = comparer_nombres_de_groupes(variables_standardisees)
    afficher("Q7 - Inertie et silhouette selon le nombre de groupes", comparaison.round(3))

    donnees = donnees.copy()
    donnees["groupe"] = modele_kmeans(NOMBRE_SEGMENTS).fit_predict(variables_standardisees)
    profils = decrire_groupes(donnees)
    noms = nommer_groupes(profils)
    profils.index = profils.index.map(noms)
    afficher("Q7 - Profil moyen de chaque segment", profils.round(2))

    donnees["segment"] = donnees["groupe"].map(noms)
    bilan = bilan_economique(donnees)
    afficher("Q8 - Bilan économique par segment", bilan.round(2))
    departs_evites, gain_annuel = gain_si_insatisfaits_partaient_comme_reguliers(donnees, bilan)

    piliers = bilan.loc["Piliers Premium"]
    silhouette = comparaison["silhouette"].dropna()
    resume = [
        f"Q7 - Silhouette maximale à {silhouette.idxmax()} groupes ({silhouette.max():.2f}) : "
        f"réellement, deux grandes familles. Passer de 3 à 4 groupes change peu la silhouette "
        f"({silhouette.loc[3]:.3f} -> {silhouette.loc[4]:.3f}) : quatre profils utiles pour le marketing.",
        "  " + " ; ".join(
            f"{nom} {ligne['abonnes']:.0f} abonnés, {ligne['taux_resiliation']:.1%} de départs"
            for nom, ligne in profils.iterrows()),
        f"Q8 - Rapporte le plus : Piliers Premium en chiffre d'affaires "
        f"({piliers['part_du_chiffre_affaires']:.0%} du total) ; après coaching, la plus grosse "
        f"marge vient de {bilan['marge_apres_coaching'].idxmax()}.",
        f"  Coûte le plus : en départs, {bilan['abonnements_perdus_par_departs'].idxmax()} "
        f"({bilan['abonnements_perdus_par_departs'].max():,.0f} EUR d'abonnements perdus par mois "
        f"dans l'échantillon) ; en coaching, Piliers Premium "
        f"({piliers['cout_coaching_mensuel']:,.0f} EUR par mois à {COUT_SEANCE_COACHING} EUR la séance).",
        f"  Pas un euro de rétention : Piliers Premium, qui ne partent qu'à "
        f"{piliers['taux_resiliation']:.1%}. Au-delà de "
        f"{piliers['cout_seance_qui_annule_la_marge']:.0f} EUR la séance, ce segment ne couvre plus "
        "son coaching.",
        f"  Scénario : ramener les Insatisfaits au taux des Réguliers tranquilles éviterait "
        f"{departs_evites:.0f} départs dans l'échantillon, soit environ {gain_annuel:,.0f} EUR "
        "par an à l'échelle de FitZone (si l'échantillon est représentatif).",
    ]
    decision = (
        "2. Traiter chaque réclamation sous 48 h avec rappel du client, et concentrer le budget de "
        f"rétention sur les Insatisfaits ({bilan.loc['Insatisfaits', 'taux_resiliation']:.0%} de "
        f"départs) plutôt que sur les Piliers Premium ({piliers['taux_resiliation']:.0%}). "
        f"Potentiel : environ {gain_annuel:,.0f} EUR par an si leur taux rejoint celui des "
        "Réguliers tranquilles."
    )
    print("\n=== RÉPONSES Q7-Q8 ===")
    for ligne in resume:
        print(ligne)
    return donnees, resume, decision
