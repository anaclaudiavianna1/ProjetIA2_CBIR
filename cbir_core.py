import numpy as np
import joblib

from descripteurs import glcm_gray, haralick_feat, bit_feat, concat_glcm_haralick_bit
from distances import manhattan, euclidienne, tchebychev, canberra_dist


DESCRIPTEURS = {
    "GLCM": glcm_gray,
    "Haralick": haralick_feat,
    "BiT": bit_feat,
    "Concat": concat_glcm_haralick_bit
}

DISTANCES = {
    "Euclidienne": euclidienne,
    "Manhattan": manhattan,
    "Tchebychev": tchebychev,
    "Canberra": canberra_dist
}


def charger_signatures(fichier_npy):
    return np.load(fichier_npy, allow_pickle=True)


def predire_classe(modele_path, features_vect):
    model = joblib.load(modele_path)
    return model.predict([features_vect])[0]


# =========================
# CHANGEMENT: classe + confiance
# =========================
def predire_classe_et_confiance(modele_path, features_vect):
    model = joblib.load(modele_path)
    label = model.predict([features_vect])[0]

    conf = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba([features_vect])[0]
        conf = float(np.max(proba))

    return label, conf


# =========================
# CHANGEMENT: robustez NaN/Inf antes de calcular distância
# =========================
def rechercher_similaires(signatures, features_requete, distance_name, k, classe_predite=None):
    dist_fn = DISTANCES[distance_name]
    res = []

    req = np.asarray(features_requete, dtype=float)
    req = np.nan_to_num(req, nan=0.0, posinf=1e6, neginf=-1e6)

    for instance in signatures:
        carac = instance[:-2]
        label = instance[-2]
        chemin_rel = instance[-1]

        if (classe_predite is not None) and (label != classe_predite):
            continue

        carac = np.asarray(carac, dtype=float)
        carac = np.nan_to_num(carac, nan=0.0, posinf=1e6, neginf=-1e6)

        d = dist_fn(carac, req)
        res.append((chemin_rel, d, label))

    res.sort(key=lambda x: x[1])
    return res[:k]
