import tempfile
from pathlib import Path

import streamlit as st
from PIL import Image

from cbir_core import (
    DESCRIPTEURS,
    charger_signatures,
    predire_classe_et_confiance,
    rechercher_similaires,
)


def afficher_grille(images_paths, base_dir, cols=4):
    colonnes = st.columns(cols)
    for i, rel_path in enumerate(images_paths):
        abs_path = Path(base_dir) / rel_path
        with colonnes[i % cols]:
            if abs_path.exists():
                # CHANGEMENT: use_container_width=True -> width="stretch"
                st.image(str(abs_path), width="stretch")
                st.caption(rel_path)
            else:
                st.write("Introuvable:", rel_path)


def main():
    st.set_page_config(page_title="CBIR + Prédiction (IA2)", layout="wide")
    st.title("CBIR Hybride (Classification + Recherche par Similarité)")

    BASE_DIR = Path(__file__).resolve().parent

    st.sidebar.header("Paramètres")
    descr_name = st.sidebar.selectbox("Descripteur", ["GLCM", "Haralick", "BiT", "Concat"])
    dist_name = st.sidebar.selectbox("Mesure de distance", ["Euclidienne", "Manhattan", "Tchebychev", "Canberra"])
    k = st.sidebar.slider("Nombre d'images similaires (K)", 1, 20, 8)
    restreindre = st.sidebar.checkbox("Restreindre à la classe prédite", value=True)

    dataset_dir = BASE_DIR / "DataSet"
    modele_path = BASE_DIR / "best_model.joblib"

    npy_map = {
        "GLCM": BASE_DIR / "Signatures_GLCM.npy",
        "Haralick": BASE_DIR / "Signatures_Haralick.npy",
        "BiT": BASE_DIR / "Signatures_BiT.npy",
        "Concat": BASE_DIR / "Signatures_Concat.npy",
    }
    signatures_path = npy_map[descr_name]

    if not modele_path.exists():
        st.error(f"Modèle introuvable : {modele_path}. Lance d'abord: python train_classif.py")
        return

    if not signatures_path.exists():
        npy_existants = sorted([p.name for p in BASE_DIR.glob("*.npy")])
        st.error(f"Fichier signatures introuvable : {signatures_path.name}. Lance d'abord: python extraction.py")
        st.caption(f"NPY trouvés dans le dossier: {npy_existants}")
        return

    tab1, tab2 = st.tabs(["Recherche", "À propos"])

    # =========================
    # TAB 1 : Recherche
    # =========================
    with tab1:
        up = st.file_uploader("Téléverser une image requête", type=["png", "jpg", "jpeg", "bmp"])

        # IMPORTANT: NÃO usar return aqui, senão a aba À propos fica vazia
        if up is None:
            st.info("Téléverse une image pour lancer la recherche.")
        else:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
                tmp.write(up.getbuffer())
                query_path = tmp.name

            st.subheader("Image requête")
            st.image(Image.open(query_path), width=260)

            # =========================
            # CHANGEMENT: Étapes visuelles
            # =========================
            st.markdown("### Étapes")
            et1 = st.empty()
            et2 = st.empty()
            et3 = st.empty()

            et1.info("Étape 1 : Extraction des caractéristiques + prédiction de classe…")

            # Prédiction (Haralick)
            features_pred = DESCRIPTEURS["Haralick"](query_path)
            classe_pred, conf = predire_classe_et_confiance(str(modele_path), features_pred)

            if conf is not None:
                et1.success(f"Classe prédite : {classe_pred} | Confiance: {conf*100:.2f}%")
            else:
                et1.success(f"Classe prédite : {classe_pred}")

            # CBIR (descripteur escolhido)
            features_cbir = DESCRIPTEURS[descr_name](query_path)
            signatures = charger_signatures(str(signatures_path))

            et2.info("Étape 2 : Filtrage (optionnel) + préparation des signatures…")
            classe_filtre = classe_pred if restreindre else None

            if restreindre:
                n_classe = sum(1 for inst in signatures if inst[-2] == classe_pred)
                et2.success(f"{n_classe} images dans la classe '{classe_pred}'")
            else:
                et2.success(f"{len(signatures)} images dans le dataset complet")

            et3.info(f"Étape 3 : Calcul de similarité (distance: {dist_name}) + classement Top-K…")
            res = rechercher_similaires(signatures, features_cbir, dist_name, k, classe_filtre)
            et3.success("Recherche terminée !")

            st.subheader("Résultats (Top-K)")
            if len(res) == 0:
                st.warning("Aucune image trouvée (vérifie signatures / classes). Essaie de désactiver la restriction.")
            else:
                paths = [r[0] for r in res]
                afficher_grille(paths, dataset_dir, cols=4)

    # =========================
    # TAB 2 : À propos
    # =========================
    with tab2:
        st.header("À propos du projet")

        st.markdown("""
### 🎯 Objectif
Ce projet implémente un système **CBIR hybride** combinant :
- une **classification supervisée** (prédiction de la classe),
- une **recherche par similarité** (CBIR) basée sur des signatures visuelles.

L’objectif est d’obtenir des résultats plus cohérents en **réduisant l’espace de recherche**
(option de filtrage sur la classe prédite).

### 🧠 Pipeline global
1. **Extraction des caractéristiques** sur l’image requête  
2. **Prédiction de la classe** (modèle entraîné) + affichage de la confiance  
3. **Filtrage optionnel** du dataset selon la classe prédite  
4. **Calcul de similarité** (distance choisie) + tri  
5. **Affichage du Top-K** images les plus similaires

### 🧩 Descripteurs disponibles
- **GLCM** : texture via matrice de co-occurrence (propriétés : contraste, homogénéité, etc.)
- **Haralick** : statistiques avancées dérivées des GLCM (vecteur plus riche)
- **BiT** : descripteur bio-inspiré (structures/texture), avec redimensionnement pour accélérer
- **Concat** : concaténation **GLCM + Haralick + BiT** pour combiner les informations

### 📏 Mesures de distance
- **Euclidienne**
- **Manhattan**
- **Tchebychev**
- **Canberra**

### 📁 Fichiers générés
- `Signatures_*.npy` : signatures (features + label + chemin relatif)
- `Signatures_*.csv` : mêmes données au format table (vérification/traçabilité)
- `best_model.joblib` : modèle de classification retenu après évaluation

### ✅ Résultat attendu
Le système permet d’uploader une image requête, d’afficher la classe prédite,
puis de visualiser les images les plus similaires, avec ou sans restriction de classe.
""")


if __name__ == "__main__":
    main()
