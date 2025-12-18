import numpy as np
import os
import pandas as pd
import warnings

from descripteurs import glcm_gray, haralick_feat, bit_feat, concat_glcm_haralick_bit

warnings.filterwarnings("ignore", category=RuntimeWarning)


def extraction_Signatures(chemin_dossier, descripteur_fn, nom_sortie):
    """
    MODELO estilo professor (simples):
    - percorre o dataset
    - extrai descritor
    - salva: features + [class_name, path_relative]
    - gera .npy e .csv
    """
    liste_caracteristiques = []
    skipped = 0

    for root, _, files in os.walk(chemin_dossier):
        for file in files:
            if file.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
                path = os.path.join(root, file)
                path_relative = os.path.relpath(path, start=chemin_dossier)

                # Classe = nome da pasta pai (cat, dog, bear...)
                class_name = os.path.basename(os.path.dirname(path_relative))

                try:
                    carac = descripteur_fn(path)
                    liste_caracteristiques.append(carac + [class_name, path_relative])
                except Exception as e:
                    skipped += 1
                    if skipped <= 10:
                        print(f"[SKIP] {path} -> {type(e).__name__}: {e}")
                    elif skipped == 11:
                        print("[SKIP] (demais erros omitidos...)")

    signatures = np.array(liste_caracteristiques, dtype=object)

    np.save(f"{nom_sortie}.npy", signatures)

    # CSV com colunas
    if len(signatures) > 0:
        nb_feat = len(signatures[0]) - 2
        cols = [f"f{i}" for i in range(nb_feat)] + ["label", "path"]
        df = pd.DataFrame(signatures, columns=cols)
        df.to_csv(f"{nom_sortie}.csv", index=False)
    else:
        # salva CSV vazio
        pd.DataFrame().to_csv(f"{nom_sortie}.csv", index=False)

    print(f"[OK] Sauvegardé : {nom_sortie}.npy / {nom_sortie}.csv | Nb images : {len(signatures)} | SKIP: {skipped}")


def main():
    dataset_dir = "./DataSet"

    extraction_Signatures(dataset_dir, glcm_gray, "Signatures_GLCM")
    extraction_Signatures(dataset_dir, haralick_feat, "Signatures_Haralick")
    extraction_Signatures(dataset_dir, bit_feat, "Signatures_BiT")
    extraction_Signatures(dataset_dir, concat_glcm_haralick_bit, "Signatures_Concat")


if __name__ == "__main__":
    main()
