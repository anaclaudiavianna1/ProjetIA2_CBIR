from skimage.feature import graycomatrix, graycoprops
import cv2
import numpy as np
from BiT import bio_taxo
from mahotas.features import haralick


def glcm_gray(chemin):
    data = cv2.imread(chemin, 0)
    if data is None:
        raise ValueError(f"Image introuvable : {chemin}")

    co_matrice = graycomatrix(data, distances=[1], angles=[0], symmetric=False, normed=True)

    contrast = graycoprops(co_matrice, 'contrast')[0, 0]
    dissimilarity = graycoprops(co_matrice, 'dissimilarity')[0, 0]
    correlation = graycoprops(co_matrice, 'correlation')[0, 0]
    homogeneity = graycoprops(co_matrice, 'homogeneity')[0, 0]
    energy = graycoprops(co_matrice, 'energy')[0, 0]
    ASM = graycoprops(co_matrice, 'ASM')[0, 0]

    features = [contrast, dissimilarity, correlation, homogeneity, energy, ASM]
    return [float(x) for x in features]


def haralick_feat(chemin):
    data = cv2.imread(chemin, 0)
    if data is None:
        raise ValueError(f"Image introuvable : {chemin}")

    features = haralick(data).mean(0).tolist()
    return [float(x) for x in features]


def bit_feat(chemin):
    data = cv2.imread(chemin, 0)
    if data is None:
        raise ValueError(f"Image introuvable : {chemin}")

    # IMPORTANTE: BiT é caro -> reduzir tamanho para acelerar
    data = cv2.resize(data, (256, 256), interpolation=cv2.INTER_AREA)

    features = bio_taxo(data)
    return [float(x) for x in features]


def concat_glcm_haralick_bit(chemin):
    return glcm_gray(chemin) + haralick_feat(chemin) + bit_feat(chemin)
