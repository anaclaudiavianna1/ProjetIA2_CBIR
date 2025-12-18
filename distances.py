import numpy as np
from scipy.spatial import distance


def manhattan(v1, v2):
    v1 = np.array(v1).astype("float")
    v2 = np.array(v2).astype("float")
    return float(np.sum(np.abs(v1 - v2)))


def euclidienne(v1, v2):
    v1 = np.array(v1).astype("float")
    v2 = np.array(v2).astype("float")
    return float(np.sqrt(np.sum((v1 - v2) ** 2)))


def tchebychev(v1, v2):
    v1 = np.array(v1).astype("float")
    v2 = np.array(v2).astype("float")
    return float(np.max(np.abs(v1 - v2)))


def canberra_dist(v1, v2):
    v1 = np.array(v1).astype("float")
    v2 = np.array(v2).astype("float")
    return float(distance.canberra(v1, v2))
