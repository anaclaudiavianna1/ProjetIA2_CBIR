import os
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression

from descripteurs import glcm_gray, haralick_feat, bit_feat, concat_glcm_haralick_bit


def charger_dataset_features(dataset_dir, descripteur_fn):
    X = []
    y = []

    for root, _, files in os.walk(dataset_dir):
        for file in files:
            if file.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
                path = os.path.join(root, file)
                label = os.path.basename(os.path.dirname(path))

                try:
                    feat = descripteur_fn(path)
                    X.append(feat)
                    y.append(label)
                except Exception as e:
                    print(f"[SKIP] {path} -> {e}")

    return np.array(X, dtype=float), np.array(y, dtype=str)


def evaluer_modele(model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    acc = accuracy_score(y_test, pred)
    prec = precision_score(y_test, pred, average="macro", zero_division=0)
    rec = recall_score(y_test, pred, average="macro", zero_division=0)
    f1 = f1_score(y_test, pred, average="macro", zero_division=0)
    cm = confusion_matrix(y_test, pred)

    return acc, prec, rec, f1, cm


def main():
    dataset_dir = "./DataSet"

    # Escolha do descritor para classificação (recomendo concat para ficar “forte”)
    descripteur_fn = haralick_feat

    X, y = charger_dataset_features(dataset_dir, descripteur_fn)
    print("[INFO] X:", X.shape, "y:", y.shape)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    modeles = {
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "SVM": SVC(kernel="rbf", gamma="scale"),
        "RandomForest": RandomForestClassifier(n_estimators=200, random_state=42),
        "DecisionTree": DecisionTreeClassifier(random_state=42),
        "LogisticRegression": LogisticRegression(max_iter=2000),
    }

    meilleur_nom = None
    meilleur_model = None
    meilleur_acc = -1

    for nom, modele in modeles.items():
        print("\n==============================")
        print("Modèle:", nom)
        acc, prec, rec, f1, cm = evaluer_modele(modele, X_train, X_test, y_train, y_test)
        print("Accuracy :", acc)
        print("Précision:", prec)
        print("Rappel   :", rec)
        print("F1-score :", f1)
        print("Matrice de confusion:\n", cm)

        if acc > meilleur_acc:
            meilleur_acc = acc
            meilleur_nom = nom
            meilleur_model = modele

    print("\n[OK] Meilleur modèle:", meilleur_nom, "Accuracy:", meilleur_acc)
    joblib.dump(meilleur_model, "best_model.joblib")
    print("[OK] Modèle sauvegardé: best_model.joblib")


if __name__ == "__main__":
    main()
