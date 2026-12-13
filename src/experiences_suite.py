import csv
import os

import numpy as np

from src.network import ReseauNeurones
from src.optimisation import entrainer
from src.experiences import (DOSSIER, EPOQUES, X_train, y_train,
                             X_test, y_test, lancer, sauver)


def lancer_graine(graine, eta, momentum):
    reseau = ReseauNeurones(57, 32, 10, graine=graine)
    couts, precisions = entrainer(reseau, X_train, y_train, eta=eta,
                                  epoques=EPOQUES, momentum=momentum,
                                  graine=graine)
    precision_test = float(np.mean(reseau.predire(X_test) == y_test))
    return couts[-1], precisions[-1], precision_test


if __name__ == "__main__":
    # 4. Limite de stabilité (descente simple, grands taux)
    res = []
    for eta in [2.0, 5.0, 10.0, 20.0]:
        res.append(lancer("eta=" + str(eta), eta, 0.0))
    sauver(res, "exp4_grands_taux")

    # 5. Plusieurs graines (poids de départ et ordre des mini-lots changent)
    configs = [("simple eta=0.1", 0.1, 0.0),
               ("simple eta=1.0", 1.0, 0.0),
               ("momentum 0.9 eta=0.1", 0.1, 0.9)]
    graines = [0, 1, 2, 3, 4]

    os.makedirs(DOSSIER, exist_ok=True)
    chemin = os.path.join(DOSSIER, "exp5_graines.csv")
    with open(chemin, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["nom", "eta", "momentum", "nb_graines",
                    "cout_moyen", "cout_ecart_type",
                    "train_moyen", "test_moyen", "test_ecart_type"])
        for nom, eta, momentum in configs:
            couts = []
            trains = []
            tests = []
            for graine in graines:
                c, p_train, p_test = lancer_graine(graine, eta, momentum)
                couts.append(c)
                trains.append(p_train)
                tests.append(p_test)
            w.writerow([nom, eta, momentum, len(graines),
                        np.mean(couts), np.std(couts, ddof=1),
                        np.mean(trains), np.mean(tests),
                        np.std(tests, ddof=1)])
            print(nom, "| coût moyen", round(np.mean(couts), 4),
                  "| test moyen", round(np.mean(tests), 4),
                  "+/-", round(np.std(tests, ddof=1), 4))