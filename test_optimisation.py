import numpy as np

from src.network import ReseauNeurones, one_hot
from src.optimisation import entrainer

X = np.load("data/X_train.npy")
y = np.load("data/y_train.npy")


def test_formes_donnees():
    assert X.shape == (787, 57), X.shape
    assert y.shape == (787,), y.shape
    print("ok : formes des données", X.shape, y.shape)


def test_cout_diminue():
    reseau = ReseauNeurones(57, 32, 10, graine=42)
    couts, _ = entrainer(reseau, X, y, eta=0.5, epoques=20)
    assert couts[-1] < couts[0], (couts[0], couts[-1])
    print("ok : le coût diminue", round(couts[0], 4), "->", round(couts[-1], 4))


def test_parametres_modifies():
    reseau = ReseauNeurones(57, 32, 10, graine=42)
    W1_avant = reseau.W1.copy()
    entrainer(reseau, X, y, eta=0.5, epoques=2)
    assert not np.array_equal(W1_avant, reseau.W1)
    print("ok : les poids sont bien mis à jour")


def test_reproductible():
    a = ReseauNeurones(57, 32, 10, graine=42)
    b = ReseauNeurones(57, 32, 10, graine=42)
    couts_a, _ = entrainer(a, X, y, eta=0.5, epoques=10, momentum=0.9)
    couts_b, _ = entrainer(b, X, y, eta=0.5, epoques=10, momentum=0.9)
    assert couts_a == couts_b
    print("ok : même graine, mêmes résultats")


def test_meme_resultat_que_B():
    for eta, momentum in [(0.5, 0.0), (0.1, 0.9)]:
        a = ReseauNeurones(57, 32, 10, graine=42)
        mes_couts, _ = entrainer(a, X, y, eta=eta, epoques=30,
                                 momentum=momentum, graine=42)

        b = ReseauNeurones(57, 32, 10, graine=42)
        historique = b.entrainer(X, one_hot(y), epoques=30, eta=eta,
                                 momentum=momentum, graine=42, verbose=False)

        ecart = 0.0
        for i in range(30):
            diff = abs(mes_couts[i] - historique[i]["cout"])
            if diff > ecart:
                ecart = diff
        assert ecart < 1e-10, ecart
        print("ok : même coût que B pour eta =", eta, "momentum =", momentum)


if __name__ == "__main__":
    test_formes_donnees()
    test_cout_diminue()
    test_parametres_modifies()
    test_reproductible()
    test_meme_resultat_que_B()
    print("Tous les tests sont passés.")
    