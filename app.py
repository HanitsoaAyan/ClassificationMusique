#!/usr/bin/env python3
"""Interface web de test pour le réseau de neurones (57 -> 32 -> 10).

Lance un petit serveur HTTP local, sans dépendance supplémentaire :

    .venv/bin/python app.py

Puis ouvrir http://127.0.0.1:8000

Fonctions de l'interface :
    - choisir un morceau du jeu de test et voir la prédiction du réseau ;
    - visualiser les 10 scores sigmoïdes ;
    - modifier les 57 caractéristiques et relancer une prédiction ;
    - importer une ligne de 57 valeurs depuis un fichier CSV.
"""

from __future__ import annotations

import argparse
import csv
import errno
import json
import math
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

RACINE = Path(__file__).resolve().parent
DATA = RACINE / "data"
RESULTATS = RACINE / "resultats"
INTERFACE = RACINE / "interface"

if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

from src.network import ReseauNeurones  # noqa: E402

GENRES = [
    "blues",
    "classical",
    "country",
    "disco",
    "hiphop",
    "jazz",
    "metal",
    "pop",
    "reggae",
    "rock",
]

GENRES_FR = {
    "blues": "Blues",
    "classical": "Classique",
    "country": "Country",
    "disco": "Disco",
    "hiphop": "Hip-hop",
    "jazz": "Jazz",
    "metal": "Metal",
    "pop": "Pop",
    "reggae": "Reggae",
    "rock": "Rock",
}


def lire_noms_caracteristiques() -> list[str]:
    """Lit les 57 noms de colonnes dans l'en-tête de music_propre.csv."""
    with (DATA / "music_propre.csv").open(newline="", encoding="utf-8") as fichier:
        entete = next(csv.reader(fichier))
    return [nom for nom in entete if nom not in ("filename", "label")]


class Application:
    """Charge le modèle une fois et répond aux requêtes de l'interface."""

    def __init__(self) -> None:
        modele = RESULTATS / "modele.npz"
        if not modele.exists():
            raise FileNotFoundError(
                f"Modèle introuvable : {modele}\n"
                "Lancez d'abord : .venv/bin/python src/train.py"
            )

        self.reseau = ReseauNeurones.charger(modele)
        self.X_test = np.load(DATA / "X_test.npy")
        self.y_test = np.load(DATA / "y_test.npy")
        self.X_train = np.load(DATA / "X_train.npy")
        self.y_train = np.load(DATA / "y_train.npy")

        # Les scores de tous les exemples de test sont calculés une seule fois.
        self.probas_test = self.reseau.predire_proba(self.X_test)
        self.pred_test = np.argmax(self.probas_test, axis=1)

        self.precision_test = float(np.mean(self.pred_test == self.y_test))
        self.precision_train = float(
            np.mean(self.reseau.predire(self.X_train) == self.y_train)
        )
        self.features = lire_noms_caracteristiques()
        self.historique = self._lire_historique()
        self.cout_final = self.historique["cout"][-1] if self.historique["cout"] else 0.0
        self.epoques = int(self.historique["epoques"][-1]) if self.historique["epoques"] else 0

    @staticmethod
    def _lire_historique(fenetre: int = 120) -> dict[str, list[float]]:
        """Lit historique.csv et le sous-échantillonne pour l'affichage."""
        chemin = RESULTATS / "historique.csv"
        epoques: list[float] = []
        couts: list[float] = []
        precisions: list[float] = []

        if chemin.exists():
            with chemin.open(newline="", encoding="utf-8") as fichier:
                for ligne in csv.DictReader(fichier):
                    epoques.append(float(ligne["epoque"]))
                    couts.append(float(ligne["cout"]))
                    precisions.append(float(ligne["precision_train"]))

        if len(epoques) > fenetre:
            pas = max(1, len(epoques) // fenetre)
            garder = list(range(0, len(epoques) - 1, pas))
            if garder[-1] != len(epoques) - 1:
                garder.append(len(epoques) - 1)
            epoques = [epoques[i] for i in garder]
            couts = [couts[i] for i in garder]
            precisions = [precisions[i] for i in garder]

        return {"epoques": epoques, "cout": couts, "precision": precisions}

    def _genre(self, indice: int) -> dict[str, object]:
        nom = GENRES[int(indice)]
        return {"indice": int(indice), "nom": nom, "nom_fr": GENRES_FR[nom]}

    def info(self) -> dict[str, object]:
        return {
            "architecture": "57 → 32 → 10",
            "n_entrees": int(self.reseau.n_entrees),
            "n_cache": int(self.reseau.n_cache),
            "n_sorties": int(self.reseau.n_sorties),
            "n_train": int(self.X_train.shape[0]),
            "n_test": int(self.X_test.shape[0]),
            "precision_train": self.precision_train,
            "precision_test": self.precision_test,
            "cout_final": self.cout_final,
            "epoques": self.epoques,
            "genres": [self._genre(i) for i in range(len(GENRES))],
            "features": self.features,
            "historique": self.historique,
        }

    def exemple(self, index: int) -> dict[str, object]:
        if not 0 <= index < len(self.X_test):
            raise IndexError(
                f"Indice hors limites : {index} (attendu entre 0 et {len(self.X_test) - 1})."
            )

        scores = [float(v) for v in self.probas_test[index]]
        predit = int(self.pred_test[index])
        vrai = int(self.y_test[index])
        return {
            "index": int(index),
            "vrai": self._genre(vrai),
            "prediction": {**self._genre(predit), "score": scores[predit]},
            "correct": predit == vrai,
            "scores": scores,
            "features": [float(v) for v in self.X_test[index]],
        }

    def predire(self, valeurs: list[float]) -> dict[str, object]:
        if len(valeurs) != self.reseau.n_entrees:
            raise ValueError(
                f"Il faut {self.reseau.n_entrees} valeurs, reçu {len(valeurs)}."
            )
        if not all(math.isfinite(v) for v in valeurs):
            raise ValueError("Les valeurs doivent être des nombres finis.")

        X = np.asarray(valeurs, dtype=np.float64).reshape(1, -1)
        scores = [float(v) for v in self.reseau.predire_proba(X)[0]]
        predit = int(np.argmax(scores))
        return {
            "prediction": {**self._genre(predit), "score": scores[predit]},
            "scores": scores,
        }


class Gestionnaire(BaseHTTPRequestHandler):
    """Petit routeur HTTP : page statique + API JSON."""

    server_version = "InterfaceTest/1.0"
    application: Application  # injecté au démarrage

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        # Journal compact : méthode, chemin et code.
        sys.stderr.write("%s %s\n" % (self.command, self.path))

    # -- Réponses ---------------------------------------------------------
    def _envoyer_json(self, contenu: object, code: int = 200) -> None:
        corps = json.dumps(contenu, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(corps)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(corps)

    def _envoyer_erreur(self, message: str, code: int = 400) -> None:
        self._envoyer_json({"erreur": message}, code=code)

    def _servir_page(self) -> None:
        chemin = INTERFACE / "index.html"
        if not chemin.exists():
            self._envoyer_erreur("Page interface introuvable.", code=500)
            return
        corps = chemin.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(corps)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(corps)

    # -- Routes -----------------------------------------------------------
    def do_GET(self) -> None:  # noqa: N802
        url = urlparse(self.path)
        try:
            if url.path in ("/", "/index.html"):
                self._servir_page()
            elif url.path == "/favicon.ico":
                self.send_response(204)
                self.end_headers()
            elif url.path == "/api/info":
                self._envoyer_json(self.application.info())
            elif url.path == "/api/exemple":
                parametres = parse_qs(url.query)
                brut = parametres.get("index", ["0"])[0]
                try:
                    index = int(brut)
                except ValueError:
                    self._envoyer_erreur(f"Indice invalide : {brut!r}.")
                    return
                self._envoyer_json(self.application.exemple(index))
            else:
                self._envoyer_erreur(f"Route inconnue : {url.path}", code=404)
        except IndexError as exc:
            self._envoyer_erreur(str(exc), code=404)
        except Exception as exc:  # pragma: no cover - garde-fou
            self._envoyer_erreur(f"Erreur interne : {exc}", code=500)

    def do_POST(self) -> None:  # noqa: N802
        url = urlparse(self.path)
        if url.path != "/api/predire":
            self._envoyer_erreur(f"Route inconnue : {url.path}", code=404)
            return

        try:
            taille = int(self.headers.get("Content-Length", "0"))
            if taille <= 0 or taille > 100_000:
                self._envoyer_erreur("Corps de requête vide ou trop volumineux.")
                return
            donnees = json.loads(self.rfile.read(taille).decode("utf-8"))
            valeurs = donnees.get("x")
            if not isinstance(valeurs, list):
                self._envoyer_erreur("Le champ 'x' doit être une liste de nombres.")
                return
            nombres = [float(v) for v in valeurs]
            self._envoyer_json(self.application.predire(nombres))
        except (ValueError, TypeError) as exc:
            self._envoyer_erreur(f"Valeurs invalides : {exc}")
        except Exception as exc:  # pragma: no cover - garde-fou
            self._envoyer_erreur(f"Erreur interne : {exc}", code=500)


def creer_serveur(
    host: str, port: int, essais: int = 20
) -> tuple[ThreadingHTTPServer, int]:
    """Crée le serveur, en essayant les ports suivants si le port est occupé."""
    for candidat in range(port, port + essais):
        try:
            serveur = ThreadingHTTPServer((host, candidat), Gestionnaire)
            return serveur, serveur.server_address[1]
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE:
                raise
    raise OSError(
        f"Les ports {port} à {port + essais - 1} sont tous occupés. "
        "Utilisez --port pour en choisir un autre."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Interface web locale de test du classifieur de genres musicaux."
    )
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="ne pas ouvrir automatiquement le navigateur",
    )
    args = parser.parse_args()

    try:
        application = Application()
    except Exception as exc:
        print(f"Impossible de démarrer l'interface :\n{exc}", file=sys.stderr)
        sys.exit(1)

    Gestionnaire.application = application
    try:
        serveur, port_reel = creer_serveur(args.host, args.port)
    except OSError as exc:
        print(f"Impossible de démarrer le serveur :\n{exc}", file=sys.stderr)
        sys.exit(1)

    adresse = f"http://{args.host}:{port_reel}"

    if port_reel != args.port:
        print(
            f"Le port {args.port} est occupé, utilisation du port {port_reel}.",
            flush=True,
        )

    print(f"Interface de test prête : {adresse}", flush=True)
    print("Appuyez sur Ctrl+C pour arrêter.\n", flush=True)

    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(adresse)).start()

    try:
        serveur.serve_forever()
    except KeyboardInterrupt:
        print("\nArrêt de l'interface.")
    finally:
        serveur.server_close()


if __name__ == "__main__":
    main()
