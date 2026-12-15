#!/usr/bin/env bash
# Lance l'interface web de test du classifieur de genres musicaux.
#
# Usage :
#   ./lancer_interface.sh                 # port 8000, navigateur ouvert
#   ./lancer_interface.sh --port 8080     # port imposé
#   ./lancer_interface.sh --no-browser    # sans ouvrir le navigateur
#
# Le script vérifie l'environnement Python, installe les dépendances si
# besoin, entraîne le modèle s'il est absent, puis démarre app.py.

set -euo pipefail

RACINE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$RACINE"

VENV="$RACINE/.venv"
PYTHON="$VENV/bin/python"

info()  { printf '\033[1;34m[interface]\033[0m %s\n' "$*"; }
erreur() { printf '\033[1;31m[interface]\033[0m %s\n' "$*" >&2; }

# 1. Environnement virtuel ----------------------------------------------------
if [ ! -x "$PYTHON" ]; then
    info "Environnement .venv absent, création..."
    if ! command -v python3 >/dev/null 2>&1; then
        erreur "python3 est introuvable. Installez Python 3.10 ou plus récent."
        exit 1
    fi
    python3 -m venv "$VENV"
fi

# 2. Dépendances --------------------------------------------------------------
if ! "$PYTHON" -c "import numpy" >/dev/null 2>&1; then
    info "Installation des dépendances (requirements.txt)..."
    "$PYTHON" -m pip install --quiet --upgrade pip
    "$PYTHON" -m pip install --quiet -r "$RACINE/requirements.txt"
fi

# 3. Données et modèle --------------------------------------------------------
for fichier in data/X_train.npy data/X_test.npy data/y_train.npy data/y_test.npy; do
    if [ ! -f "$RACINE/$fichier" ]; then
        erreur "Fichier de données manquant : $fichier"
        exit 1
    fi
done

if [ ! -f "$RACINE/resultats/modele.npz" ]; then
    info "Modèle absent, entraînement du réseau (resultats/modele.npz)..."
    "$PYTHON" src/train.py
fi

# 4. Lancement ----------------------------------------------------------------
if [ "$#" -eq 0 ]; then
    info "Démarrage de l'interface sur http://127.0.0.1:8000"
else
    info "Démarrage de l'interface (options : $*)"
fi

exec "$PYTHON" app.py "$@"
