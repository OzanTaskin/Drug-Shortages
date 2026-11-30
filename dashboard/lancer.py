"""Lance le dashboard en une ligne, sur Windows, macOS ou Linux.

    python3 lancer.py        (macOS, Linux)
    python lancer.py         (Windows)

Crée un environnement Python isolé (.venv) à côté de ce fichier, y installe les dépendances de
requirements.txt la première fois, puis démarre le dashboard sur http://127.0.0.1:8050.
"""
import subprocess
import sys
import venv
from pathlib import Path

ICI = Path(__file__).resolve().parent
ENV = ICI / ".venv"
PYTHON = ENV / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
MARQUE = ENV / ".dependances_installees"

if sys.version_info < (3, 11):
    sys.exit(f"Python 3.11 ou plus récent est nécessaire (version actuelle : {sys.version.split()[0]}).")

if not PYTHON.exists():
    print("Création de l'environnement Python (.venv)…")
    venv.create(ENV, with_pip=True)
if not MARQUE.exists():
    print("Installation des dépendances (une seule fois, environ une minute)…")
    subprocess.check_call([str(PYTHON), "-m", "pip", "install", "--quiet", "--upgrade", "pip"])
    subprocess.check_call([str(PYTHON), "-m", "pip", "install", "--quiet", "-r", str(ICI / "requirements.txt")])
    MARQUE.touch()

print("Dashboard : http://127.0.0.1:8050  (Ctrl+C pour arrêter)")
sys.exit(subprocess.call([str(PYTHON), str(ICI / "app.py")], cwd=ICI))
