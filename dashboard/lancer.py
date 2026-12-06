"""Lance le dashboard en une commande, sur Windows, macOS ou Linux.

    python3 lancer.py        (macOS, Linux)
    python lancer.py         (Windows)

Crée un environnement Python isolé (.venv) à côté de ce fichier, y installe requirements.txt la première fois,
puis démarre le dashboard et ouvre le navigateur. Si le port 8050 est occupé, un port libre est choisi.
Option : `python3 lancer.py --tests` lance les tests au lieu du dashboard.
"""
import os
import socket
import subprocess
import sys
import threading
import venv
import webbrowser
from pathlib import Path

ICI = Path(__file__).resolve().parent
ENV = ICI / ".venv"
PYTHON = ENV / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
MARQUE = ENV / ".dependances_installees"
PORT_PAR_DEFAUT = 8050


def port_libre(depart):
    for port in range(depart, depart + 50):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    sys.exit("Aucun port libre entre 8050 et 8099.")


def preparer_environnement(avec_tests):
    if not PYTHON.exists():
        print("Création de l'environnement Python (.venv)…", flush=True)
        try:
            venv.create(ENV, with_pip=True, clear=ENV.exists())
        except Exception as erreur:   # Debian/Ubuntu : module venv absent tant que python3-venv n'est pas installé
            sys.exit(f"Impossible de créer l'environnement ({erreur}).\n"
                     "Sous Debian/Ubuntu : sudo apt install python3-venv, puis relancez la même commande.")
        if not PYTHON.exists():
            sys.exit("L'environnement créé est incomplet : supprimez le dossier .venv puis relancez la même commande.")
    exigences = "requirements-dev.txt" if avec_tests else "requirements.txt"
    marque = MARQUE.with_name(MARQUE.name + ("_dev" if avec_tests else ""))
    if marque.exists():
        return
    print("Installation des dépendances (une seule fois, 1 à 2 minutes)…", flush=True)
    try:
        subprocess.check_call([str(PYTHON), "-m", "pip", "install", "--quiet", "--disable-pip-version-check",
                               "-r", str(ICI / exigences)])
    except subprocess.CalledProcessError:
        sys.exit("L'installation a échoué : vérifiez la connexion Internet puis relancez la même commande.")
    marque.touch()


def main():
    # Console sans UTF-8 (anciens terminaux Windows, locale C) : remplacer un accent illisible plutôt que planter
    for flux in (sys.stdout, sys.stderr):
        if hasattr(flux, "reconfigure"):
            flux.reconfigure(errors="replace")
    if sys.version_info < (3, 11):
        sys.exit(f"Python 3.11 ou plus récent est nécessaire (version actuelle : {sys.version.split()[0]}).")
    avec_tests = "--tests" in sys.argv[1:]
    preparer_environnement(avec_tests)
    if avec_tests:
        sys.exit(subprocess.call([str(PYTHON), "-m", "pytest", "-q", "tests"], cwd=ICI))
    port = port_libre(int(os.environ.get("PORT", PORT_PAR_DEFAUT)))
    adresse = f"http://127.0.0.1:{port}"
    print(f"Dashboard : {adresse}  (Ctrl+C pour arrêter)", flush=True)
    threading.Timer(4, webbrowser.open, args=(adresse,)).start()
    sys.exit(subprocess.call([str(PYTHON), str(ICI / "app.py")], cwd=ICI, env={**os.environ, "PORT": str(port)}))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(0)
