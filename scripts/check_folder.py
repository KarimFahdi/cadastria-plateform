"""
Checks made by lancer_cadastria.bat before it installs the libraries in the
project's .venv folder. Exits with 1, after explaining why in French, when the
installation cannot work from this folder.

Windows refuses paths longer than 260 characters unless "long paths" are
enabled, and some libraries keep files deep inside site-packages: modelscope,
installed with PaddleX, has one 134 characters deep. With
".venv\\Lib\\site-packages\\" in between, the project folder may be about 100
characters long at most.
"""
from pathlib import Path
import shutil
import sys

MAX_FOLDER_LENGTH = 90   # 100 today, minus a margin for newer library versions
NEEDED_GB = 3.0          # .venv itself, plus the downloads kept by pip


def long_paths_enabled() -> bool:
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\FileSystem") as key:
            return winreg.QueryValueEx(key, "LongPathsEnabled")[0] == 1
    except (ImportError, OSError):
        return False


def main() -> int:
    folder = Path(__file__).resolve().parents[1]
    ok = True

    if len(str(folder)) > MAX_FOLDER_LENGTH and not long_paths_enabled():
        ok = False
        print(f"Le chemin du dossier du projet est trop long pour Windows : {len(str(folder))} caractères, "
              f"{MAX_FOLDER_LENGTH} au plus.")
        print(f"  {folder}")
        print("Certaines bibliothèques rangent leurs fichiers très profondément, et Windows refuse")
        print("les chemins de plus de 260 caractères.")
        print(f"Déplacez le dossier du projet plus près de la racine, par exemple {Path.home() / 'cadastria'},")
        print("puis relancez lancer_cadastria.bat.")
        print()

    free_gb = shutil.disk_usage(folder).free / 1e9
    if free_gb < NEEDED_GB:
        ok = False
        print(f"Il ne reste que {free_gb:.1f} Go libres sur ce disque : l'installation demande "
              f"environ {NEEDED_GB:.0f} Go.")
        print("Libérez de la place, puis relancez lancer_cadastria.bat.")
        print()

    if ok and "onedrive" in str(folder).lower():
        print("Remarque : ce dossier est synchronisé par OneDrive. Le dossier .venv (environ 1,3 Go)")
        print("sera lui aussi envoyé dans le cloud : mieux vaut placer le projet hors de OneDrive.")
        print()

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
