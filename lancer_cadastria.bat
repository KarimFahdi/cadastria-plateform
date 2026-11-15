@echo off
setlocal
rem Lance la plateforme CadastrIA et ouvre la page dans le navigateur.
rem Double-cliquez sur ce fichier. Fermez la fenetre pour arreter.
rem
rem Au premier lancement, il prepare tout seul le dossier .venv du projet :
rem un Python a part, avec les bibliotheques de requirements.txt (plusieurs
rem minutes, internet necessaire). Les lancements suivants demarrent tout de
rem suite. Si un "git pull" change requirements.txt, il complete l'installation.
title CadastrIA
cd /d "%~dp0"

set "VENV_PY=.venv\Scripts\python.exe"
set "STAMP=.venv\requirements-installees.txt"

if not exist "%VENV_PY%" goto create_venv
"%VENV_PY%" -c "import sys" >nul 2>nul
if not errorlevel 1 goto check_libraries
echo Le dossier .venv ne fonctionne plus, sans doute apres un changement de Python.
echo Il va etre refait.
rmdir /s /q .venv
if exist .venv goto venv_locked

:create_venv
call :find_python
if errorlevel 1 goto stop
rem Chemin du dossier pas trop long, place sur le disque (voir scripts\check_folder.py).
%PYTHON% scripts\check_folder.py
if errorlevel 1 goto stop
echo Premier lancement : preparation de CadastrIA sur cet ordinateur.
echo Les bibliotheques vont etre installees dans le dossier .venv du projet.
echo Comptez plusieurs minutes, avec une connexion internet. Ne fermez pas cette fenetre.
echo.
%PYTHON% -m venv .venv
if errorlevel 1 goto venv_failed
goto install

:check_libraries
fc /b requirements.txt "%STAMP%" >nul 2>nul
if not errorlevel 1 goto launch
"%VENV_PY%" scripts\check_folder.py
if errorlevel 1 goto stop

:install
echo Installation des bibliotheques de requirements.txt...
echo.
"%VENV_PY%" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto install_failed
copy /y requirements.txt "%STAMP%" >nul
echo.
echo Installation terminee.
echo.

:launch
echo Demarrage de CadastrIA...
echo La page va s'ouvrir dans votre navigateur. Laissez cette fenetre ouverte.
echo Pour arreter : fermez cette fenetre.
echo.
"%VENV_PY%" scripts\run_platform.py --open %*
if errorlevel 1 goto launch_failed
exit /b 0

:venv_locked
echo.
echo Impossible de supprimer le dossier .venv : fermez les autres fenetres CadastrIA, puis relancez.
goto stop

:venv_failed
echo.
echo Impossible de preparer le dossier .venv. Lisez le message ci-dessus.
goto stop

:install_failed
echo.
echo L'installation des bibliotheques n'a pas abouti. Lisez le message ci-dessus.
echo Verifiez la connexion internet, puis relancez ce fichier : l'installation reprendra.
goto stop

:launch_failed
echo.
echo La plateforme ne s'est pas lancee. Lisez le message ci-dessus.
goto stop

:find_python
rem Python 3.13 en 64 bits : d'abord par le lanceur "py", sinon par "python".
set "PYTHON="
py -3.13 -c "import sys; sys.exit(sys.maxsize <= 2**32)" >nul 2>nul
if not errorlevel 1 set "PYTHON=py -3.13"
if defined PYTHON exit /b 0
python -c "import sys; sys.exit(sys.version_info[:2] != (3, 13) or sys.maxsize <= 2**32)" >nul 2>nul
if not errorlevel 1 set "PYTHON=python"
if defined PYTHON exit /b 0
echo CadastrIA a besoin de Python 3.13 en version 64 bits, introuvable sur cet ordinateur.
echo Python actuellement installe :
python --version 2>nul || echo   aucun
echo.
echo 1. Telechargez Python 3.13 sur https://www.python.org/downloads/windows/
echo    en choisissant une version 3.13 et "Windows installer (64-bit)".
echo 2. Pendant l'installation, cochez "Add python.exe to PATH".
echo 3. Relancez ce fichier.
exit /b 1

:stop
echo.
pause
exit /b 1
