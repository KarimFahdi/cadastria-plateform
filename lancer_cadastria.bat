@echo off
rem Lance la plateforme CadastrIA et ouvre la page dans le navigateur.
rem Double-cliquez sur ce fichier. Fermez la fenetre pour arreter.
title CadastrIA
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
    echo Python est introuvable sur cet ordinateur.
    echo Installez Python 3 depuis https://www.python.org puis relancez.
    pause
    exit /b 1
)

echo Demarrage de CadastrIA...
echo La page va s'ouvrir dans votre navigateur. Laissez cette fenetre ouverte.
echo Pour arreter : fermez cette fenetre.
echo.

python scripts\run_platform.py --open %*
if errorlevel 1 (
    echo.
    echo La plateforme ne s'est pas lancee. Lisez le message ci-dessus.
    pause
)
