@echo off
title Pushing EFFResNetUnifiedV3 to GitHub
cd /d "%~dp0"
echo ============================================================
echo   Initializing & Pushing EFFResNetUnifiedV3 to GitHub
echo   Remote: https://github.com/Anishithavaram-4242/Deep_Fake.git
echo ============================================================
echo.
if not exist ".git" (
    git init
    git branch -M main
    git remote add origin https://github.com/Anishithavaram-4242/Deep_Fake.git
)
git add .
git commit -m "Add EFFResNetUnifiedV3 & v3.1 DG complete project, figures, PDF report, and IEEE paper"
git push -u origin main
echo.
echo ============================================================
echo   Done! Check the status above.
echo ============================================================
pause
