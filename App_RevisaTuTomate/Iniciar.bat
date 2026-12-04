@echo off
chcp 65001 >nul
title Revisa tu tomate
cd /d "%~dp0servidor"

where node >nul 2>nul
if errorlevel 1 (
  echo.
  echo   Falta instalar Node.js. Descargalo de https://nodejs.org ^(boton LTS^),
  echo   instalalo y vuelve a abrir este archivo.
  echo.
  pause
  exit /b
)

if not exist node_modules (
  echo.
  echo   Preparando la aplicacion por primera vez. Esto tarda un par de minutos...
  call npm install --omit=dev
)

echo.
echo   Abriendo "Revisa tu tomate"... en unos segundos se abrira el navegador.
echo.
node servidor.js
echo.
echo   La aplicacion se detuvo. Si ves un error arriba, copialo y compartelo.
pause
