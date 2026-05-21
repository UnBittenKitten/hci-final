@echo off
echo === Visualizador de Imagenes por Gestos — setup ===

python -m venv .venv
if errorlevel 1 (
    echo ERROR: failed to create virtual environment. Is Python 3.9+ installed?
    pause & exit /b 1
)

call .venv\Scripts\activate.bat

echo Installing dependencies...
.venv\Scripts\python.exe -m pip install --upgrade pip --quiet
.venv\Scripts\pip install -r requirements.txt

echo.
echo Downloading MediaPipe models...
.venv\Scripts\python.exe download_models.py

echo.
echo === Setup complete! ===
echo Put your images in the images\ folder:
echo   images\image1.*  (sonrisa)
echo   images\image2.*  (ambas palmas abiertas)
echo   images\image3.*  (pulgar arriba)
echo   images\image4.*  (senal de paz)
echo Supported formats: .jpg .jpeg .png .bmp .webp
echo.
echo Run the app with:  run.bat
pause
