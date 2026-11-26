@echo off
echo ==========================================
echo  DataTrust - Real vs Synthetic Detector
echo  One-Click Windows Setup
echo ==========================================
echo.

echo [1/3] Upgrading pip...
python -m pip install --upgrade pip

echo.
echo [2/3] Installing all dependencies...
python -m pip install -r requirements.txt

echo.
echo [3/3] Running dataset download pipeline...
python scripts/download_datasets.py

echo.
echo ==========================================
echo  Setup complete!
echo  To train the model, run:
echo    python scripts/generate_synthetic.py
echo    python scripts/create_training_data.py
echo    python scripts/train_model.py
echo.
echo  To launch the application, run:
echo    streamlit run app.py
echo  OR double-click run_app.bat
echo ==========================================
pause
