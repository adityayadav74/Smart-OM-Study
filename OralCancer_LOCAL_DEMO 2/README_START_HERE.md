# OralCancer — local demo

This ZIP includes your **actual trained four-class MobileNetV3-Small model** (`smart_four_class/model.pt`) and its fitted calibration/centroid files. You do not need Colab, Google Drive, a dataset download, or a GPU. The software runs locally using your computer's CPU. An internet connection is needed **only to install Python dependencies the first time**.

## Mac (recommended)

1. Install **Python 3.11 or 3.12** from [python.org](https://www.python.org/downloads/) if it is not already installed.
2. Unzip `OralCancer_LOCAL_DEMO.zip`.
3. Open **Terminal**, type `cd ` (with a space), drag the extracted `OralCancer_LOCAL_DEMO` folder into the Terminal window and press Enter.
4. Run `bash start_mac.command`.
5. The first run installs packages in `.venv`. Then a browser window should open at **http://127.0.0.1:7860**.
6. Upload an authorized JPG or PNG image, click **Analyze Image**, and view the classification scores. To stop, press **Ctrl+C** in Terminal.

On some macOS systems double-clicking a downloaded `.command` is blocked by Gatekeeper. Running with `bash` in Terminal is reliable.

## Windows

1. Install **Python 3.11 or 3.12** from python.org; enable **Add Python to PATH** during installation.
2. Unzip the file and double-click `start_windows.bat` inside the extracted folder.
3. The first run installs packages; then visit **http://127.0.0.1:7860**.
4. Keep the black terminal window open while demonstrating. Press **Ctrl+C** or close it to stop the app.

## Linux

Unzip, install Python 3.11+ with venv, then run `bash start_linux.sh`.

## If the browser does not open automatically

Manually open **http://127.0.0.1:7860** after the startup logs print the local URL. If port 7860 is already in use, close any other Gradio server using the port.

## Manual start (all platforms)

```bash
python -m venv .venv
# Mac/Linux: source .venv/bin/activate
# Windows: .venv\Scripts\activate
python -m pip install -r requirements-demo.txt
python verify_local.py
python run_local.py
```

## What the demo shows

The uploaded image remains on your local machine. The model returns four *research classification scores* (Normal, Variation from Normal, OPMD and Oral Cancer), plus an experimental UNKNOWN/UNCERTAIN flag based on previously calibrated novelty signals. No data is sent to a public `gradio.live` link because `share=False` and the server binds to `127.0.0.1`. Gradio may collect optional telemetry unless disabled; this launcher sets `GRADIO_ANALYTICS_ENABLED=False`.

**Important limitations:** This is an academic research prototype, not a medical diagnosis tool. The included seed-42 model used unverified patient grouping for cancer images; its UNKNOWN flag has not been clinically validated. Do not use it to assess anyone's health. Avoid uploading patient-identifiable images to an untrusted environment.
