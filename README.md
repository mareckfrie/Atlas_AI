# Taipei Edge GeoGuessr

Vollständiges **Offline-Edge-AI-Projekt** zur visuellen Eigenlokalisierung (*Visual Place Recognition*) in Taipeh – entwickelt auf Windows und ausgelegt für die 1:1-Ausführung auf einem **Qualcomm Arduino UNO Q** (Debian Linux, 4 GB RAM, 32 GB Speicher, USB-HD-Kamera).

Das System nimmt 4 Fotos im 90°-Abstand im Uhrzeigersinn auf (0°, 90°, 180°, 270° relativ zu einer beliebigen Startrichtung), berechnet über ein nach ONNX exportiertes **CosPlace-Modell (ResNet-18 Backbone, 512D)** die vier Bild-Embeddings und bestimmt offline per **rotationsinvarianter Kosinus-Ähnlichkeit** den wahrscheinlichsten GPS-Standort in einer kompakten lokalen `float16`-Vektordatenbank.

---

## Projektstruktur & Strikte Architektur-Trennung

```text
Final Edge AI/
├── config.py                         # Zentrale Parameter (BBox, 224x224, 512D, Pfade)
├── .env.example                      # Vorlage für MAPILLARY_ACCESS_TOKEN
├── requirements_pc.txt               # PC-Abhängigkeiten (inkl. PyTorch, ONNX, Mapillary)
├── requirements_edge.txt             # Schlanke Edge-Abhängigkeiten (NUR onnxruntime, opencv, numpy)
│
├── pc_pipeline/                      # 1. OFFLINE-VORBEREITUNG (nur auf dem Entwicklungs-PC)
│   ├── 1_fetch_mapillary.py          # Lädt 360°-Panoramen via Mapillary Graph API v4 (+ Auto-Tiling)
│   ├── 2_slice_panoramas.py          # Projiziert 360°-Panoramen in je 4x 90°-Perspektiven (cv2.remap)
│   └── 3_export_and_build_db.py      # Exportiert CosPlace nach ONNX (+ INT8) & baut taipei_db.npz
│
├── data/                             # Zwischenspeicher der PC-Pipeline (bleibt auf dem PC)
│   ├── raw_panos/                    # Heruntergeladene 360°-Panoramabilder (<id>.jpg)
│   ├── sliced/                       # Entzerrte Perspektivbilder (<id>/000.jpg .. 270.jpg)
│   └── metadata.json                 # GPS-Koordinaten & Kompasswinkel aller Standorte
│
└── edge_app/                         # 2. LIVE-EDGE-APP (für Arduino UNO Q – KEIN PyTorch!)
    ├── locate.py                     # CLI-Lokalisierung (--camera / --test-dir) + Latenz-Benchmark
    ├── models/
    │   ├── cosplace_r18.onnx         # Exportiertes FP32-Modell
    │   └── cosplace_r18_int8.onnx    # Dynamisch INT8-quantisiertes Modell
    └── data/
        └── taipei_db.npz             # Kompakte Offline-Vektordatenbank (float16 Embeddings + GPS)
```

---

## Teil 1: Vorbereitung & Test auf dem Windows-PC

### 1. Virtuelle Umgebung & Pakete installieren
Mit **venv**:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements_pc.txt
```
*(Alternativ mit **Anaconda / Conda**, empfohlen Python 3.11–3.12 für maximale ONNX/PyTorch-Wheel-Kompatibilität:)*
```powershell
conda create -n taipei-geo python=3.12 -y
conda activate taipei-geo
pip install -r requirements_pc.txt
```

### 2. Mapillary Access Token konfigurieren
Kopiere `.env.example` zu `.env` und trage deinen Token aus dem [Mapillary Developer Dashboard](https://www.mapillary.com/dashboard/developers) ein:
```powershell
Copy-Item .env.example .env
# In .env eintragen: MAPILLARY_ACCESS_TOKEN=MLY|...
```

### 3. Offline-Pipeline ausführen

**Schritt 1 – 360°-Panoramen aus Taipeh herunterladen:**
```powershell
# Standard-Testgebiet in Taipeh (121.530,25.040,121.538,25.046):
python pc_pipeline/1_fetch_mapillary.py

# Später für ganz Taipeh (automatisches Tiling < 0.01 Quadratgrad + 15m Mindestabstand):
python pc_pipeline/1_fetch_mapillary.py --full-taipei --min-distance-m 15
```

**Schritt 2 – Panoramen in 4 unverzerrte Perspektiven (0°, 90°, 180°, 270°) umrechnen:**
```powershell
python pc_pipeline/2_slice_panoramas.py
```

**Schritt 3 – CosPlace (ResNet-18) nach ONNX (+ INT8) exportieren & Datenbank bauen:**
```powershell
python pc_pipeline/3_export_and_build_db.py
```
> **Tipp:** Mit `python pc_pipeline/3_export_and_build_db.py --export-only` lässt sich der reine ONNX-/INT8-Export auch schon vor dem Mapillary-Download testen.

### 4. Lokaler Funktionstest auf dem PC
```powershell
# A) Schneller Offline-Test mit 4 Perspektivbildern eines beliebigen Referenzorts:
python edge_app/locate.py --test-dir data/sliced/<EINE_PANO_ID>

# B) Vergleich mit dem dynamisch INT8-quantisierten Modell:
python edge_app/locate.py --test-dir data/sliced/<EINE_PANO_ID> --int8

# C) Live-Test mit angeschlossener USB-Webcam (Leertaste/Enter für 4 Aufnahmen):
python edge_app/locate.py --camera
```

---

## Teil 2: Deployment auf den Qualcomm Arduino UNO Q (Debian Linux)

### 1. Welche Dateien müssen kopiert werden?
Auf den Arduino UNO Q werden **ausschließlich** die schlanken Laufzeitdateien übertragen (weder PyTorch noch die großen Rohdaten aus `data/` oder `pc_pipeline/` werden benötigt):

- `requirements_edge.txt`
- `config.py` *(optional – `edge_app/locate.py` besitzt identische Fallback-Defaults und läuft auch komplett eigenständig)*
- `edge_app/` inklusive:
  - `edge_app/locate.py`
  - `edge_app/models/cosplace_r18.onnx` *(und optional `cosplace_r18_int8.onnx`)*
  - `edge_app/data/taipei_db.npz`

Übertragung z. B. per `scp` vom Windows-PC aus:
```powershell
scp -r requirements_edge.txt config.py edge_app user@<ARDUINO_UNO_Q_IP>:~/taipei_geoguessr/
```

### 2. Installation auf dem Arduino UNO Q
```bash
cd ~/taipei_geoguessr
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements_edge.txt
```
*(Falls auf Debian kein X11/Desktop installiert ist, kann in `requirements_edge.txt` alternativ auch `opencv-python-headless` genutzt werden – `locate.py` erkennt SSH-/Headless-Betrieb automatisch.)*

### 3. Live-Ausführung & Edge-Benchmark auf dem Board
```bash
# Standardmodus mit USB-Kamera (4x 90° im Uhrzeigersinn per Leertaste/Enter):
python edge_app/locate.py --camera

# Explizit im reinen SSH-Terminal-Modus ohne Monitor & Speichern der 4 Fotos:
python edge_app/locate.py --camera --headless --save-captures

# Benchmark: FP32 vs. INT8 sowie feste CPU-Thread-Anzahl testen:
python edge_app/locate.py --camera --int8 --threads 4
```

Das Terminal gibt anschließend die **Top-3 GPS-Koordinaten**, den **Kosinus-Konfidenz-Score**, die **geschätzte Himmelsrichtung des ersten Fotos**, direkte **Google-Maps-Links** sowie die aufgeschlüsselten **Preprocessing-, ONNX-Inferenz- und Matching-Latenzen in Millisekunden** aus.
