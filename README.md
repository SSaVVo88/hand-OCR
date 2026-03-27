# Polish Handwriting OCR (Hand-OCR) - Full Setup Guide

This project provides an end-to-end Optical Character Recognition (OCR) pipeline for digitizing Polish handwriting. It takes raw PDF scans, splits them into pages, preprocesses them, segments individual lines, normalizes those crops, and trains a Hugging Face TrOCR (Transformer-based OCR) model. A FastAPI backend is finally used to serve and test the trained model.

---

## ⚙️ Prerequisites (Poppler)

Since this project processes PDF files into images, you must have **Poppler** installed on your system before running the Python scripts.

### Windows (Native)
You need to download Poppler for Windows and add it to your system PATH.
1. Download the latest Poppler for Windows release (e.g., from [oschwartz10612/poppler-windows](https://github.com/oschwartz10612/poppler-windows/releases/)).
2. Extract the downloaded `.zip` file to a stable location (e.g., `C:\Program Files\poppler`).
3. Add the `bin` folder inside the extracted directory to your System PATH:
   - Search for **"Edit the system environment variables"** in the Windows Start Menu.
   - Click **Environment Variables**.
   - Under "System variables", select the `Path` variable and click **Edit**.
   - Click **New** and add the path to the `bin` folder (e.g., `C:\Program Files\poppler\Library\bin`).
   - Click OK, close the windows, and **restart your terminal/command prompt**.

### macOS
Install Poppler using Homebrew:
```bash
brew install poppler
```

### Linux (Ubuntu/Debian)
Install Poppler using apt:
```bash
sudo apt-get update
sudo apt-get install poppler-utils
```

---

## 🚀 Installation & Setup

Python 3.9+ is recommended. Open your terminal (Command Prompt/PowerShell on Windows, or Terminal on macOS/Linux).

### 1. Clone the Repository
```bash
git clone https://github.com/YOUR_USERNAME/hand-OCR.git
cd hand-OCR
```

### 2. Set Up a Python Virtual Environment
Isolate project dependencies by creating a virtual environment.

**Create the environment:**
```bash
python -m venv .venv
```

**Activate the environment:**
- **Windows (Command Prompt):**
  ```cmd
  .venv\Scripts\activate.bat
  ```
- **Windows (PowerShell):**
  ```powershell
  .venv\Scripts\Activate.ps1
  ```
- **macOS / Linux:**
  ```bash
  source .venv/bin/activate
  ```

### 3. Install Requirements
With the virtual environment active (you should see `(.venv)` in your prompt), install the required Python packages:
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## 📂 Data Preparation & Processing

Before training, you must process the raw PDF scans into individual labeled line crops.

1. Create a `data/raw/` branch (if it doesn't exist) and place your raw scanned PDF files there:
   - **Windows:** `mkdir data\raw`
   - **macOS/Linux:** `mkdir -p data/raw`
2. Ensure you have the ground truth labeling dataset (usually `data/lines.csv` mapped to scans) ready as well.

With your virtual environment active, run the preprocessing stages in the exact order below from the root of the project:

### Stage 1: Convert PDFs to Pages
Splits the large PDF documents into single-page raw image files.
```bash
python src/ocr_model/stage21_pdf_to_pages.py
```

### Stage 2: Page Preprocessing
Applies adaptive thresholding, binarization, and rotation correction (deskewing) to the raw pages.
```bash
python src/ocr_model/stage21_preprocess_page.py
```

### Stage 3: Line Segmentation
Uses projection profiles on the preprocessed pages to slice the document horizontally into individual text line crops.
```bash
python src/ocr_model/stage21_line_segmentation.py
```

### Stage 4: Line Normalization 
Applies standard resizing, padding, and uniform background cleanup to the extracted line crops so the machine learning model gets consistent input dimensions.
```bash
python src/ocr_model/stage21_line_normalisation.py
```

---

## 📝 The Manifest Process (How Data Links to Labels)

At this stage in the pipeline, you need to use **manifests**.
A manifest (like `lines.csv`) is simply a map connecting the generated `.png` image crops to their actual ground truth text transcriptions. 
* The training script relies on this manifest file to know exactly what text it should be learning to predict when it looks at an image matching a specific filename. 
* If you modify, merge, or remove data, you **must update the manifest** so the image filenames align correctly with the transcription column. Missing or unaligned filenames will crash the training loader.

---

## 🧠 Training the Model

Once your `.png` line crops are normalized and your manifest points accurately to all ground truths, you can start fine-tuning the TrOCR model. 
```bash
python src/ocr_model/stage3_train_trocr.py
```
*(Note: If you are iterating on the architecture, you might run the `stage3_train_trocr_v2.py` script. The training script will download the base HuggingFace model, iterate over the normalized line data based on the manifest, and save the fine-tuned model weights to the `models/` directory).*

---

## 🌐 Running the Web API Backend

To interact with your newly trained model and see how it performs, you'll need to spin up the FastAPI service.

To start the local development server:
```bash
uvicorn src.app.API:app --reload --host 0.0.0.0 --port 8000
```

Once running, you can connect your frontend application to these endpoints, or you can manually test uploading images directly to the automatic API documentation at:
* **Swagger UI:** [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
* **ReDoc:** [http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc)
