# 🪪 OCR KTP API

**Production-ready REST API** for extracting structured data from Indonesian ID Cards (KTP) using HuggingFace's Donut Transformer model.

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3110/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688.svg)](https://fastapi.tiangolo.com)
[![HuggingFace](https://img.shields.io/badge/🤗_Model-ikmalalfaozi/donut--base--finetuned--ktp--sim--passport--v3-yellow.svg)](https://huggingface.co/ikmalalfaozi/donut-base-finetuned-ktp-sim-passport-v3)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED.svg)](https://www.docker.com)

---

## 📋 Daftar Isi

- [Fitur](#-fitur)
- [Arsitektur](#-arsitektur)
- [Teknologi](#-teknologi)
- [Struktur Project](#-struktur-project)
- [Instalasi & Setup](#-instalasi--setup)
- [Menjalankan Project](#-menjalankan-project)
- [API Endpoints](#-api-endpoints)
- [Contoh Request](#-contoh-request)
- [Docker Deployment](#-docker-deployment)
- [Testing API](#-testing-api)
- [Konfigurasi](#-konfigurasi)
- [Troubleshooting](#-troubleshooting)

---

## ✨ Fitur

- 🔍 **OCR KTP Indonesia** — Ekstraksi 13 field data dari kartu KTP
- 🚀 **FastAPI Async** — Endpoint asynchronous dengan performa tinggi
- 🤖 **Donut Transformer** — Model AI tanpa OCR engine tradisional
- 🖼️ **Image Preprocessing** — Resize, grayscale, threshold, denoise otomatis
- 📦 **Batch Processing** — Upload dan proses banyak gambar sekaligus
- ⏱️ **Benchmarking** — Endpoint khusus untuk mengukur performa
- 🔒 **Validasi File** — Cek tipe, ukuran, dan format file upload
- 🩺 **Health Check** — Monitoring status API dan model
- 📖 **Swagger Docs** — Dokumentasi API otomatis
- 🐳 **Docker Ready** — Dockerfile & Docker Compose siap deploy
- ⚡ **GPU Support** — Deteksi otomatis GPU dengan fallback ke CPU
- 🏗️ **Clean Architecture** — Struktur modular dan scalable

---

## 🏛️ Arsitektur

```
Client Request
       │
       ▼
┌─────────────┐
│   FastAPI    │  ← CORS, Logging, Error Handling
│  Middleware  │
└──────┬──────┘
       │
       ▼
┌─────────────┐
│   Routes    │  ← Validasi input & routing
└──────┬──────┘
       │
       ▼
┌─────────────┐
│  Services   │  ← Business logic & orchestration
└──────┬──────┘
       │
       ▼
┌─────────────┐     ┌────────────────┐
│   Models    │────▶│  HuggingFace   │
│  (Donut)    │     │  Transformer   │
└──────┬──────┘     └────────────────┘
       │
       ▼
┌─────────────┐
│   Utils     │  ← Image preprocessing & validation
└─────────────┘
```

---

## 🛠️ Teknologi

| Komponen         | Teknologi                          |
|------------------|------------------------------------|
| Framework        | FastAPI 0.115                      |
| Runtime          | Python 3.11                        |
| ML Model         | ikmalalfaozi/donut-base-finetuned-ktp-sim-passport-v3 (Donut) |
| ML Framework     | PyTorch 2.5, Transformers 4.47     |
| Image Processing | OpenCV, Pillow                     |
| Validation       | Pydantic v2                        |
| Server           | Uvicorn (ASGI)                     |
| Container        | Docker, Docker Compose             |

---

## 📂 Struktur Project

```
api-ocr/
├── app/
│   ├── __init__.py
│   ├── main.py                 # FastAPI app factory & middleware
│   ├── api/
│   │   ├── __init__.py
│   │   └── routes/
│   │       ├── __init__.py
│   │       ├── health.py       # GET / dan GET /health
│   │       └── ocr.py          # POST /ocr/ktp, /ocr/ktp/batch, /ocr/ktp/benchmark
│   ├── core/
│   │   ├── __init__.py
│   │   ├── config.py           # Environment configuration (pydantic-settings)
│   │   ├── exceptions.py       # Custom exception classes
│   │   └── logging.py          # Logging setup
│   ├── dependencies/
│   │   ├── __init__.py
│   │   └── deps.py             # FastAPI dependency injection
│   ├── models/
│   │   ├── __init__.py
│   │   └── model_manager.py    # ML model lifecycle (load/unload)
│   ├── schemas/
│   │   ├── __init__.py
│   │   └── ktp.py              # Pydantic request/response schemas
│   ├── services/
│   │   ├── __init__.py
│   │   └── ocr_service.py      # OCR business logic
│   └── utils/
│       ├── __init__.py
│       ├── image_processing.py # Preprocessing pipeline
│       └── validators.py       # File validation utilities
├── main.py                     # Uvicorn entry point
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .env.example
├── .gitignore
├── .dockerignore
└── README.md
```

---

## 🚀 Instalasi & Setup

### Prasyarat

- Python 3.11+
- pip
- (Opsional) NVIDIA GPU + CUDA untuk akselerasi

### 1. Clone Repository

```bash
git clone <repository-url>
cd api-ocr
```

### 2. Buat Virtual Environment

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

> **💡 GPU Support:** Untuk menggunakan GPU, install PyTorch versi CUDA:
> ```bash
> pip install torch --index-url https://download.pytorch.org/whl/cu121
> ```

### 4. Setup Environment

```bash
# Copy file konfigurasi
cp .env.example .env

# Edit sesuai kebutuhan
# nano .env  (Linux) atau notepad .env (Windows)
```

---

## ▶️ Menjalankan Project

### Development Mode

```bash
# Cara 1: Langsung via Python
python main.py

# Cara 2: Via Uvicorn dengan auto-reload
uvicorn app.main:app --host 0.0.0.0 --port 8080 --reload
```

### Production Mode

```bash
# Single worker
uvicorn app.main:app --host 0.0.0.0 --port 8080

# Multiple workers (tanpa --reload)
uvicorn app.main:app --host 0.0.0.0 --port 8080 --workers 4
```

API akan berjalan di: **http://localhost:8080**

### Akses Dokumentasi

| URL                              | Deskripsi            |
|----------------------------------|----------------------|
| http://localhost:8080/docs       | Swagger UI           |
| http://localhost:8080/redoc      | ReDoc                |
| http://localhost:8080/openapi.json | OpenAPI Spec       |

---

## 📡 API Endpoints

| Method | Endpoint              | Deskripsi                          |
|--------|-----------------------|------------------------------------|
| GET    | `/`                   | Status API                         |
| GET    | `/health`             | Health check (model, device, uptime) |
| POST   | `/ocr/ktp`            | Ekstraksi single KTP image         |
| POST   | `/ocr/ktp/batch`      | Ekstraksi batch (multiple images)  |
| POST   | `/ocr/ktp/benchmark`  | Benchmark dengan detail timing     |

### Response Fields (KTP Data)

| Field              | Tipe   | Deskripsi                 |
|--------------------|--------|---------------------------|
| `nik`              | string | Nomor Induk Kependudukan  |
| `nama`             | string | Nama lengkap              |
| `tempat_lahir`     | string | Tempat lahir              |
| `tanggal_lahir`    | string | Tanggal lahir (DD-MM-YYYY)|
| `jenis_kelamin`    | string | LAKI-LAKI / PEREMPUAN     |
| `alamat`           | string | Alamat lengkap            |
| `rt_rw`            | string | RT/RW                     |
| `kelurahan`        | string | Kelurahan/Desa            |
| `kecamatan`        | string | Kecamatan                 |
| `agama`            | string | Agama                     |
| `status_perkawinan`| string | Status perkawinan         |
| `pekerjaan`        | string | Pekerjaan                 |
| `kewarganegaraan`  | string | WNI / WNA                 |

---

## 📝 Contoh Request

### cURL

#### Status API
```bash
curl -X GET http://localhost:8080/
```

#### Health Check
```bash
curl -X GET http://localhost:8080/health
```

#### Single KTP OCR
```bash
curl -X POST http://localhost:8080/ocr/ktp \
  -H "accept: application/json" \
  -F "file=@/path/to/ktp_image.jpg"
```

#### Batch KTP OCR
```bash
curl -X POST http://localhost:8080/ocr/ktp/batch \
  -H "accept: application/json" \
  -F "files=@/path/to/ktp1.jpg" \
  -F "files=@/path/to/ktp2.jpg" \
  -F "files=@/path/to/ktp3.png"
```

#### Benchmark
```bash
curl -X POST http://localhost:8080/ocr/ktp/benchmark \
  -H "accept: application/json" \
  -F "file=@/path/to/ktp_image.jpg"
```

### Postman

#### Single KTP OCR

1. **Method:** `POST`
2. **URL:** `http://localhost:8080/ocr/ktp`
3. **Body:**
   - Pilih tab **Body** → **form-data**
   - Key: `file` (ubah tipe ke **File**)
   - Value: Pilih file gambar KTP
4. **Send**

#### Batch KTP OCR

1. **Method:** `POST`
2. **URL:** `http://localhost:8080/ocr/ktp/batch`
3. **Body:**
   - Pilih tab **Body** → **form-data**
   - Key: `files` (ubah tipe ke **File**) — tambahkan beberapa row dengan key yang sama
   - Value: Pilih file gambar KTP untuk setiap row
4. **Send**

#### Benchmark

1. **Method:** `POST`
2. **URL:** `http://localhost:8080/ocr/ktp/benchmark`
3. **Body:**
   - Pilih tab **Body** → **form-data**
   - Key: `file` (ubah tipe ke **File**)
   - Value: Pilih file gambar KTP
4. **Send**

### Contoh Response

#### Single KTP OCR — Success
```json
{
  "success": true,
  "data": {
    "nik": "3273012345670001",
    "nama": "BUDI SANTOSO",
    "tempat_lahir": "BANDUNG",
    "tanggal_lahir": "01-01-1990",
    "jenis_kelamin": "LAKI-LAKI",
    "alamat": "Jl. Merdeka No. 17",
    "rt_rw": "001/002",
    "kelurahan": "SUKAJADI",
    "kecamatan": "CICENDO",
    "agama": "ISLAM",
    "status_perkawinan": "BELUM KAWIN",
    "pekerjaan": "PROGRAMMER",
    "kewarganegaraan": "WNI"
  },
  "processing_time_ms": 1523.45,
  "message": "KTP data extracted successfully"
}
```

#### Benchmark Response
```json
{
  "success": true,
  "data": { "nik": "3273012345670001", "..." : "..." },
  "benchmark": {
    "image_loading_ms": 12.34,
    "preprocessing_ms": 45.67,
    "inference_ms": 1420.89,
    "parsing_ms": 2.15,
    "total_ms": 1481.05,
    "device": "cuda",
    "raw_text_length": 256
  }
}
```

#### Error Response
```json
{
  "success": false,
  "error": "File type '.pdf' is not supported. Allowed: .jpg, .jpeg, .png",
  "details": null
}
```

---

## 🐳 Docker Deployment

### Build & Run (CPU)

```bash
# Build image
docker build -t ocr-ktp-api .

# Run container
docker run -d \
  --name ocr-ktp-api \
  -p 8080:8080 \
  -v ocr-model-cache:/app/model_cache \
  --env-file .env \
  ocr-ktp-api
```

### Docker Compose

```bash
# Copy environment file
cp .env.example .env

# Build and start
docker compose up -d --build

# View logs
docker compose logs -f api

# Stop
docker compose down
```

### GPU Deployment

Edit `docker-compose.yml` — uncomment bagian `api-gpu` dan comment bagian `api`, lalu:

```bash
docker compose up -d --build
```

> **⚠️ Prasyarat GPU:**
> - NVIDIA Driver terinstall
> - [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) terinstall

---

## 🧪 Testing API

### Menggunakan Swagger UI

1. Buka browser: **http://localhost:8080/docs**
2. Klik endpoint yang ingin ditest
3. Klik **"Try it out"**
4. Upload file dan klik **"Execute"**

### Menggunakan HTTPie

```bash
# Install httpie
pip install httpie

# Test status
http GET :8080/

# Test health
http GET :8080/health

# Test OCR
http -f POST :8080/ocr/ktp file@ktp.jpg
```

### Menggunakan Python (httpx)

```python
import httpx

# Single OCR
with open("ktp.jpg", "rb") as f:
    response = httpx.post(
        "http://localhost:8080/ocr/ktp",
        files={"file": ("ktp.jpg", f, "image/jpeg")}
    )
    print(response.json())

# Batch OCR
files = [
    ("files", ("ktp1.jpg", open("ktp1.jpg", "rb"), "image/jpeg")),
    ("files", ("ktp2.jpg", open("ktp2.jpg", "rb"), "image/jpeg")),
]
response = httpx.post("http://localhost:8080/ocr/ktp/batch", files=files)
print(response.json())
```

---

## ⚙️ Konfigurasi

Semua konfigurasi dilakukan melalui file `.env` atau environment variables:

| Variable            | Default                        | Deskripsi                        |
|---------------------|--------------------------------|----------------------------------|
| `APP_NAME`          | `OCR KTP API`                  | Nama aplikasi                    |
| `APP_VERSION`       | `1.0.0`                        | Versi                            |
| `DEBUG`             | `false`                        | Mode debug                       |
| `HOST`              | `0.0.0.0`                      | Host server                      |
| `PORT`              | `8080`                         | Port server                      |
| `WORKERS`           | `1`                            | Jumlah worker uvicorn            |
| `MODEL_NAME`        | `ikmalalfaozi/donut-base-finetuned-ktp-sim-passport-v3`    | Model HuggingFace                |
| `MODEL_CACHE_DIR`   | `./model_cache`                | Direktori cache model            |
| `USE_GPU`           | `true`                         | Gunakan GPU jika tersedia        |
| `MAX_FILE_SIZE_MB`  | `10`                           | Maks ukuran file (MB)            |
| `MAX_BATCH_SIZE`    | `10`                           | Maks file per batch              |
| `ENABLE_GRAYSCALE`  | `false`                        | Aktifkan preprocessing grayscale |
| `ENABLE_THRESHOLD`  | `false`                        | Aktifkan threshold binarization  |
| `ENABLE_DENOISE`    | `false`                        | Aktifkan denoising               |
| `LOG_LEVEL`         | `INFO`                         | Level logging                    |

---

## ❓ Troubleshooting

### Model download lambat
Model akan di-download saat pertama kali start (~800MB). Setelah itu akan di-cache di `model_cache/`.

### CUDA out of memory
- Kurangi `MODEL_MAX_LENGTH` di `.env`
- Atau set `USE_GPU=false` untuk fallback ke CPU

### File upload ditolak
- Pastikan format file: `.jpg`, `.jpeg`, atau `.png`
- Pastikan ukuran file < `MAX_FILE_SIZE_MB` (default 10MB)

### Port sudah digunakan
```bash
# Ganti port di .env
PORT=8080

# Atau langsung via CLI
uvicorn app.main:app --port 8080
```

---

## 📜 Lisensi

MIT License — lihat file [LICENSE](LICENSE) untuk detail.

---

**Dibuat dengan ❤️ menggunakan FastAPI & HuggingFace Transformers**
