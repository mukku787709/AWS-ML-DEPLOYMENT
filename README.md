# AWS ML Deployment: FastAPI + PyTorch + Hugging Face on EC2

Production-ready NLP sentiment inference API built with **FastAPI**, **PyTorch**, and **Hugging Face Transformers**, containerized with **Docker Compose** behind **Nginx**, and automated with **GitHub Actions** CI/CD to **AWS EC2**.

## Architecture

```
Client ──▶ Nginx (:80) ──▶ FastAPI + Uvicorn (:8000) ──▶ PyTorch / DistilBERT
                                                             │
                                                    hf_cache Docker Volume
```

## Project Structure

```
.
├── .github/workflows/ci-cd-ec2.yml   # Runs lint + pytest, deploys to EC2 on push to main
├── app/
│   ├── config.py                     # Environment-driven Pydantic settings
│   ├── main.py                       # FastAPI app (/health, /predict, /predict/batch)
│   ├── model.py                      # PyTorch + Hugging Face model wrapper
│   └── schemas.py                    # Request/response validation schemas
├── nginx/
│   └── nginx.conf                    # Reverse proxy configuration
├── scripts/
│   ├── download_model.py             # Pre-cache Hugging Face weights
│   └── ec2-setup.sh                  # Ubuntu EC2 Docker + UFW bootstrap script
├── tests/
│   ├── conftest.py                   # Mock predictor fixture for fast tests
│   └── test_api.py                   # API endpoint and validation tests
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── requirements-dev.txt
```

---

## 1. Local Development

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt

cp .env.example .env
uvicorn app.main:app --reload --port 8000
```

Run tests and linter:

```bash
ruff check app tests scripts
pytest -v
```

### API Endpoints

- `GET /` — Service metadata
- `GET /health` — Readiness check (`200` when model is loaded, `503` otherwise)
- `GET /docs` — Interactive Swagger UI
- `POST /predict` — Single-text sentiment prediction
- `POST /predict/batch` — Batch sentiment prediction (up to 32 texts)

Example request:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Deploying ML models on AWS EC2 with FastAPI works great!"}'
```

---

## 2. Run Locally with Docker Compose

```bash
cp .env.example .env
docker compose up --build -d
curl http://localhost/health
```

---

## 3. Push & Update on GitHub

If you haven't created a GitHub repository yet, create an empty repo on GitHub (e.g., `aws-ml-deployment`), then run:

```bash
git remote add origin https://github.com/<your-username>/<your-repo>.git
git push -u origin main
```

For future updates:

```bash
git add .
git commit -m "Describe your change"
git push origin main
```

---

## 4. Deploy to AWS EC2

### Step A: Launch an EC2 Instance
1. Launch an **Ubuntu 22.04 or 24.04 LTS** EC2 instance (recommended: **`t3.medium`** or **`t3.large`** with at least 4 GB RAM and 20 GB EBS storage for PyTorch + Hugging Face weights).
2. Configure the **Security Group** inbound rules:
   - `22` (SSH) from your IP
   - `80` (HTTP) from `0.0.0.0/0`
   - `443` (HTTPS) from `0.0.0.0/0` (if adding TLS)

### Step B: Bootstrap the EC2 Instance
SSH into your EC2 instance and run:

```bash
sudo mkdir -p /opt/aws-ml-deployment
sudo chown "$USER":"$USER" /opt/aws-ml-deployment
git clone https://github.com/<your-username>/<your-repo>.git /opt/aws-ml-deployment
cd /opt/aws-ml-deployment

chmod +x scripts/ec2-setup.sh
./scripts/ec2-setup.sh
newgrp docker

cp .env.example .env
docker compose up --build -d
```

Verify on EC2:

```bash
curl -s http://localhost/health
```

### Step C: Enable Auto-Deploy via GitHub Actions
In your GitHub repository go to **Settings → Secrets and variables → Actions** and add:

| Secret Name | Value |
| --- | --- |
| `EC2_HOST` | Public IP or DNS of your EC2 instance |
| `EC2_USER` | `ubuntu` (default for Ubuntu AMI) |
| `EC2_SSH_KEY` | Contents of your EC2 `.pem` private key |
| `EC2_APP_DIR` | `/opt/aws-ml-deployment` (optional; defaults to this path) |

Once configured, every `git push origin main` runs `ruff` + `pytest` and automatically redeploys the updated containers to EC2.
# AWS-ML-DEPLOYMENT
