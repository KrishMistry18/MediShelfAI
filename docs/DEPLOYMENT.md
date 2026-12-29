# MediShelf AI — Deployment Guide & Staging Operations

This document provides verified instructions for deploying **MediShelf AI** locally with Docker Compose or to cloud staging platforms.

---

## 1. System Architecture & Hosting Topology

MediShelf AI consists of two services:

```text
               [ Public Web Client (Browser) ]
                             |
             +---------------+---------------+
             |                               |
             v                               v
   [ Frontend Service ]            [ Backend Service ]
   - TanStack Start / React 19     - FastAPI (Python 3.11)
   - Nitro Node server (:8080)     - PyTorch 2.6 (CPU MobileNetV3-Small)
   - VITE_API_BASE_URL baked at    - EasyOCR 1.7.2 (CRAFT + CRNN)
     build time                    - scikit-learn 1.9.0 GradientBoosting
                                   - Knowledge Base (27,326 records, FTS5)
                                   - App DB (SQLite / PostgreSQL)
```

> [!IMPORTANT]
> Because the inference backend requires PyTorch, EasyOCR, and scikit-learn with bundled model artifacts and SQLite FTS5 indexes, it must run on a containerized or VM host (Docker, Render, Railway, Fly.io, AWS/GCP), not on edge-only serverless runtimes.

---

## 2. Environment Variables

### Frontend (build-time + runtime)

| Variable            |     Phase      |         Default         | Description                                                                                                                          |
| :------------------ | :------------: | :---------------------: | :----------------------------------------------------------------------------------------------------------------------------------- |
| `VITE_API_BASE_URL` | **Build time** | `http://127.0.0.1:8000` | Full `https://` or `http://` URL of the FastAPI backend. Must be supplied when running `npm run build` or as a Docker `--build-arg`. |
| `NODE_ENV`          |    Runtime     |      `production`       | Node.js execution environment.                                                                                                       |
| `PORT`              |    Runtime     |         `8080`          | Port for the Nitro server.                                                                                                           |

### Backend (`backend/.env` or Container Environment)

| Variable          |          Default           | Description                                                                                                                  |
| :---------------- | :------------------------: | :--------------------------------------------------------------------------------------------------------------------------- |
| `ENVIRONMENT`     |       `development`        | Set to `staging` or `production` outside local dev (disables permissive localhost CORS regex).                               |
| `PROJECT_NAME`    |       `MediShelf AI`       | API title surfaced on `/docs` and `/api/health`.                                                                             |
| `VERSION`         |          `0.1.0`           | API semantic version.                                                                                                        |
| `DEBUG`           |          `False`           | Keep `False` in staging/production so SQL echo and tracebacks stay suppressed.                                               |
| `DATABASE_URL`    | `sqlite:///./medishelf.db` | SQLAlchemy connection string. Docker Compose sets `sqlite:////app/data/medishelf.db` so it persists inside the named volume. |
| `CORS_ORIGINS`    |           `None`           | Comma-separated allow-list of frontend origins (overrides `ALLOWED_ORIGINS`).                                                |
| `ALLOWED_ORIGINS` |    localhost dev ports     | Default origin allow-list when `CORS_ORIGINS` is unset.                                                                      |
| `HOST`            |        `127.0.0.1`         | Interface to bind (`0.0.0.0` inside Docker).                                                                                 |
| `PORT`            |           `8000`           | Uvicorn listen port.                                                                                                         |

---

## 3. Deployment Option A — Docker Compose

The repository provides [`Dockerfile`](../Dockerfile), [`Dockerfile.frontend`](../Dockerfile.frontend), and [`docker-compose.yml`](../docker-compose.yml).

```bash
# Build and start both services
docker compose up --build -d

# Check status and logs
docker compose ps
docker compose logs -f backend
```

- Frontend: `http://localhost:8080`
- Backend health: `http://localhost:8000/api/health`
- API docs: `http://localhost:8000/docs`

> [!NOTE]
> `docker-compose.yml` passes `VITE_API_BASE_URL` as a Docker build argument to `Dockerfile.frontend` and sets `DATABASE_URL=sqlite:////app/data/medishelf.db` on the backend. When rebuilding with updated `data/medicines/medicine_knowledge.db`, recreate or remove the `backend-data` volume so Docker does not keep an older seeded copy of `/app/data`.

---

## 4. Deployment Option B — Render Blueprint

The repository includes [`render.yaml`](../render.yaml):

1. Connect your GitHub repository to [Render](https://render.com).
2. Create a new **Blueprint** and select `render.yaml`.
3. Render provisions `medishelf-api` (Docker) and `medishelf-web` (Node).
4. Set `VITE_API_BASE_URL` on `medishelf-web` to the full `https://` URL of `medishelf-api` **before** building the frontend (`sync: false` is configured intentionally because Vite requires build-time injection with scheme).
5. Update `CORS_ORIGINS` on `medishelf-api` to match the exact frontend origin.

---

## 5. Pre-Flight Verification Commands

```bash
# 1. Health & database connectivity
curl -f https://your-api-domain.com/api/health

# 2. Catalogue pagination & search
curl -s "https://your-api-domain.com/api/medicines?page=1&page_size=5" | jq '.total'
curl -s "https://your-api-domain.com/api/medicines/search?q=amoxicillin&limit=3" | jq '.[0].medicine_name'

# 3. Model artifact availability & integrity status
curl -s "https://your-api-domain.com/api/models" | jq '{vision_ok: .vision.available, risk_ok: .storage_risk.available, integrity: .vision.test_metrics.integrity_status}'

# 4. Upload validation check (empty upload must return HTTP 400)
curl -i -X POST "https://your-api-domain.com/api/scan" -F "file=@/dev/null"
```

---

## 6. Storage Persistence

- **Master Knowledge Base** (`data/medicines/medicine_knowledge.db`): Read-only SQLite FTS5 file containing 27,326 records (25 curated + 27,301 RxNorm concepts).
- **Application Transactional DB** (`medishelf.db`, or `/app/data/medishelf.db` in Docker Compose): Automatically created and seeded with the 25 curated monographs on startup. Can point to PostgreSQL via `DATABASE_URL`.
