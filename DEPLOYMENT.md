# Deployment Guide (MVP)

This project is deployable as a two-service stack:
- `backend`: FastAPI API (`backend/demo_backend/main.py`)
- `frontend`: React build served by Nginx with `/api` reverse-proxy to backend

## Prerequisites
- Docker Desktop (or Docker Engine + Compose)

## Deploy

From workspace root:

```powershell
docker compose -f docker-compose.deploy.yml up --build -d
```

## Access
- App: http://localhost:3000
- Backend health: http://localhost:8000/health

## Stop

```powershell
docker compose -f docker-compose.deploy.yml down
```

## Notes
- Frontend API calls use relative `/api`, so no manual `VITE_API_URL` is needed in deployment.
- Current backend is a working demo API for live UI flows. You can later swap to full microservices behind the same `/api` contract.
