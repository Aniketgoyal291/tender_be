# CBIS Backend (FastAPI + in-memory DB)

This backend matches the existing frontend calls:

- `GET /api/overview/kpis`
- `GET /api/tenders/recent?limit=12`
- `GET /api/export.csv`
- `POST /api/ingest/csv` (multipart form-data with `file`)

## Run

```bash
cd "backend_fastapi"
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --reload --port 8787
```

The frontend Vite proxy already targets `http://localhost:8787`.

