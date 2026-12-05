from fastapi import FastAPI

app = FastAPI(title="TreatGraph API", version="0.1.0-draft")


@app.get("/api/v1/health/live")
def health_live() -> dict[str, str]:
    return {"status": "ok"}
