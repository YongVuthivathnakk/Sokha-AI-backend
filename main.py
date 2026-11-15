from fastapi import FastAPI

app = FastAPI(title="Sokha-AI-backend")


@app.get("/")
def root():
    return {"message": "Sokha-AI backend is running"}


@app.get("/health")
def health():
    return {"status": "ok"}
