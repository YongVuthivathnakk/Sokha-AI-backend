# Sokha-AI-backend

## Initial setup

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

On Windows, activate it with:

```powershell
.venv\Scripts\Activate.ps1
```

Install FastAPI and Uvicorn:

```bash
pip install fastapi uvicorn
```

## Run the application

From the project directory, with the virtual environment activated, run:

```bash
uvicorn main:app --reload
```

The API is available at <http://127.0.0.1:8000>. Interactive API documentation is at <http://127.0.0.1:8000/docs>.
