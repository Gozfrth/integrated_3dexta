# 3Dexter — Setup

## Backend (server.py)

### Install deps
```bash
pip install flask flask-cors requests torch shap-e
```

```bash
# Ollama must be running with gemma4:e2b pulled:
# ollama pull gemma4:e2b
```

### Run
```bash
python server.py
# → http://localhost:5000
```

---

## Frontend (App.jsx)

### Bootstrap (Vite)
```bash
npm create vite@latest 3dexter-ui -- --template react
cd 3dexter-ui
npm install three
# Replace src/App.jsx with the provided App.jsx
npm run dev
```

---

## Endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | /3dexter/router | Returns `{"type":"parametric"\|"non_parametric"}` |
| POST | /3dexter/gen-parametric | Returns STL file (Ollama + OpenSCAD) |
| POST | /3dexter/gen-non-parametric | Returns mesh URLs (Shap-E) |
| GET | /3dexter/models | Lists past non-parametric models |
| GET | /3dexter/download/<folder>/<file> | Download a mesh |

All POST bodies: `{ "prompt": "your object description" }`