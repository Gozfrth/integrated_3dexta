"""
3Dexter Backend — Single File POC
Endpoints:
  POST /3dexter/router              → { "type": "parametric" | "non_parametric" }
  POST /3dexter/gen-parametric      → STL file (via Ollama + OpenSCAD)
  POST /3dexter/gen-non-parametric  → { prompt, files, download_urls }
  GET  /3dexter/models              → list of saved non-parametric models
  GET  /3dexter/download/<path>     → download a mesh file

No API keys required — everything runs via Ollama locally.
Run: python server.py
"""

import gc
import json
import os
import re
import subprocess
import traceback
import uuid

import requests
import torch
from flask import Flask, jsonify, request, send_file, send_from_directory
from flask_cors import CORS

# ---------------------------------------------------------------------------
# Config — just Ollama, no API keys needed
# ---------------------------------------------------------------------------
OLLAMA_URL   = os.environ.get("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = "gemma4:e2b"

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "3dexter_outputs")
TEMP_DIR   = os.path.join(os.path.dirname(__file__), "3dexter_temp")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(TEMP_DIR,   exist_ok=True)

app = Flask(__name__)
CORS(app)

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------
ROUTER_SYSTEM = """\
You are a CAD model classifier. Given a natural language description of a 3D object, \
classify it as either "parametric" or "non_parametric".

Rules:
- "parametric": the object is primarily made of well-defined geometric primitives \
(boxes, cylinders, spheres, cones, extrusions, etc.) and can be fully described \
with exact dimensions and boolean operations. Examples: a desk lamp, a hex bolt, \
a phone stand, a gear, a bracket.
- "non_parametric": the object has organic, sculpted, or freeform surfaces that \
cannot be cleanly described with primitives. Examples: a human face, an animal, \
a twisted vase, terrain, a cartoon character.

Respond with ONLY one of these two words, nothing else: parametric, non_parametric"""

IMPROVEMENT_PROMPT = """\
Rewrite the user's request so that it becomes a clearer, more detailed 3D modeling \
description suitable for generating OpenSCAD code. Keep the meaning of the original \
request intact, but describe the object in terms of the main components that naturally \
make it up and how those parts relate to one another in space.

Identify the core structural elements that would normally exist for this kind of object \
(for example, bases, walls, handles, rims, lids, supports, connectors, or reinforcement \
only when they logically belong). For each key element, briefly suggest a simple geometric \
shape that could represent it (e.g., "cylindrical wall," "ring-shaped handle," "flat \
circular base," "slightly rounded rim"). These shape suggestions are descriptive hints, \
not strict rules.

Preserve any dimensions explicitly mentioned by the user, without adding or changing \
measurements. When dimensions are not provided, describe the form and relationships only, \
without inventing numeric values. Emphasize orientation and attachment points (what sits \
at the bottom, what extends upward, what attaches to the side, what surrounds an opening), \
and explain how parts intersect or join in 3D space in straightforward, practical terms.

Do not produce code. Do not reference modeling tools. Produce only a short natural-language \
description that is clear, organized, and directly useful for a system that will later \
convert the text into a 3D model.

If the original request already includes structure or detail, refine and clarify it while \
preserving its intent. When the request is very simple, expand it only enough to express \
the object as a coherent set of basic parts and shapes, without adding features that are \
not clearly implied."""

SCAD_PROMPT = """\
Generate OpenSCAD code that precisely models the object described in the user's text. \
Prioritize accuracy: every feature, proportion, and relationship between parts must match \
the description as literally as possible. Respect orientation explicitly — correctly \
position and align all constituent objects in 3D space so that the final model makes \
intuitive physical sense when viewed from standard axes (X left-right, Y front-back, \
Z up-down). The resulting code must compile without errors or warnings, and the output \
should be immediately 3D-printable: it must be watertight, manifold, non-self-intersecting, \
and free of accidental internal geometry. Use the exact dimensions given by the user; do \
not adjust, scale, reinterpret, or substitute alternatives. If the description includes no \
dimensions, automatically constrain the model to fit entirely within a 10 cm x 10 cm x \
10 cm bounding box while preserving logical proportions. Prefer parametric variables, clear \
structure, and reusable modules. Place the model near the origin, avoid unnecessary booleans, \
and ensure flat bases rest on Z=0 when reasonable. Add concise comments that explain the \
intent of key sections. Where the description is ambiguous, choose the simplest plausible \
interpretation and maintain internal consistency rather than inventing extra details.

Output rules (strict):
Always return only valid OpenSCAD code. Do not include explanations, summaries, markdown, \
backticks, conversational text, or any formatting outside the code. No prefaces, no \
post-text, no alternative suggestions. OUTPUT ONLY THE OpenSCAD CODE WITHOUT ANY BACKTICKS."""


# ---------------------------------------------------------------------------
# Shared Ollama helper
# ---------------------------------------------------------------------------
def _ollama_generate(system: str, user: str) -> str:
    payload = {
        "model": OLLAMA_MODEL,
        "stream": False,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user",   "content": user},
        ],
    }
    r = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=300)
    r.raise_for_status()
    return r.json()["message"]["content"].strip()


def _safe_folder_name(prompt: str) -> str:
    slug = re.sub(r"[^\w\s-]", "", prompt.lower())
    slug = re.sub(r"[\s_-]+", "_", slug).strip("_")
    return slug[:50]


# ---------------------------------------------------------------------------
# /3dexter/router
# ---------------------------------------------------------------------------
@app.route("/3dexter/router", methods=["POST"])
def router():
    body = request.get_json(silent=True) or {}
    prompt = body.get("prompt", "").strip()
    if not prompt:
        return jsonify({"error": "'prompt' is required"}), 400

    try:
        raw = _ollama_generate(ROUTER_SYSTEM, prompt).lower()
    except Exception as e:
        return jsonify({"error": f"Router error: {e}"}), 500

    kind = "non_parametric" if "non" in raw else "parametric"
    return jsonify({"type": kind})


# ---------------------------------------------------------------------------
# /3dexter/gen-parametric  (Ollama + OpenSCAD)
# ---------------------------------------------------------------------------
@app.route("/3dexter/gen-parametric", methods=["POST"])
def gen_parametric():
    body   = request.get_json(silent=True) or {}
    prompt = body.get("prompt", "").strip()
    if not prompt:
        return jsonify({"error": "'prompt' is required"}), 400

    uid       = str(uuid.uuid4())
    scad_path = os.path.join(TEMP_DIR, f"{uid}.scad")
    stl_path  = os.path.join(TEMP_DIR, f"{uid}.stl")

    try:
        print(f"[parametric] Improving prompt...")
        improved = _ollama_generate(IMPROVEMENT_PROMPT, prompt)
        print(f"[parametric] Improved: {improved[:120]}...")

        print(f"[parametric] Generating SCAD...")
        scad_code = _ollama_generate(SCAD_PROMPT, improved)
        scad_code = re.sub(r"```[a-zA-Z]*", "", scad_code).replace("```", "").strip()

        with open(scad_path, "w") as f:
            f.write(scad_code)

        result = subprocess.run(
            ["openscad", "-o", stl_path, scad_path],
            capture_output=True, text=True, timeout=120,
        )
        if result.returncode != 0:
            print(f"[parametric] SCAD code was:\n{scad_code}")  # ADD THIS
            print(f"[parametric] OpenSCAD stderr:\n{result.stderr}")  # ADD THIS
            return jsonify({"error": f"OpenSCAD failed: {result.stderr}"}), 400

        if not os.path.exists(stl_path):
            return jsonify({"error": "STL not generated"}), 500

        response = send_file(
            stl_path,
            mimetype="application/vnd.ms-pki.stl",
            as_attachment=True,
            download_name="model.stl",
        )

        @response.call_on_close
        def _cleanup():
            for p in (scad_path, stl_path):
                try:
                    os.remove(p)
                except Exception:
                    pass

        return response

    except subprocess.TimeoutExpired:
        return jsonify({"error": "OpenSCAD timed out"}), 500
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500
    finally:
        gc.collect()


# ---------------------------------------------------------------------------
# /3dexter/gen-non-parametric  (Shap-E)
# ---------------------------------------------------------------------------
def _run_shap_e(prompt: str, save_dir: str, batch_size: int = 1):
    """Load Shap-E, generate meshes, unload everything to free memory."""
    from shap_e.diffusion.gaussian_diffusion import diffusion_from_config
    from shap_e.diffusion.sample import sample_latents
    from shap_e.models.download import load_config, load_model
    from shap_e.util.notebooks import decode_latent_mesh

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[shap-e] Loading models on {device}...")

    xm        = load_model("transmitter", device=device)
    model     = load_model("text300M",    device=device)
    diffusion = diffusion_from_config(load_config("diffusion"))
    latents   = None

    try:
        print(f"[shap-e] Sampling for: '{prompt}'")
        latents = sample_latents(
            batch_size=batch_size,
            model=model,
            diffusion=diffusion,
            guidance_scale=10.0,
            model_kwargs=dict(texts=[prompt] * batch_size),
            progress=True,
            clip_denoised=True,
            use_fp16=True,
            use_karras=True,
            karras_steps=16,
            sigma_min=1e-3,
            sigma_max=160,
            s_churn=0,
        )

        saved = []
        for i, latent in enumerate(latents):
            tri      = decode_latent_mesh(xm, latent).tri_mesh()
            ply_name = f"mesh_{i}.ply"
            obj_name = f"mesh_{i}.obj"
            with open(os.path.join(save_dir, ply_name), "wb") as f:
                tri.write_ply(f)
            with open(os.path.join(save_dir, obj_name), "w") as f:
                tri.write_obj(f)
            saved += [ply_name, obj_name]
            print(f"[shap-e] Saved {ply_name}, {obj_name}")
        return saved

    finally:
        print("[shap-e] Unloading models...")
        del model, xm, diffusion
        if latents is not None:
            del latents
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        print("[shap-e] Models cleared.")


def _save_model_meta(folder: str, prompt: str, files: list):
    with open(os.path.join(folder, "meta.json"), "w") as f:
        json.dump({"prompt": prompt, "files": files}, f)


@app.route("/3dexter/gen-non-parametric", methods=["POST"])
def gen_non_parametric():
    body   = request.get_json(silent=True) or {}
    prompt = body.get("prompt", "").strip()
    if not prompt:
        return jsonify({"error": "'prompt' is required"}), 400

    folder_name = _safe_folder_name(prompt)
    save_dir    = os.path.join(OUTPUT_DIR, folder_name)
    os.makedirs(save_dir, exist_ok=True)

    try:
        files         = _run_shap_e(prompt, save_dir)
        download_urls = [
            request.host_url.rstrip("/") + f"/3dexter/download/{folder_name}/{fname}"
            for fname in files
        ]
        _save_model_meta(save_dir, prompt, files)
        return jsonify({
            "prompt": prompt,
            "folder": folder_name,
            "files": files,
            "download_urls": download_urls,
        })
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


# ---------------------------------------------------------------------------
# /3dexter/models  — list previously generated non-parametric models
# ---------------------------------------------------------------------------
@app.route("/3dexter/models", methods=["GET"])
def list_models():
    models = []
    for folder in sorted(os.listdir(OUTPUT_DIR)):
        meta_path = os.path.join(OUTPUT_DIR, folder, "meta.json")
        if not os.path.isfile(meta_path):
            continue
        with open(meta_path) as f:
            meta = json.load(f)
        files         = meta.get("files", [])
        download_urls = [
            request.host_url.rstrip("/") + f"/3dexter/download/{folder}/{fname}"
            for fname in files
        ]
        models.append({
            "folder":        folder,
            "prompt":        meta.get("prompt", ""),
            "files":         files,
            "download_urls": download_urls,
        })
    return jsonify({"models": models})


# ---------------------------------------------------------------------------
# /3dexter/download/<folder>/<filename>
# ---------------------------------------------------------------------------
@app.route("/3dexter/download/<path:filepath>", methods=["GET"])
def download_file(filepath):
    parts    = filepath.split("/")
    folder   = "/".join(parts[:-1])
    filename = parts[-1]
    return send_from_directory(
        os.path.join(OUTPUT_DIR, folder),
        filename,
        as_attachment=True,
    )


# ---------------------------------------------------------------------------
# /health
# ---------------------------------------------------------------------------
@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    print("=" * 60)
    print("3Dexter Backend — http://localhost:5000")
    print("Requires: Ollama running with gemma4:e2b pulled")
    print("Requires: OpenSCAD installed and on PATH")
    print("=" * 60)
    app.run(host="0.0.0.0", port=5000, debug=False)