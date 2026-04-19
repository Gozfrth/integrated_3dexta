import { useState, useRef, useEffect, useCallback } from "react";
import * as THREE from "three";

const API = "http://localhost:5000";

// ─── helpers ────────────────────────────────────────────────────────────────
function fmt(s) { return s.length > 52 ? s.slice(0, 52) + "…" : s; }

function Badge({ kind }) {
  const isP = kind === "parametric";
  return (
    <span style={{
      fontSize: 11, fontWeight: 500, padding: "2px 8px",
      borderRadius: 99, letterSpacing: ".04em",
      background: isP ? "#E6F1FB" : "#EEEDFE",
      color: isP ? "#0C447C" : "#3C3489",
      border: `0.5px solid ${isP ? "#B5D4F4" : "#CECBF6"}`,
    }}>
      {isP ? "parametric" : "non-parametric"}
    </span>
  );
}

// ─── STL parser — handles both binary and ASCII ──────────────────────────────
function parseSTL(buffer) {
  // Detect ASCII vs binary: binary STLs are 84 + numTri*50 bytes exactly.
  // Some binary STLs start with "solid" so we can't rely on that string alone.
  const bytes = new Uint8Array(buffer);
  const header = new TextDecoder().decode(bytes.slice(0, 80));
  const isBinarySize = buffer.byteLength >= 84;
  let looksASCII = false;
  if (isBinarySize) {
    const view = new DataView(buffer);
    const claimedTris = view.getUint32(80, true);
    const expectedSize = 84 + claimedTris * 50;
    // If sizes match it's binary; otherwise treat as ASCII
    looksASCII = Math.abs(expectedSize - buffer.byteLength) > 10;
  }

  if (looksASCII || header.trimStart().startsWith("solid")) {
    // Try ASCII parse
    const text = new TextDecoder().decode(bytes);
    if (text.includes("facet normal")) {
      return parseSTLAscii(text);
    }
  }
  return parseSTLBinary(buffer);
}

function parseSTLBinary(buffer) {
  const view = new DataView(buffer);
  const numTri = view.getUint32(80, true);
  const verts = new Float32Array(numTri * 9);
  const norms = new Float32Array(numTri * 9);
  let off = 84;
  for (let i = 0; i < numTri; i++) {
    const nx = view.getFloat32(off, true); off += 4;
    const ny = view.getFloat32(off, true); off += 4;
    const nz = view.getFloat32(off, true); off += 4;
    for (let v = 0; v < 3; v++) {
      const b = i * 9 + v * 3;
      verts[b]   = view.getFloat32(off, true); off += 4;
      verts[b+1] = view.getFloat32(off, true); off += 4;
      verts[b+2] = view.getFloat32(off, true); off += 4;
      norms[b] = nx; norms[b+1] = ny; norms[b+2] = nz;
    }
    off += 2; // attribute byte count
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(verts, 3));
  geo.setAttribute("normal",   new THREE.BufferAttribute(norms, 3));
  return geo;
}

function parseSTLAscii(text) {
  const positions = [];
  const normals   = [];
  const fRe = /facet normal\s+([\d.eE+\-]+)\s+([\d.eE+\-]+)\s+([\d.eE+\-]+)/g;
  const vRe = /vertex\s+([\d.eE+\-]+)\s+([\d.eE+\-]+)\s+([\d.eE+\-]+)/g;
  let fm, vm;
  while ((fm = fRe.exec(text)) !== null) {
    const nx = parseFloat(fm[1]), ny = parseFloat(fm[2]), nz = parseFloat(fm[3]);
    for (let v = 0; v < 3; v++) {
      vm = vRe.exec(text);
      if (!vm) break;
      positions.push(parseFloat(vm[1]), parseFloat(vm[2]), parseFloat(vm[3]));
      normals.push(nx, ny, nz);
    }
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(positions), 3));
  geo.setAttribute("normal",   new THREE.BufferAttribute(new Float32Array(normals), 3));
  return geo;
}

// ─── PLY parser — binary little-endian (Shap-E output format) ────────────────
function parsePLY(buffer) {
  const bytes = new Uint8Array(buffer);

  // Read header as text to find end_header offset and metadata
  let headerText = "";
  let headerByteEnd = 0;
  for (let i = 0; i < bytes.length - 1; i++) {
    headerText += String.fromCharCode(bytes[i]);
    if (headerText.endsWith("end_header\n") || headerText.endsWith("end_header\r\n")) {
      headerByteEnd = i + 1;
      break;
    }
  }

  const lines = headerText.split("\n").map(l => l.trim());
  let numVerts = 0, numFaces = 0;
  let isBinaryLE = false, isASCII = false;

  // Parse vertex properties to know stride
  let inVertex = false, inFace = false;
  const vertProps = []; // e.g. ["float","x"], ["float","y"], ...

  for (const line of lines) {
    if (line.startsWith("format binary_little_endian")) isBinaryLE = true;
    if (line.startsWith("format ascii"))               isASCII    = true;
    if (line.startsWith("element vertex")) { numVerts = parseInt(line.split(" ")[2]); inVertex = true; inFace = false; }
    if (line.startsWith("element face"))  { numFaces  = parseInt(line.split(" ")[2]); inFace = true; inVertex = false; }
    if (line.startsWith("property") && inVertex) {
      const parts = line.split(" ");
      vertProps.push({ type: parts[1], name: parts[2] });
    }
  }

  if (isASCII) return parsePLYAscii(headerText, headerByteEnd, buffer, numVerts, numFaces, vertProps);
  return parsePLYBinary(buffer, headerByteEnd, numVerts, numFaces, vertProps);
}

function _plyTypeSize(t) {
  return { float: 4, double: 8, int: 4, uint: 4, short: 2, ushort: 2, uchar: 1, char: 1 }[t] ?? 4;
}

function parsePLYBinary(buffer, dataStart, numVerts, numFaces, vertProps) {
  const view = new DataView(buffer);
  let off = dataStart;

  // Compute vertex stride and find x/y/z offsets within it
  let xOff = -1, yOff = -1, zOff = -1;
  let stride = 0;
  for (const p of vertProps) {
    if (p.name === "x") xOff = stride;
    if (p.name === "y") yOff = stride;
    if (p.name === "z") zOff = stride;
    stride += _plyTypeSize(p.type);
  }

  const positions = new Float32Array(numVerts * 3);
  for (let i = 0; i < numVerts; i++) {
    positions[i * 3]     = view.getFloat32(off + xOff, true);
    positions[i * 3 + 1] = view.getFloat32(off + yOff, true);
    positions[i * 3 + 2] = view.getFloat32(off + zOff, true);
    off += stride;
  }

  const indices = [];
  for (let i = 0; i < numFaces; i++) {
    const count = view.getUint8(off); off += 1;
    const a = view.getUint32(off, true); off += 4;
    const b = view.getUint32(off, true); off += 4;
    const c = view.getUint32(off, true); off += 4;
    indices.push(a, b, c);
    if (count === 4) {
      const d = view.getUint32(off, true); off += 4;
      indices.push(a, c, d);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

function parsePLYAscii(headerText, dataStart, buffer, numVerts, numFaces, vertProps) {
  const body = new TextDecoder().decode(new Uint8Array(buffer, dataStart));
  const lines = body.trim().split("\n");
  const positions = new Float32Array(numVerts * 3);

  // Find which column indices are x, y, z
  const xi = vertProps.findIndex(p => p.name === "x");
  const yi = vertProps.findIndex(p => p.name === "y");
  const zi = vertProps.findIndex(p => p.name === "z");

  for (let i = 0; i < numVerts; i++) {
    const cols = lines[i].trim().split(/\s+/);
    positions[i * 3]     = parseFloat(cols[xi]);
    positions[i * 3 + 1] = parseFloat(cols[yi]);
    positions[i * 3 + 2] = parseFloat(cols[zi]);
  }

  const indices = [];
  for (let i = numVerts; i < numVerts + numFaces; i++) {
    const cols = lines[i].trim().split(/\s+/).map(Number);
    const count = cols[0];
    indices.push(cols[1], cols[2], cols[3]);
    if (count === 4) indices.push(cols[1], cols[3], cols[4]);
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

// ─── 3D Viewer ───────────────────────────────────────────────────────────────
function Viewer({ url, fileType }) {
  const mountRef = useRef(null);
  const rendRef  = useRef(null);
  const sceneRef = useRef(null);
  const meshRef  = useRef(null);
  const dragRef  = useRef({ active: false, x: 0, y: 0 });
  const rotRef   = useRef({ x: 0.4, y: 0 });
  const zoomRef  = useRef(5);

  const animate = useCallback(() => {
    if (!rendRef.current || !sceneRef.current) return;
    const cam = rendRef.current.camera;
    const r = rotRef.current, z = zoomRef.current;
    cam.position.x = z * Math.sin(r.y) * Math.cos(r.x);
    cam.position.y = z * Math.sin(r.x);
    cam.position.z = z * Math.cos(r.y) * Math.cos(r.x);
    cam.lookAt(0, 0, 0);
    rendRef.current.render(sceneRef.current, cam);
  }, []);

  useEffect(() => {
    if (!mountRef.current || !url) return;
    const w = mountRef.current.clientWidth, h = mountRef.current.clientHeight;
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setSize(w, h);
    renderer.setPixelRatio(window.devicePixelRatio);
    mountRef.current.appendChild(renderer.domElement);

    const camera = new THREE.PerspectiveCamera(45, w / h, 0.01, 1000);
    renderer.camera = camera;

    const scene = new THREE.Scene();
    scene.add(new THREE.AmbientLight(0xffffff, 0.5));
    const dl = new THREE.DirectionalLight(0xffffff, 0.9);
    dl.position.set(5, 10, 7);
    scene.add(dl);
    const dl2 = new THREE.DirectionalLight(0xaaccff, 0.4);
    dl2.position.set(-5, -5, -5);
    scene.add(dl2);

    sceneRef.current = scene;
    rendRef.current = renderer;

    // load mesh
    fetch(url)
      .then(r => r.arrayBuffer())
      .then(buf => {
        let geo;
        if (fileType === "stl") geo = parseSTL(buf);
        else                    geo = parsePLY(buf);
        geo.computeBoundingBox();
        const box = geo.boundingBox;
        const center = new THREE.Vector3();
        box.getCenter(center);
        geo.translate(-center.x, -center.y, -center.z);
        const size = new THREE.Vector3();
        box.getSize(size);
        const maxDim = Math.max(size.x, size.y, size.z);
        zoomRef.current = maxDim * 2.2;
        const mat = new THREE.MeshPhongMaterial({ color: 0x378add, shininess: 60, specular: 0x224466 });
        const mesh = new THREE.Mesh(geo, mat);
        scene.add(mesh);
        meshRef.current = mesh;
        animate();
      });

    let rafId;
    const loop = () => { animate(); rafId = requestAnimationFrame(loop); };
    loop();

    return () => {
      cancelAnimationFrame(rafId);
      renderer.dispose();
      if (mountRef.current) mountRef.current.removeChild(renderer.domElement);
    };
  }, [url, fileType]);

  const onMouseDown = e => { dragRef.current = { active: true, x: e.clientX, y: e.clientY }; };
  const onMouseMove = e => {
    if (!dragRef.current.active) return;
    const dx = e.clientX - dragRef.current.x;
    const dy = e.clientY - dragRef.current.y;
    rotRef.current.y += dx * 0.01;
    rotRef.current.x += dy * 0.01;
    rotRef.current.x = Math.max(-1.4, Math.min(1.4, rotRef.current.x));
    dragRef.current = { active: true, x: e.clientX, y: e.clientY };
    animate();
  };
  const onMouseUp   = () => { dragRef.current.active = false; };
  const onWheel     = e => { zoomRef.current *= e.deltaY > 0 ? 1.1 : 0.9; animate(); };

  if (!url) return (
    <div style={{ width: "100%", height: "100%", display: "flex", alignItems: "center", justifyContent: "center", color: "var(--color-text-tertiary)", fontSize: 13 }}>
      3D preview will appear here
    </div>
  );

  return (
    <div ref={mountRef} style={{ width: "100%", height: "100%", cursor: "grab" }}
      onMouseDown={onMouseDown} onMouseMove={onMouseMove}
      onMouseUp={onMouseUp} onMouseLeave={onMouseUp} onWheel={onWheel} />
  );
}

// ─── Past Models Panel ────────────────────────────────────────────────────────
function PastModels({ onSelect }) {
  const [models, setModels] = useState([]);
  const [open, setOpen] = useState(false);

  useEffect(() => {
    if (!open) return;
    fetch(`${API}/3dexter/models`).then(r => r.json()).then(d => setModels(d.models || []));
  }, [open]);

  return (
    <div style={{ marginTop: 8 }}>
      <button onClick={() => setOpen(o => !o)} style={{
        fontSize: 12, padding: "4px 10px", borderRadius: 6,
        border: "0.5px solid var(--color-border-secondary)",
        background: "transparent", color: "var(--color-text-secondary)",
        cursor: "pointer",
      }}>
        {open ? "▲ hide past models" : "▼ past models"}
      </button>
      {open && (
        <div style={{
          marginTop: 8, maxHeight: 200, overflowY: "auto",
          border: "0.5px solid var(--color-border-tertiary)",
          borderRadius: 8, background: "var(--color-background-secondary)",
        }}>
          {models.length === 0 && (
            <div style={{ padding: "12px 14px", fontSize: 12, color: "var(--color-text-tertiary)" }}>No saved models yet.</div>
          )}
          {models.map(m => (
            <div key={m.folder} style={{
              padding: "8px 14px", cursor: "pointer", fontSize: 12,
              borderBottom: "0.5px solid var(--color-border-tertiary)",
              color: "var(--color-text-primary)",
            }}
              onClick={() => {
                const plyUrl = m.download_urls.find(u => u.endsWith(".ply"));
                onSelect({ url: plyUrl, fileType: "ply", label: m.prompt });
                setOpen(false);
              }}>
              <div style={{ fontWeight: 500 }}>{fmt(m.prompt)}</div>
              <div style={{ color: "var(--color-text-tertiary)", marginTop: 2 }}>{m.folder}</div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

// ─── Query Component ──────────────────────────────────────────────────────────
function QueryPanel({ onResult, onViewerSet }) {
  const [prompt, setPrompt] = useState("");
  const [stage, setStage] = useState("idle"); // idle | routing | generating | done | error
  const [kind, setKind]   = useState(null);
  const [msg, setMsg]     = useState("");
  const [dlUrl, setDlUrl] = useState(null);

  const run = async () => {
    if (!prompt.trim()) return;
    setStage("routing"); setMsg("Routing query…"); setKind(null); setDlUrl(null);
    try {
      const rr = await fetch(`${API}/3dexter/router`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt }),
      });
      const rd = await rr.json();
      if (rd.error) throw new Error(rd.error);
      setKind(rd.type);
      setStage("generating");
      setMsg(rd.type === "parametric" ? "Generating OpenSCAD via Ollama…" : "Running Shap-E (may take a minute)…");

      if (rd.type === "parametric") {
        const gr = await fetch(`${API}/3dexter/gen-parametric`, {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ prompt }),
        });
        if (!gr.ok) { const e = await gr.json(); throw new Error(e.error); }
        const blob = await gr.blob();
        const objUrl = URL.createObjectURL(blob);
        setDlUrl(objUrl);
        onViewerSet({ url: objUrl, fileType: "stl", label: prompt });
        setStage("done"); setMsg("Done — STL generated");
      } else {
        const gr = await fetch(`${API}/3dexter/gen-non-parametric`, {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ prompt }),
        });
        const gd = await gr.json();
        if (gd.error) throw new Error(gd.error);
        const plyUrl = gd.download_urls.find(u => u.endsWith(".ply")) || gd.download_urls[0];
        setDlUrl(plyUrl);
        onViewerSet({ url: plyUrl, fileType: "ply", label: prompt });
        setStage("done"); setMsg("Done — mesh generated");
      }
    } catch (e) {
      setStage("error"); setMsg(e.message || "Unknown error");
    }
  };

  const stageColor = {
    idle: "var(--color-text-tertiary)",
    routing: "#185FA5",
    generating: "#3B6D11",
    done: "#0F6E56",
    error: "#A32D2D",
  }[stage];

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
      <textarea
        value={prompt}
        onChange={e => setPrompt(e.target.value)}
        onKeyDown={e => { if (e.key === "Enter" && e.metaKey) run(); }}
        placeholder="Describe a 3D object… e.g. a hex bolt, a dragon, a gear"
        rows={3}
        style={{
          resize: "vertical", fontFamily: "var(--font-sans)", fontSize: 14,
          padding: "10px 12px", borderRadius: 8,
          border: "0.5px solid var(--color-border-secondary)",
          background: "var(--color-background-primary)",
          color: "var(--color-text-primary)", width: "100%", boxSizing: "border-box",
        }}
      />
      <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
        <button onClick={run} disabled={stage === "routing" || stage === "generating"}
          style={{
            padding: "8px 18px", borderRadius: 7, fontSize: 13, fontWeight: 500,
            background: stage === "routing" || stage === "generating" ? "var(--color-background-tertiary)" : "#185FA5",
            color: stage === "routing" || stage === "generating" ? "var(--color-text-secondary)" : "#fff",
            border: "none", cursor: "pointer",
          }}>
          {stage === "routing" || stage === "generating" ? "Working…" : "Generate ↗"}
        </button>
        {kind && <Badge kind={kind} />}
        {dlUrl && stage === "done" && (
          <a href={dlUrl} download={kind === "parametric" ? "model.stl" : "model.ply"}
            style={{ fontSize: 12, color: "#185FA5", textDecoration: "none", marginLeft: "auto" }}>
            ↓ download
          </a>
        )}
      </div>
      {msg && (
        <div style={{ fontSize: 12, color: stageColor, marginTop: 2 }}>{msg}</div>
      )}
      <PastModels onSelect={onViewerSet} />
    </div>
  );
}

// ─── App ──────────────────────────────────────────────────────────────────────
export default function App() {
  const [viewer, setViewer] = useState({ url: null, fileType: "stl", label: "" });

  return (
    <div style={{
      minHeight: "100vh",
      background: "var(--color-background-tertiary)",
      fontFamily: "var(--font-sans)",
      display: "flex", flexDirection: "column",
    }}>
      {/* header */}
      <div style={{
        padding: "14px 24px",
        borderBottom: "0.5px solid var(--color-border-tertiary)",
        background: "var(--color-background-primary)",
        display: "flex", alignItems: "center", gap: 10,
      }}>
        <span style={{ fontSize: 18, fontWeight: 500, color: "var(--color-text-primary)", letterSpacing: "-.01em" }}>
          3Dexter
        </span>
        <span style={{ fontSize: 12, color: "var(--color-text-tertiary)" }}>text → 3D model</span>
      </div>

      {/* body */}
      <div style={{
        flex: 1, display: "grid",
        gridTemplateColumns: "340px 1fr",
        gap: 0,
        overflow: "hidden",
        maxHeight: "calc(100vh - 53px)",
      }}>
        {/* left: query panel */}
        <div style={{
          padding: 20,
          borderRight: "0.5px solid var(--color-border-tertiary)",
          background: "var(--color-background-primary)",
          overflowY: "auto",
          display: "flex", flexDirection: "column", gap: 16,
        }}>
          <div>
            <div style={{ fontSize: 11, fontWeight: 500, letterSpacing: ".06em", color: "var(--color-text-tertiary)", marginBottom: 8, textTransform: "uppercase" }}>
              Prompt
            </div>
            <QueryPanel onResult={() => {}} onViewerSet={setViewer} />
          </div>

          {viewer.label && (
            <div style={{
              borderTop: "0.5px solid var(--color-border-tertiary)",
              paddingTop: 14,
            }}>
              <div style={{ fontSize: 11, fontWeight: 500, letterSpacing: ".06em", color: "var(--color-text-tertiary)", marginBottom: 6, textTransform: "uppercase" }}>
                Viewing
              </div>
              <div style={{ fontSize: 13, color: "var(--color-text-secondary)", lineHeight: 1.5 }}>{fmt(viewer.label)}</div>
              <div style={{ marginTop: 6 }}>
                <Badge kind={viewer.fileType === "stl" ? "parametric" : "non_parametric"} />
              </div>
            </div>
          )}

          <div style={{ marginTop: "auto", fontSize: 11, color: "var(--color-text-tertiary)", lineHeight: 1.6 }}>
            Parametric → Ollama (gemma4:e2b) + OpenSCAD<br />
            Non-parametric → Shap-E
          </div>
        </div>

        {/* right: 3D viewer */}
        <div style={{
          background: "var(--color-background-secondary)",
          position: "relative",
          overflow: "hidden",
        }}>
          {!viewer.url && (
            <div style={{
              position: "absolute", inset: 0,
              display: "flex", flexDirection: "column",
              alignItems: "center", justifyContent: "center",
              gap: 8,
              color: "var(--color-text-tertiary)", fontSize: 13,
            }}>
              <div style={{ fontSize: 32, opacity: 0.18 }}>◈</div>
              <div>Generate a model to preview it here</div>
              <div style={{ fontSize: 11 }}>Drag to rotate · scroll to zoom</div>
            </div>
          )}
          <Viewer url={viewer.url} fileType={viewer.fileType} />
        </div>
      </div>
    </div>
  );
}