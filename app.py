"""
Foto -> 3D  ·  App de Streamlit estilo Hunyuan3D
------------------------------------------------
Motores:
  1. Hunyuan3D-2 (IA, 1 foto)       -> usa el Space gratis de Tencent en Hugging Face
  2. Hunyuan3D-2mv (IA, varias fotos)-> frente / espalda / izquierda / derecha
  3. Inflado local (sin IA)          -> funciona sin internet ni GPU, resultado básico

Ejecutar:
  pip install -r requirements.txt
  streamlit run app.py
"""
import base64
import io
import os
import tempfile
import time

import cv2
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image

st.set_page_config(page_title="Foto a 3D", page_icon="🧊", layout="wide")

SPACES = {
    "Hunyuan3D-2 (IA, 1 foto)": "tencent/Hunyuan3D-2",
    "Hunyuan3D-2mv (IA, varias fotos)": "tencent/Hunyuan3D-2mv",
    "Inflado local (sin IA)": None,
}
MV_SLOTS = [("mv_image_front", "Frente"), ("mv_image_back", "Espalda"),
            ("mv_image_left", "Izquierda"), ("mv_image_right", "Derecha")]


# ---------------------------------------------------------------- utilidades
def save_temp(img: Image.Image) -> str:
    f = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    img.save(f.name)
    return f.name


def remove_bg(img: Image.Image) -> Image.Image:
    """Quita el fondo con rembg si está instalado; si no, devuelve la imagen igual."""
    try:
        from rembg import remove
        return remove(img)
    except Exception:
        return img


def find_model_files(obj, found=None):
    """Busca rutas .glb/.obj/.ply dentro de la respuesta del Space (tuplas, dicts, strings)."""
    found = [] if found is None else found
    if isinstance(obj, str):
        if obj.lower().endswith((".glb", ".gltf", ".obj", ".ply")) and os.path.exists(obj):
            found.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            find_model_files(v, found)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            find_model_files(v, found)
    return found


def to_glb_bytes(path: str) -> bytes:
    if path.lower().endswith(".glb"):
        return open(path, "rb").read()
    import trimesh
    return trimesh.load(path).export(file_type="glb")


def show_model(glb: bytes, height: int = 560):
    b64 = base64.b64encode(glb).decode()
    components.html(f"""
    <script type="module" src="https://unpkg.com/@google/model-viewer@3.5.0/dist/model-viewer.min.js"></script>
    <model-viewer src="data:model/gltf-binary;base64,{b64}" camera-controls auto-rotate
      shadow-intensity="1" exposure="1.05" touch-action="pan-y"
      style="width:100%;height:{height - 10}px;background:radial-gradient(#1b2f55,#05080f);border-radius:12px">
    </model-viewer>""", height=height)


# ---------------------------------------------------------------- motor IA (Hunyuan3D en Hugging Face)
def run_hunyuan(space: str, token: str | None, image_path: str | None, mv_paths: dict,
                textured: bool, steps: int, seed: int, octree: int, rembg: bool, log=print):
    """Devuelve (ruta_del_modelo, tiene_textura)."""
    from gradio_client import Client, handle_file

    # gradio_client >= 1.0 usa "token"; versiones antiguas usaban "hf_token"
    import inspect
    params = inspect.signature(Client.__init__).parameters
    token_kw = "token" if "token" in params else "hf_token"
    extra = {}
    if "httpx_kwargs" in params:                      # el Space puede tardar en despertar: más paciencia
        extra["httpx_kwargs"] = {"timeout": 300}
    client = None
    for attempt in range(3):
        try:
            client = Client(space, **{token_kw: token or None}, verbose=False, **extra)
            break
        except Exception as e:
            if attempt == 2:
                raise RuntimeError(f"No pude conectar al Space después de 3 intentos ({e}). "
                                   "Puede estar despertando: espera 1–2 minutos y vuelve a intentar.")
            log(f"El Space está despertando… reintento {attempt + 2}/3")
            time.sleep(20)
    log("Conectado. Enviando la foto…")
    api = client.view_api(return_format="dict", print_info=False)
    endpoints = api.get("named_endpoints", {})

    wanted = ["/generation_all", "/shape_generation"] if textured else ["/shape_generation"]
    wanted = [e for e in wanted if e in endpoints]
    if not wanted:
        raise RuntimeError(f"El Space no expone las funciones esperadas. Encontradas: {list(endpoints)}")

    values = {
        "caption": None,
        "image": handle_file(image_path) if image_path else None,
        "steps": steps,
        "guidance_scale": 5.0,
        "seed": seed,
        "octree_resolution": octree,
        "check_box_rembg": rembg,
        "num_chunks": 8000,
        "randomize_seed": False,
    }
    for key, _ in MV_SLOTS:
        values[key] = handle_file(mv_paths[key]) if mv_paths.get(key) else None

    last_error = None
    for api_name in wanted:
        # Rellena por nombre de parámetro para tolerar cambios de versión del Space
        kwargs = {}
        for p in endpoints[api_name]["parameters"]:
            name = p.get("parameter_name")
            if name in values:
                kwargs[name] = values[name]
            elif p.get("parameter_has_default"):
                kwargs[name] = p.get("parameter_default")
        try:
            job = client.submit(**kwargs, api_name=api_name)
            t0, last = time.time(), ""
            while not job.done():
                if time.time() - t0 > 900:
                    job.cancel()
                    raise TimeoutError("Pasaron 15 minutos sin respuesta del Space.")
                try:
                    stt = job.status()
                    code = getattr(stt.code, "name", str(stt.code))
                    rank, size = getattr(stt, "rank", None), getattr(stt, "queue_size", None)
                    queue = f"En fila… posición {rank if rank is not None else '?'}" + (f" de {size}" if size else "")
                    msg = {"IN_QUEUE": queue, "JOINING_QUEUE": "Entrando a la fila…",
                           "QUEUE_FULL": "La fila del Space está llena, reintentando…",
                           "PROCESSING": "Generando el modelo 3D…", "PROGRESS": "Generando el modelo 3D…",
                           "STARTING": "Iniciando…"}.get(code, "")
                except Exception:
                    msg = ""
                if msg and msg != last:
                    log(msg)
                    last = msg
                time.sleep(2)
            result = job.result()
        except Exception as e:  # p. ej. el Space tiene la textura desactivada (texgen_worker)
            last_error = e
            continue
        files = find_model_files(result)
        if not files:
            last_error = RuntimeError("El Space respondió, pero sin archivo 3D.")
            continue
        textured_files = [f for f in files if "textured" in os.path.basename(f).lower()]
        return (textured_files or files)[-1], bool(textured_files)
    raise last_error


# ---------------------------------------------------------------- pintar la forma con la foto
AXES = {  # dirección hacia la cámara frontal: (eje horizontal, signo, eje de profundidad, signo)
    "Frente = +Z": (0, 1, 2, 1),
    "Frente = -Z": (0, -1, 2, -1),
    "Frente = +X": (2, -1, 0, 1),
    "Frente = -X": (2, 1, 0, -1),
}


def _sample(img: Image.Image, sx, sy):
    try:
        rgb, m = silhouette(img)
        x0, y0, x1, y1 = bbox(m)
    except Exception:
        rgb = np.array(img.convert("RGB"))
        y0, x0, (y1, x1) = 0, 0, rgb.shape[:2]
    px = np.clip(x0 + sx * (x1 - x0 - 1), 0, rgb.shape[1] - 1).astype(int)
    py = np.clip(y0 + sy * (y1 - y0 - 1), 0, rgb.shape[0] - 1).astype(int)
    return rgb[py, px]


def paint_mesh(glb: bytes, front: Image.Image, back: Image.Image | None, axis: str) -> bytes:
    """Proyecta la foto de frente (y la de espalda si hay) sobre una malla sin color."""
    import trimesh
    mesh = trimesh.load(io.BytesIO(glb), file_type="glb", force="mesh", process=False)
    V, N = mesh.vertices, mesh.vertex_normals
    h, hs, d, ds = AXES[axis]
    x = V[:, h] * hs
    y = V[:, 1]
    sx = (x - x.min()) / max(np.ptp(x), 1e-9)
    sy = 1 - (y - y.min()) / max(np.ptp(y), 1e-9)
    facing = N[:, d] * ds
    col_f = _sample(front, sx, sy).astype(np.float32)
    if back is not None:
        col_b = _sample(back, 1 - sx, sy).astype(np.float32)   # la espalda se ve espejada
    else:
        col_b = col_f * 0.8
    w = np.clip((facing + 0.25) / 0.5, 0, 1)[:, None]          # mezcla suave en los costados
    col = (col_f * w + col_b * (1 - w)).astype(np.uint8)
    rgba = np.concatenate([col, np.full((len(col), 1), 255, np.uint8)], 1)
    mesh.visual = trimesh.visual.ColorVisuals(mesh, vertex_colors=rgba)
    return mesh.export(file_type="glb")


# ---------------------------------------------------------------- motor local (inflado de silueta)
def silhouette(img: Image.Image):
    """Devuelve (rgb, máscara). Usa canal alfa, o fondo negro puro como respaldo."""
    if img.mode == "RGBA" and np.array(img)[..., 3].min() < 250:
        a = np.array(img)
        m = (a[..., 3] > 127).astype(np.uint8)
        rgb = a[..., :3]
    else:
        rgb = np.array(img.convert("RGB"))
        m = (rgb.max(2) > 6).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        raise ValueError("No encontré una figura. Usa una foto con el fondo quitado.")
    m = (lab == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    ff = m.copy()
    h, w = m.shape
    cv2.floodFill(ff, np.zeros((h + 2, w + 2), np.uint8), (0, 0), 1)
    return rgb, m | (1 - ff)


def bbox(m):
    ys, xs = np.nonzero(m)
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


def inflate_local(front: Image.Image, back: Image.Image | None, depth: float, step: int = 5,
                  use_body: bool = True, back_curve: float = 1.0):
    """Devuelve (glb_bytes, se_detectó_el_cuerpo)."""
    import trimesh

    F, Fm = silhouette(front)
    body_z = None
    if use_body:
        try:
            from body import detect_pose, body_depth
            P = detect_pose(F)
            if P is not None and P[[11, 12, 23, 24], 2].min() > 0.4:   # hombros y caderas visibles
                body_z = body_depth(Fm, P, back_curve)
        except Exception:
            body_z = None
    x0, y0, x1, y1 = bbox(Fm)
    pad = 8
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
    x1, y1 = min(F.shape[1], x1 + pad), min(F.shape[0], y1 + pad)
    F, Fm = F[y0:y1, x0:x1], Fm[y0:y1, x0:x1]
    H, W = Fm.shape

    # textura trasera: foto de espalda ajustada a la silueta y espejada; si no hay, frente oscurecido
    if back is not None:
        B, Bm = silhouette(back)
        bx0, by0, bx1, by1 = bbox(Bm)
        Bt = np.zeros_like(F)
        Btm = np.zeros_like(Fm)
        sz = (W - 2 * pad, H - 2 * pad)
        Bt[pad:H - pad, pad:W - pad] = cv2.resize(B[by0:by1, bx0:bx1], sz, interpolation=cv2.INTER_AREA)
        Btm[pad:H - pad, pad:W - pad] = cv2.resize(Bm[by0:by1, bx0:bx1], sz, interpolation=cv2.INTER_NEAREST)
        Bt, Btm = Bt[:, ::-1].copy(), Btm[:, ::-1].copy()
        s = 4
        small = cv2.resize(Bt, (W // s, H // s), interpolation=cv2.INTER_AREA)
        holes = cv2.resize((Btm == 0).astype(np.uint8), (W // s, H // s), interpolation=cv2.INTER_NEAREST)
        filled = cv2.resize(cv2.inpaint(small, holes, 12, cv2.INPAINT_TELEA), (W, H))
        Bt = np.where(Btm[..., None] == 1, Bt, filled)
    else:
        Bt = (F[:, ::-1] * 0.55).astype(np.uint8)

    if body_z is not None:
        # volumen por partes del cuerpo; "depth" escala el grosor (0.46 = natural)
        zf = body_z[0][y0:y1, x0:x1] * (depth / 0.46)
        zb = body_z[1][y0:y1, x0:x1] * (depth / 0.46)
    else:
        dt = cv2.GaussianBlur(cv2.distanceTransform(Fm, cv2.DIST_L2, 5), (0, 0), 3)
        zf = dt ** 0.62
        zf = zf / max(zf.max(), 1e-6) * (depth * W * 0.5)
        zb = zf

    atlas = Image.fromarray(np.concatenate([F, Bt], 1))
    gy, gx = np.meshgrid(np.arange(0, H, step), np.arange(0, W, step), indexing="ij")
    inside = Fm[gy, gx] == 1
    keep = cv2.dilate(inside.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    idx = -np.ones(gy.shape, int)
    idx[keep] = np.arange(keep.sum())
    N = int(keep.sum())

    X = (gx[keep] - W / 2) / H
    Y = (H - gy[keep]) / H
    Zf = zf[gy, gx][keep] / H
    Zb = zb[gy, gx][keep] / H
    u, v = gx[keep] / W, 1 - gy[keep] / H

    a, b = idx[:-1, :-1], idx[:-1, 1:]
    c, d = idx[1:, :-1], idx[1:, 1:]
    any_in = inside[:-1, :-1] | inside[:-1, 1:] | inside[1:, :-1] | inside[1:, 1:]
    ok = (a >= 0) & (b >= 0) & (c >= 0) & (d >= 0) & any_in
    faces = np.concatenate([np.stack([a[ok], c[ok], b[ok]], 1), np.stack([b[ok], c[ok], d[ok]], 1)])

    V = np.concatenate([np.stack([X, Y, Zf], 1), np.stack([X, Y, -Zb], 1)])
    UV = np.concatenate([np.stack([u * 0.5, v], 1), np.stack([0.5 + u * 0.5, v], 1)])
    Fc = np.concatenate([faces, faces[:, ::-1] + N])

    mat = trimesh.visual.material.PBRMaterial(baseColorTexture=atlas, metallicFactor=0.0,
                                              roughnessFactor=0.85, doubleSided=True)
    mesh = trimesh.Trimesh(V, Fc, visual=trimesh.visual.TextureVisuals(uv=UV, material=mat), process=False)
    return mesh.export(file_type="glb"), body_z is not None


# ---------------------------------------------------------------- interfaz
st.title("🧊 Foto a 3D")
st.caption("Sube una foto (idealmente con el fondo quitado) y genera un modelo 3D que puedes girar y descargar.")

with st.sidebar:
    st.header("Motor")
    engine = st.radio("Elige cómo generar", list(SPACES), index=0)
    space = None
    if SPACES[engine]:
        space = st.text_input("Space de Hugging Face", SPACES[engine],
                              help="Si Tencent cambia el nombre del Space, escríbelo aquí.")
        token = st.text_input("Token de Hugging Face (opcional)", type="password",
                              value=os.environ.get("HF_TOKEN", ""),
                              help="Gratis en huggingface.co/settings/tokens. Da más cuota de GPU.")
        textured = st.toggle("Con textura (color)", value=True,
                             help="Más lento. Sin textura sale solo la forma gris.")
        quality = st.select_slider("Calidad", ["Turbo", "Rápida", "Normal"], value="Rápida")
        steps = {"Turbo": 5, "Rápida": 10, "Normal": 30}[quality]
        octree = st.select_slider("Resolución", [196, 256, 384], value=256)
        seed = st.number_input("Semilla", 0, 10_000_000, 1234)
        rembg_remote = st.checkbox("Quitar fondo en el Space", value=True)
    else:
        use_body = st.toggle("Detectar cuerpo (brazos, piernas, torso, cabeza)", value=True,
                             help="Usa MediaPipe para reconocer la pose y darle volumen a cada parte.")
        depth = st.slider("Grosor del cuerpo", 0.2, 0.8, 0.46, 0.01)
        back_curve = st.slider("Curva de espalda y cadera", 0.0, 2.0, 1.0, 0.1, disabled=not use_body)
        step = st.select_slider("Detalle de la malla", [8, 6, 5, 4, 3], value=4,
                                help="Más detalle = archivo más pesado.")
        rembg_local = st.checkbox("Quitar fondo con rembg (si está instalado)", value=False)

multiview = engine.startswith("Hunyuan3D-2mv")
images = {}

if multiview:
    st.subheader("Fotos (misma pose, distintos lados)")
    cols = st.columns(4)
    for col, (key, label) in zip(cols, MV_SLOTS):
        with col:
            up = st.file_uploader(label, type=["png", "jpg", "jpeg", "webp"], key=key)
            if up:
                images[key] = Image.open(up)
                st.image(images[key], use_container_width=True)
else:
    c1, c2 = st.columns(2)
    with c1:
        up = st.file_uploader("Foto principal (frente)", type=["png", "jpg", "jpeg", "webp"])
        if up:
            images["image"] = Image.open(up)
            st.image(images["image"], use_container_width=True)
    if not SPACES[engine]:
        with c2:
            up2 = st.file_uploader("Foto de espalda (opcional)", type=["png", "jpg", "jpeg", "webp"])
            if up2:
                images["back"] = Image.open(up2)
                st.image(images["back"], use_container_width=True)

ready = ("mv_image_front" in images) if multiview else ("image" in images)
if st.button("✨ Generar 3D", type="primary", disabled=not ready, use_container_width=True):
    st.session_state.pop("raw", None)
    try:
        if SPACES[engine]:
            with st.status("Generando con Hunyuan3D… (puede tardar 1–4 min y hacer fila)", expanded=True) as s:
                st.write("Conectando al Space…")
                mv_paths = {k: save_temp(v) for k, v in images.items() if k.startswith("mv_")}
                img_path = save_temp(images["image"]) if "image" in images else None
                path, has_tex = run_hunyuan(space, token, img_path, mv_paths, textured, steps,
                                            int(seed), octree, rembg_remote, log=st.write)
                glb = to_glb_bytes(path)
                if has_tex:
                    st.session_state.glb = glb
                else:
                    # forma sin color: se guarda para pintarla con la foto
                    st.session_state.raw = glb
                    st.session_state.paint_front = images.get("image") or images.get("mv_image_front")
                    st.session_state.paint_back = images.get("mv_image_back")
                    st.session_state.glb = glb
                    if textured:
                        st.write("El Space no tiene la textura activada: generé la forma y la pinto con tu foto.")
                s.update(label="¡Listo!", state="complete")
        else:
            with st.spinner("Inflando silueta…"):
                front = images["image"]
                back = images.get("back")
                if rembg_local:
                    front = remove_bg(front)
                    back = remove_bg(back) if back is not None else None
                st.session_state.glb, found = inflate_local(front, back, depth, step, use_body, back_curve)
                if use_body and not found:
                    st.warning("No reconocí la pose (hombros y caderas deben verse de frente). "
                               "Usé el inflado simple.")
    except Exception as e:
        st.error(f"No se pudo generar: {e}")
        if SPACES[engine]:
            st.info("Causas típicas: se acabó la cuota gratis de GPU (agrega un token o espera), "
                    "el Space está dormido o cambió de nombre. Mientras, prueba el motor 'Inflado local'.")

if "glb" in st.session_state:
    st.subheader("Resultado")
    if "raw" in st.session_state:
        c1, c2 = st.columns(2)
        with c1:
            paint = st.toggle("Pintar con la foto (experimental)", value=True)
        with c2:
            axis = st.selectbox("Si la foto queda de lado o al revés, cambia esto:", list(AXES), index=0,
                                disabled=not paint)
        if paint:
            key = (axis, id(st.session_state.raw))
            if st.session_state.get("paint_key") != key:
                try:
                    st.session_state.glb = paint_mesh(st.session_state.raw, st.session_state.paint_front,
                                                      st.session_state.paint_back, axis)
                except Exception as e:
                    st.warning(f"No pude pintar la malla: {e}")
                    st.session_state.glb = st.session_state.raw
                st.session_state.paint_key = key
        else:
            st.session_state.glb = st.session_state.raw
            st.session_state.paint_key = None
    show_model(st.session_state.glb)
    st.download_button("⬇️ Descargar modelo .glb", st.session_state.glb, file_name="modelo_3d.glb",
                       mime="model/gltf-binary", use_container_width=True)
    st.caption("El .glb se abre en Blender, el Visor 3D de Windows o gltf-viewer.donmccurdy.com")
