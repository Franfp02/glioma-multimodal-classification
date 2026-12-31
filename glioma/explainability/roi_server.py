"""Selector de ROI por navegador para servidores SSH sin X11 (solo biblioteca estándar: ``http.server``, ``json``, ``base64``).

Sirve en ``127.0.0.1`` (el *port forwarding* automático de Cursor Remote-SSH lo expone en el equipo local) una página con un ``<canvas>`` HTML5 que
muestra el mapa de la lámina completa (``ov25_wsi_attention.png`` si existe, luego ``ov25_wsi_he.png`` y, si no, una miniatura H&E calculada al vuelo).
Un clic fija el CENTRO de la ROI y dibuja su rectángulo exacto (672 um de lado, acotado al 10 % del lado menor del tejido y con un mínimo de 3 x P0); "Guardar" envía el punto al servidor,
que lo convierte a coordenadas del nivel 0 (la ROI nunca sale de ``(W0, H0)``) y actualiza ``selected_rois.csv``. La conversión autoritativa es SIEMPRE la del servidor.
"""

from __future__ import annotations

import base64
import io
import json
import logging
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Mapping, Optional

from glioma.explainability.roi_registry import RoiSelection, get_roi, roi_side, select_roi, to_level0, upsert_roi
from glioma.explainability.slide_io import SlideReader
from glioma.explainability.tissue_mask import tissue_min_side

logger = logging.getLogger(__name__)
IMAGE_PRIORITY: tuple[str, ...] = ("ov25_wsi_attention.png", "ov25_wsi_he.png")
MAX_BODY_BYTES: int = 4096
MAX_ASPECT_ERROR: float = 0.01


@dataclass(frozen=True)
class SlideView:
    """Lo que el navegador necesita de una lámina: imagen PNG, dimensiones del nivel 0, escalas exactas y tamaño de la ROI."""

    slide_id: str
    mpp_nat: float
    dimensions: tuple[int, int]
    image_png: bytes
    image_size: tuple[int, int]
    roi_side: int
    source: str
    tissue_min_side: Optional[int] = None

    @property
    def scale(self) -> tuple[float, float]:
        """``(s_x, s_y) = (W0 / W_C, H0 / H_C)``."""
        return self.dimensions[0] / self.image_size[0], self.dimensions[1] / self.image_size[1]


def build_view(slide_id: str, reader: SlideReader, results_dir: Path, cfg: dict[str, Any], geojson_path: Optional[Path] = None) -> SlideView:
    """Vista de una lámina con la mejor imagen disponible (mapas de 09d) o una miniatura calculada de la propia lámina.

    Raises:
        ValueError: Si la imagen no conserva la proporción de la lámina (más de un 1 %) o la lámina no declara MPP.
    """
    from PIL import Image

    min_side = tissue_min_side(geojson_path) if geojson_path is not None else None      # tope proporcional de la ROI en biopsias pequeñas
    side = roi_side(reader.mpp, cfg, min_side)
    source = next((results_dir / slide_id / n for n in IMAGE_PRIORITY if (results_dir / slide_id / n).is_file()), None)
    if source is not None:
        png, name = source.read_bytes(), source.name
        size = Image.open(io.BytesIO(png)).size
    else:
        rgb, _ = reader.read_overview(int(cfg["heatmap"]["wsi_canvas_max_side"]))
        buffer = io.BytesIO()
        Image.fromarray(rgb).save(buffer, format="PNG")
        png, name, size = buffer.getvalue(), "miniatura H&E (sin mapa de 09d)", (rgb.shape[1], rgb.shape[0])
        logger.warning("%s: no hay mapa ov25 en %s; se muestra la miniatura H&E", slide_id, results_dir)
    view = SlideView(slide_id, float(reader.mpp), reader.dimensions, png, size, side, name, min_side)
    if abs(view.scale[0] - view.scale[1]) / view.scale[0] > MAX_ASPECT_ERROR:
        raise ValueError(f"{name}: escalas {view.scale} incoherentes; la imagen no tiene la proporción de la lámina {reader.dimensions}")
    return view


class RoiApp:
    """Estado del selector: vistas de las láminas y CSV de destino. Independiente de HTTP (comprobable sin red)."""

    def __init__(self, views: Mapping[str, SlideView], rois_csv: Path, cfg: dict[str, Any]) -> None:
        if not views:
            raise ValueError("Se necesita al menos una lámina")
        self.views, self.rois_csv, self.cfg = dict(views), Path(rois_csv), cfg

    def slide_payload(self, slide_id: str) -> dict[str, Any]:
        """JSON de una lámina: imagen en base64, geometría, tamaño de la ROI y ROI ya registrada (o ``None``)."""
        view = self._view(slide_id)
        saved = get_roi(self.rois_csv, slide_id)
        return {"slide_id": slide_id, "image": base64.b64encode(view.image_png).decode("ascii"), "width": view.image_size[0],
                "height": view.image_size[1], "s_x": view.scale[0], "s_y": view.scale[1], "mpp_nat": view.mpp_nat, "roi_side": view.roi_side,
                "dimensions": list(view.dimensions), "source": view.source, "saved": list(saved.bbox) if saved else None}

    def save(self, slide_id: str, x_px: float, y_px: float, space: str = "canvas") -> RoiSelection:
        """Convierte el punto a nivel 0, calcula la ROI contenida en la lámina y la registra (reemplaza la anterior).

        Raises:
            ValueError: Si la lámina no está en el selector, el punto es inválido o cae fuera de la lámina.
        """
        view = self._view(slide_id)
        center = to_level0((x_px, y_px), view.scale, space)
        selection = select_roi(slide_id, view.mpp_nat, view.dimensions, center, self.cfg, view.tissue_min_side)
        upsert_roi(self.rois_csv, selection)
        return selection

    def _view(self, slide_id: str) -> SlideView:
        if slide_id not in self.views:
            raise ValueError(f"Lámina desconocida: {slide_id}")
        return self.views[slide_id]


def _handler(app: RoiApp) -> type[BaseHTTPRequestHandler]:
    """Clase de *handler* ligada a ``app`` (rutas ``/``, ``/api/slides``, ``/api/slide/<id>`` y ``POST /api/roi``)."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            logger.debug("http " + fmt, *args)

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, payload: Any, status: int = 200) -> None:
            self._send(status, json.dumps(payload).encode("utf-8"), "application/json")

        def do_GET(self) -> None:  # noqa: N802
            if self.path in ("/", "/index.html"):
                self._send(200, HTML.encode("utf-8"), "text/html; charset=utf-8")
            elif self.path == "/api/slides":
                self._json({"slides": sorted(app.views)})
            elif self.path.startswith("/api/slide/"):
                try:
                    self._json(app.slide_payload(self.path[len("/api/slide/"):]))
                except ValueError as error:
                    self._json({"error": str(error)}, 404)
            else:
                self._json({"error": "no encontrado"}, 404)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0") or 0)
            if self.path != "/api/roi" or not 0 < length <= MAX_BODY_BYTES:
                self._json({"error": "petición inválida"}, 400)
                return
            try:
                body = json.loads(self.rfile.read(length))
                s = app.save(str(body["slide_id"]), float(body["x_px"]), float(body["y_px"]), str(body.get("space", "canvas")))
                self._json({"saved": s.as_row(), "bbox": list(s.bbox)})
            except (ValueError, KeyError, TypeError) as error:
                self._json({"error": str(error)}, 400)

    return Handler


def make_server(app: RoiApp, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    """Servidor HTTP ligado a ``host:port`` (``port=0`` elige uno libre; úsalo con ``server.server_address``)."""
    return ThreadingHTTPServer((host, port), _handler(app))


HTML: str = """<!doctype html><html lang="es"><head><meta charset="utf-8"><title>Selector de ROI</title>
<style>body{font-family:sans-serif;margin:12px}#info{margin:8px 0;font-size:14px}canvas{border:1px solid #888;max-width:100%;cursor:crosshair}
button{padding:6px 14px;font-size:14px}</style></head><body>
<label>Lámina: <select id="slide"></select></label> <button id="save" disabled>Guardar ROI</button>
<div id="info">Cargando…</div><canvas id="cv"></canvas>
<script>
let D=null,P=null;const cv=document.getElementById('cv'),ctx=cv.getContext('2d'),img=new Image(),info=document.getElementById('info');
const sel=document.getElementById('slide'),btn=document.getElementById('save');
function box(c){const w=D.roi_side/D.s_x,h=D.roi_side/D.s_y;
 return [Math.min(Math.max(c[0]-w/2,0),D.width-w),Math.min(Math.max(c[1]-h/2,0),D.height-h),w,h];}
function draw(){ctx.drawImage(img,0,0);
 if(D.saved){const s=D.saved;ctx.strokeStyle='#2ca02c';ctx.lineWidth=2;ctx.strokeRect(s[0]/D.s_x,s[1]/D.s_y,(s[2]-s[0])/D.s_x,(s[3]-s[1])/D.s_y);}
 if(P){const b=box(P);ctx.strokeStyle='#000';ctx.lineWidth=3;ctx.strokeRect(...b);ctx.strokeStyle='#ffd400';ctx.lineWidth=1.5;ctx.strokeRect(...b);}}
function text(){info.textContent=D.slide_id+' | '+D.source+' | MPP '+D.mpp_nat.toFixed(4)+' | ROI '+D.roi_side+'x'+D.roi_side+' px (nivel 0) | nivel 0 '+D.dimensions.join('x')+
 (D.saved?' | guardada [x1,y1,x2,y2]='+D.saved.join(','):' | sin ROI guardada')+(P?' | centro (lienzo) '+P.map(v=>v.toFixed(0)).join(','):'');}
async function load(id){const r=await fetch('/api/slide/'+encodeURIComponent(id));D=await r.json();if(D.error){info.textContent=D.error;return;}
 img.onload=()=>{cv.width=D.width;cv.height=D.height;P=null;btn.disabled=true;draw();text();};img.src='data:image/png;base64,'+D.image;}
cv.addEventListener('click',e=>{const r=cv.getBoundingClientRect();P=[(e.clientX-r.left)*cv.width/r.width,(e.clientY-r.top)*cv.height/r.height];btn.disabled=false;draw();text();});
btn.addEventListener('click',async()=>{const r=await fetch('/api/roi',{method:'POST',headers:{'Content-Type':'application/json'},
 body:JSON.stringify({slide_id:D.slide_id,x_px:P[0],y_px:P[1],space:'canvas'})});const j=await r.json();
 if(j.error){info.textContent='Error: '+j.error;return;}D.saved=j.bbox;P=null;btn.disabled=true;draw();text();});
sel.addEventListener('change',()=>load(sel.value));
fetch('/api/slides').then(r=>r.json()).then(j=>{j.slides.forEach(s=>{const o=document.createElement('option');o.value=s;o.textContent=s;sel.appendChild(o);});load(j.slides[0]);});
</script></body></html>"""
