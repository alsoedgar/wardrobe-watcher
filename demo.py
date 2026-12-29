# /// script
# requires-python = ">=3.11"
# dependencies = ["onnxruntime==1.32.0", "numpy==2.4.6", "pillow==13.0.0"]
# ///
"""Run the local clothing demo with uv run --python 3.11 demo.py --open."""
import argparse
import base64
import json
import os
import subprocess
import zipfile
import webbrowser
from http.client import HTTPConnection, HTTPSConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from threading import Lock
from time import monotonic
from urllib.parse import urlsplit

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps, ImageFilter

ROOT = Path(__file__).resolve().parent
ADDRESS = ("127.0.0.1", 8765)
HOST = f"{ADDRESS[0]}:{ADDRESS[1]}"
ORIGIN = f"http://{HOST}"
MAX_BYTES = 5 * 1024 * 1024
MAX_PIXELS = 16_000_000
ASSETS = {"/": ("demo.html", "text/html; charset=utf-8"), "/sample.jpg": ("sample.jpg", "image/jpeg")}
for name in ("wardrobe-engine.js", "pieces.js", "closet.js", "closet-store.js", "closet.css", "cutout.js", "alignment.js", "drape.js", "details.js"):
    ASSETS["/" + name] = (name, "text/css; charset=utf-8" if name.endswith(".css") else "text/javascript; charset=utf-8")


def unit(vector):
    return vector / max(float(np.linalg.norm(vector)), 1e-12)


class Wardrobe:
    def __init__(self, config):
        self.labels = config["labels"]
        temp = float(config.get("temperature", 1.0))
        self.temperature = temp if np.isfinite(temp) and temp > 0 else 1.0
        parts = config.get("components") or [{"file": "wardrobe.onnx", "size": config["size"]}]
        ort.disable_telemetry_events()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self.retriever = None
        if all((ROOT/p).exists() for p in ["similarity.onnx","catalog.npz","catalog-thumbs.zip"]):
            self.retriever = ort.InferenceSession(str(ROOT/"similarity.onnx"),sess_options=options,
                                                  providers=["CPUExecutionProvider"])
            with np.load(ROOT/"catalog.npz") as db:
                self.items=json.loads(str(db["meta"]))
                self.vectors=db["vectors"].astype(np.float32)
                self.owners=db["owner"]
                assert len(self.owners)==len(self.vectors), "catalog owner/vector length mismatch"
                unique_owners, first_indices=np.unique(self.owners,return_index=True)
                assert len(unique_owners)==len(self.items) and int(unique_owners[0])==0 and int(unique_owners[-1])==len(self.items)-1, "catalog owners must cover every item"
                self.main_views=first_indices
            self.thumbs=zipfile.ZipFile(ROOT/"catalog-thumbs.zip")
        else:
            self.thumbs=None
        self.seg = ort.InferenceSession(str(ROOT / "cutout.onnx"), sess_options=options,
                                        providers=["CPUExecutionProvider"])
        self.models = []
        for part in parts:
            session = ort.InferenceSession(str(ROOT / part["file"]), sess_options=options,
                                           providers=["CPUExecutionProvider"])
            self.models.append((session, part["size"]))

    def close(self):
        if self.thumbs is not None:
            self.thumbs.close()
            self.thumbs=None

    def vector(self,image):
        small=image.resize((64,64),Image.Resampling.BILINEAR)
        rgb=np.asarray(small,dtype=np.float32).transpose(2,0,1)[None]
        return self.retriever.run(None,{"rgb":rgb})[0][0]

    def matches(self,image,category):
        # Compare the original view and a white-background crop. Each product
        # gets one result even when the index contains multiple camera angles.
        raw=self.vector(image)
        mask=self.mask(image)
        box=mask.point(lambda v: 255 if v>=100 else 0).getbbox()
        crop=raw
        if box:
            work=image.copy()
            work.thumbnail((720,720))
            if mask.size!=work.size:
                mask=mask.resize(work.size,Image.Resampling.BILINEAR)
            isolated=Image.new("RGB",work.size,"white")
            isolated.paste(work,mask=mask)
            crop=self.vector(isolated.crop(box))
        a=self.vectors@raw
        b=self.vectors@crop
        scores=np.maximum(a,b)*.8+(a+b)*.1
        products=np.full(len(self.items),-1.,dtype=np.float32)
        np.maximum.at(products,self.owners,scores)
        # Many extra views show only a sole or heel. Favor canonical views,
        # except when an alternate view is a near-duplicate of the query.
        primary=scores[self.main_views]
        products=np.where(products>.95,products,.9*primary+.1*products)
        results=[]
        for i in np.argsort(-products):
            item=self.items[i]
            if category and item["category"]!=category:continue
            results.append({**item,"thumb":base64.b64encode(self.thumbs.read(str(i))).decode("ascii")})
            if len(results)==5:break
        return {"results":results,"count":len(self.items),"feature":unit(raw+crop).tolist()}

    def mask(self, image):
        rgb = np.asarray(image.resize((160,160), Image.Resampling.BILINEAR), dtype=np.float32)
        x = rgb.transpose(2,0,1)[None]
        a = self.seg.run(None, {"rgb": x})[0][0,0]
        b = self.seg.run(None, {"rgb": x[:,:,:,::-1]})[0][0,0,:,::-1]
        coarse = Image.fromarray(((a+b)*127.5).astype(np.uint8)).filter(ImageFilter.MedianFilter(3))
        work = image.copy()
        work.thumbnail((720,720))
        # Edge-aware refinement using local linear regression on luminance.
        def mean(arr):
            return np.asarray(Image.fromarray((arr*255).clip(0,255).astype(np.uint8))
                              .filter(ImageFilter.BoxBlur(4)),dtype=np.float32)/255
        lum=np.asarray(work.convert("L"),dtype=np.float32)/255
        p=np.asarray(coarse.resize(work.size,Image.Resampling.BILINEAR),dtype=np.float32)/255
        m,q=mean(lum),mean(p)
        gain=(mean(lum*p)-m*q)/(np.maximum(mean(lum*lum)-m*m,0)+.012)
        refined=q+gain*(lum-m)
        return Image.fromarray(((refined-.32)*710).clip(0,255).astype(np.uint8))

    def predict(self, image):
        scores, vectors = [], []
        for session, size in self.models:
            resized = image.resize((size, size), Image.Resampling.BILINEAR)
            rgb = np.asarray(resized, dtype=np.float32).transpose(2, 0, 1)[None]
            logits, embedding = session.run(["logits", "embedding"], {"rgb": rgb})
            scores.append(logits[0])
            vectors.append(unit(embedding[0]))
        return {"labels": self.labels, "logits": np.mean(scores, axis=0).tolist(),
                "temperature": self.temperature,
                "embedding": unit(np.concatenate(vectors)).tolist()}


def decode(data):
    with Image.open(BytesIO(data), formats=["JPEG"]) as image:
        if image.width * image.height > MAX_PIXELS:
            raise Image.DecompressionBombError()
        return ImageOps.exif_transpose(image).convert("RGB")


def listings(query, photo=None):
    """Only explicit visual searches include a resized garment image."""
    profile = "https://shopify.dev/ucp/agent-profiles/examples/2026-08-25/valid-with-capabilities.json"
    request = {
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": "search_catalog", "arguments": {
            "meta": {"ucp-agent": {"profile": profile}},
            "catalog": {"query": query, "view": "compact", "context": {"address_country": "US"},
                        "filters": {"available": True}, "pagination": {"limit": 8}},
        }},
    }
    if photo:
        request["params"]["arguments"]["catalog"]["like"] = [
            {"image":{"content_type":"image/jpeg","data":photo}}]
    conn = HTTPSConnection("catalog.shopify.com", timeout=10)
    try:
        conn.request("POST", "/api/ucp/mcp", json.dumps(request).encode(), {
            "Content-Type": "application/json", "Accept": "application/json, text/event-stream"
        })
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError("Catalog unavailable")
        body = response.read(3_000_000).decode("utf-8")
        if "text/event-stream" in response.getheader("Content-Type", ""):
            messages = (json.loads(s[5:]) for s in body.splitlines() if s.startswith("data:"))
            payload = next(m for m in messages if m.get("id") == 1)
        else:
            payload = json.loads(body)
    finally:
        conn.close()
    results = []
    for product in payload["result"]["structuredContent"]["products"]:
        for variant in product.get("variants", []):
            if variant.get("availability", {}).get("available") is False:
                continue
            url = variant.get("url") or ""
            parsed = urlsplit(url)
            if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
                continue
            title = variant.get("title") or product.get("title") or parsed.hostname
            media = variant.get("media") or product.get("media") or []
            thumb = next((m["url"] for m in media if m.get("type") == "image"
                          and str(m.get("url")).startswith("https://cdn.shopify.com/")), "")
            sizes = [str(v.get("label",""))[:24] for o in product.get("options",[])
                     if str(o.get("name","")).lower()=="size" for v in o.get("values",[])]
            results.append({"title": str(title)[:160], "url": url, "thumb":thumb,
                            "sizes":sizes[:20]})
            break
    return results[:8]


class Handler(BaseHTTPRequestHandler):
    # Serialize decoding and inference, including when multiple tabs are open.
    predict_lock = Lock()
    catalog_lock = Lock()
    next_lookup = 0
    timeout = 10

    def log_message(self, *args):
        pass

    def reply(self, status, body=b"", mime="text/plain"):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self' 'unsafe-inline'; "
                         "style-src 'self' 'unsafe-inline'; img-src 'self' data: blob: https://cdn.shopify.com; media-src 'self' blob:; "
                         "connect-src 'self'; object-src 'none'; base-uri 'none'; form-action 'self'")
        self.end_headers()
        self.wfile.write(body)

    def local(self):
        origins = self.headers.get_all("Origin", [])
        return (self.headers.get_all("Host") == [HOST] and
                (origins == [ORIGIN] or (self.command == "GET" and not origins)))

    def do_GET(self):
        if not self.local():
            return self.reply(403)
        if self.path not in ASSETS:
            return self.reply(404)
        name, mime = ASSETS[self.path]
        try:
            body = (ROOT / name).read_bytes()
        except OSError:
            return self.reply(404)
        self.reply(200, body, mime)

    def do_POST(self):
        if not self.local():
            return self.reply(403)
        if self.path not in ("/predict", "/listings", "/mask", "/visual", "/tag", "/match"):
            return self.reply(404)
        visual = self.path == "/visual"
        catalog = visual or self.path == "/listings"
        if self.headers.get_content_type() != ("application/json" if visual else "text/plain" if catalog else "image/jpeg"):
            return self.reply(415)
        lengths = self.headers.get_all("Content-Length", [])
        if "Transfer-Encoding" in self.headers or len(lengths) != 1 or not lengths[0].isdecimal():
            return self.reply(400)
        if len(lengths[0]) > 10 or int(lengths[0]) > MAX_BYTES:
            return self.reply(413)
        if catalog:
            if int(lengths[0]) > (600000 if visual else 640):
                return self.reply(413)
            query = self.rfile.read(int(lengths[0])).decode("utf-8", errors="replace").strip()
            photo = None
            if visual:
                try:
                    obj = json.loads(query)
                    query = obj["query"].strip()
                    image = decode(base64.b64decode(obj["photo"], validate=True))
                    image.thumbnail((512,512))
                    buf = BytesIO()
                    image.save(buf,"JPEG",quality=88)
                    photo = base64.b64encode(buf.getvalue()).decode("ascii")
                except (KeyError, AttributeError, TypeError, ValueError, OSError, Image.DecompressionBombError):
                    return self.reply(400)
            if not 1 <= len(query) <= 160 or not query.isprintable():
                return self.reply(400)
            with self.catalog_lock:
                if monotonic() < Handler.next_lookup:
                    return self.reply(429)
                Handler.next_lookup = monotonic() + 2
            try:
                results = listings(query, photo)
            except (OSError, HTTPException, KeyError, ValueError, TypeError, AttributeError, StopIteration):
                return self.reply(502)
            return self.reply(200, json.dumps(results).encode(), "application/json")
        with self.predict_lock:
            try:
                size = int(lengths[0])
                data = self.rfile.read(size)
                if len(data) != size:
                    return self.reply(400)
                image = decode(data)
            except Image.DecompressionBombError:
                return self.reply(413)
            except (OSError, ValueError, SyntaxError):
                return self.reply(400)
            if self.path == "/match":
                if self.server.model.retriever is None:
                    return self.reply(503)
                category=self.headers.get("X-Garment","")
                if category and category not in self.server.model.labels:
                    return self.reply(400)
                matches=self.server.model.matches(image,category)
                return self.reply(200,json.dumps(matches,allow_nan=False).encode(),"application/json")
            if self.path == "/tag":
                image.thumbnail((1800,1800))
                buf = BytesIO()
                image.save(buf, "JPEG", quality=96)
                try:
                    text = subprocess.run(
                        ["powershell.exe", "-NonInteractive", "-NoProfile", "-File", str(ROOT/"tag-reader.ps1")],
                        input=base64.b64encode(buf.getvalue()), capture_output=True, check=True,
                        timeout=12, creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0)
                    ).stdout.decode("utf-8",errors="replace")
                except (OSError, subprocess.SubprocessError):
                    return self.reply(503)
                return self.reply(200,json.dumps(text[:1500]).encode(),"application/json")
            if self.path == "/mask":
                stream = BytesIO()
                self.server.model.mask(image).save(stream, "PNG")
                return self.reply(200, stream.getvalue(), "image/png")
            result = self.server.model.predict(image)
        self.reply(200, json.dumps(result, allow_nan=False).encode(), "application/json")


class LocalHTTPServer(ThreadingHTTPServer):
    # On Windows, SO_REUSEADDR lets a second process silently bind the same port.
    allow_reuse_address = os.name != "nt"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--open", action="store_true", help="Open the demo in your default browser")
    args = parser.parse_args()
    if args.open:
        check = HTTPConnection(*ADDRESS, timeout=1)
        try:
            check.request("GET", "/")
            if b"<title>Wardrobe Watcher" in check.getresponse().read(600):
                webbrowser.open(ORIGIN + "/")
                return
        except OSError:
            pass
        finally:
            check.close()
    config = json.loads((ROOT / "wardrobe.json").read_text(encoding="utf-8"))
    with LocalHTTPServer(ADDRESS, Handler) as server:
        server.model = Wardrobe(config)
        print(f"Wardrobe Watcher at {ORIGIN}/   Press Ctrl+C to stop.", flush=True)
        if args.open:
            webbrowser.open(ORIGIN + "/")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.model.close()


if __name__ == "__main__":
    main()
