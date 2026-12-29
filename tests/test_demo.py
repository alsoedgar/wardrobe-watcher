"""Standalone unit and HTTP route tests for demo.py (no network, GPU, or LFS weights required)."""
import email.message
import io
import json
import re
import socket
import sys
import threading
import unittest
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    import numpy as np
    from PIL import Image
    import demo
except ImportError as exc:  # pragma: no cover - graceful skip when deps absent
    np = None
    Image = None
    demo = None
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None


def _make_jpeg_bytes(size=(40, 30), color=(120, 140, 100), exif_orientation=None):
    image = Image.new("RGB", size, color)
    buf = io.BytesIO()
    save_kwargs = {"format": "JPEG", "quality": 90}
    if exif_orientation is not None:
        exif = Image.Exif()
        exif[0x0112] = exif_orientation
        save_kwargs["exif"] = exif
    image.save(buf, **save_kwargs)
    return buf.getvalue()


def _make_headers(pairs):
    headers = email.message.Message()
    for name, value in pairs:
        headers[name] = value
    return headers


def _raw_http_status(port, raw_request):
    with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
        sock.sendall(raw_request)
        chunks = []
        while True:
            data = sock.recv(4096)
            if not data:
                break
            chunks.append(data)
            if b"\r\n" in b"".join(chunks):
                break
    status_line = b"".join(chunks).split(b"\r\n", 1)[0].decode("ascii", errors="replace")
    return int(status_line.split()[1])


@unittest.skipIf(_IMPORT_ERROR is not None, f"demo dependencies unavailable: {_IMPORT_ERROR}")
class TestUnit(unittest.TestCase):
    def test_normal_vector(self):
        vec = np.array([3.0, 4.0], dtype=np.float32)
        result = demo.unit(vec)
        np.testing.assert_allclose(result, [0.6, 0.8], atol=1e-6)
        self.assertAlmostEqual(float(np.linalg.norm(result)), 1.0, places=6)

    def test_negative_components(self):
        vec = np.array([-1.0, 2.0, -2.0], dtype=np.float64)
        result = demo.unit(vec)
        self.assertAlmostEqual(float(np.linalg.norm(result)), 1.0, places=12)
        np.testing.assert_allclose(result, [-1 / 3, 2 / 3, -2 / 3], atol=1e-12)

    def test_zero_vector_returns_zero_without_nan(self):
        vec = np.zeros(8, dtype=np.float32)
        result = demo.unit(vec)
        self.assertFalse(np.isnan(result).any())
        self.assertFalse(np.isinf(result).any())
        np.testing.assert_array_equal(result, vec)

    def test_sub_epsilon_vector_is_finite(self):
        vec = np.array([1e-20, -1e-20], dtype=np.float64)
        result = demo.unit(vec)
        self.assertTrue(np.isfinite(result).all())


@unittest.skipIf(_IMPORT_ERROR is not None, f"demo dependencies unavailable: {_IMPORT_ERROR}")
class TestDecode(unittest.TestCase):
    def test_decodes_valid_jpeg(self):
        raw = _make_jpeg_bytes(size=(48, 32))
        image = demo.decode(raw)
        self.assertEqual(image.mode, "RGB")
        self.assertEqual(image.size, (48, 32))

    def test_respects_exif_orientation(self):
        raw = _make_jpeg_bytes(size=(60, 40), exif_orientation=6)
        image = demo.decode(raw)
        self.assertEqual(image.mode, "RGB")
        self.assertEqual(image.size, (40, 60))

    def test_rejects_invalid_bytes(self):
        with self.assertRaises((OSError, ValueError)):
            demo.decode(b"not a jpeg at all")

    def test_rejects_non_jpeg_png_bytes(self):
        buf = io.BytesIO()
        Image.new("RGB", (16, 16), (0, 0, 0)).save(buf, format="PNG")
        with self.assertRaises((OSError, ValueError)):
            demo.decode(buf.getvalue())

    def test_rejects_oversized_image_metadata(self):
        fake_image = mock.MagicMock()
        fake_image.__enter__.return_value = fake_image
        fake_image.__exit__.return_value = False
        fake_image.width = 5000
        fake_image.height = 5000  # 25_000_000 > demo.MAX_PIXELS (16_000_000)
        with mock.patch.object(demo.Image, "open", return_value=fake_image):
            with self.assertRaises(Image.DecompressionBombError):
                demo.decode(b"placeholder")


@unittest.skipIf(_IMPORT_ERROR is not None, f"demo dependencies unavailable: {_IMPORT_ERROR}")
class TestAssets(unittest.TestCase):
    def test_required_assets_exist_and_have_utf8_charset(self):
        self.assertIn("/", demo.ASSETS)
        self.assertIn("/sample.jpg", demo.ASSETS)
        for route, (filename, mime) in demo.ASSETS.items():
            path = demo.ROOT / filename
            self.assertTrue(path.is_file(), f"Missing asset for {route}: {path}")
            if filename.endswith((".html", ".css", ".js")):
                self.assertIn(
                    "charset=utf-8",
                    mime.lower(),
                    f"Asset {route} ({mime}) must specify charset=utf-8",
                )

    def test_html_local_references_are_in_assets(self):
        html = (demo.ROOT / "demo.html").read_text(encoding="utf-8")
        refs = set(re.findall(r"""(?:src|href)=["'](/[^"'#?]+)["']""", html))
        self.assertTrue(refs, "Expected local asset references in demo.html")
        missing = sorted(refs - set(demo.ASSETS))
        self.assertEqual(missing, [], f"Local assets referenced in demo.html missing from ASSETS: {missing}")


@unittest.skipIf(_IMPORT_ERROR is not None, f"demo dependencies unavailable: {_IMPORT_ERROR}")
class TestWardrobeMask(unittest.TestCase):
    def test_mask_does_not_mutate_caller_image(self):
        wardrobe = demo.Wardrobe.__new__(demo.Wardrobe)
        fake_seg = mock.Mock()
        yy, xx = np.mgrid[0:160, 0:160]
        blob = (((xx - 80) ** 2 + (yy - 80) ** 2) < 40**2).astype(np.float32)
        fake_seg.run.return_value = [blob[None, None, :, :]]
        wardrobe.seg = fake_seg

        # Larger than Wardrobe.mask()'s (720, 720) thumbnail cap so missing copy() would mutate it.
        arr = np.zeros((800, 1000, 3), dtype=np.uint8)
        arr[:, :, 0] = np.linspace(0, 255, 1000, dtype=np.uint8)[None, :]
        arr[:, :, 1] = np.linspace(0, 255, 800, dtype=np.uint8)[:, None]
        arr[:, :, 2] = 90
        source = Image.fromarray(arr, mode="RGB")
        before_size = source.size
        before_mode = source.mode
        before_bytes = source.tobytes()

        mask = wardrobe.mask(source)

        self.assertEqual(fake_seg.run.call_count, 2)
        self.assertEqual(mask.mode, "L")
        self.assertLessEqual(mask.width, 720)
        self.assertLessEqual(mask.height, 720)
        self.assertEqual(source.size, before_size)
        self.assertEqual(source.mode, before_mode)
        self.assertEqual(source.tobytes(), before_bytes)


@unittest.skipIf(_IMPORT_ERROR is not None, f"demo dependencies unavailable: {_IMPORT_ERROR}")
class TestHandlerLocal(unittest.TestCase):
    def _is_local(self, command, header_pairs):
        stub = mock.Mock()
        stub.command = command
        stub.headers = _make_headers(header_pairs)
        return demo.Handler.local(stub)

    def test_accepts_matching_host_and_origin(self):
        self.assertTrue(self._is_local("GET", [("Host", demo.HOST), ("Origin", demo.ORIGIN)]))
        self.assertTrue(self._is_local("POST", [("Host", demo.HOST), ("Origin", demo.ORIGIN)]))

    def test_accepts_get_without_origin(self):
        self.assertTrue(self._is_local("GET", [("Host", demo.HOST)]))

    def test_rejects_foreign_host(self):
        for bad_host in ("evil.example:8765", "localhost:8765", "127.0.0.1:9999"):
            self.assertFalse(self._is_local("GET", [("Host", bad_host)]))
            self.assertFalse(self._is_local("POST", [("Host", bad_host), ("Origin", demo.ORIGIN)]))

    def test_rejects_duplicate_host(self):
        self.assertFalse(self._is_local("GET", [("Host", demo.HOST), ("Host", demo.HOST)]))

    def test_rejects_foreign_or_duplicate_origin(self):
        self.assertFalse(self._is_local("GET", [("Host", demo.HOST), ("Origin", "http://evil.example")]))
        self.assertFalse(self._is_local("POST", [("Host", demo.HOST), ("Origin", "https://127.0.0.1:8765")]))
        self.assertFalse(
            self._is_local("POST", [("Host", demo.HOST), ("Origin", demo.ORIGIN), ("Origin", demo.ORIGIN)])
        )

    def test_rejects_post_without_origin(self):
        self.assertFalse(self._is_local("POST", [("Host", demo.HOST)]))


class _StubModel:
    labels = ["dress", "hat", "longsleeve", "outwear", "pants", "shirt", "shoes", "shorts", "skirt", "t-shirt"]
    retriever = None

    def predict(self, _image):
        return {
            "labels": self.labels,
            "logits": [0.0] * len(self.labels),
            "embedding": [1.0, 0.0],
        }


@unittest.skipIf(_IMPORT_ERROR is not None, f"demo dependencies unavailable: {_IMPORT_ERROR}")
class TestHTTPRoutes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), demo.Handler)
        cls.server.model = _StubModel()
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)

    def _request(self, method, path, body=b"", headers=None):
        conn = HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            conn.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
            for key, value in (headers or {}).items():
                conn.putheader(key, value)
            conn.endheaders(body)
            resp = conn.getresponse()
            return resp.status, resp.read(), dict(resp.getheaders())
        finally:
            conn.close()

    def test_get_root_returns_200_with_security_headers(self):
        status, body, headers = self._request("GET", "/", headers={"Host": demo.HOST})
        self.assertEqual(status, 200)
        self.assertIn(b"<title>Wardrobe Watcher", body)
        self.assertEqual(headers.get("X-Content-Type-Options"), "nosniff")
        self.assertEqual(headers.get("X-Frame-Options"), "DENY")

    def test_bad_host_returns_403(self):
        status, _, _ = self._request("GET", "/", headers={"Host": "evil.example:8765"})
        self.assertEqual(status, 403)
        status, _, _ = self._request(
            "POST",
            "/predict",
            body=b"abc",
            headers={
                "Host": "evil.example:8765",
                "Origin": demo.ORIGIN,
                "Content-Type": "image/jpeg",
                "Content-Length": "3",
            },
        )
        self.assertEqual(status, 403)

    def test_post_missing_or_foreign_origin_returns_403(self):
        status, _, _ = self._request(
            "POST",
            "/predict",
            body=b"abc",
            headers={"Host": demo.HOST, "Content-Type": "image/jpeg", "Content-Length": "3"},
        )
        self.assertEqual(status, 403)
        status, _, _ = self._request(
            "POST",
            "/predict",
            body=b"abc",
            headers={
                "Host": demo.HOST,
                "Origin": "http://evil.example",
                "Content-Type": "image/jpeg",
                "Content-Length": "3",
            },
        )
        self.assertEqual(status, 403)

    def test_unknown_routes_return_404(self):
        status, _, _ = self._request("GET", "/does-not-exist", headers={"Host": demo.HOST})
        self.assertEqual(status, 404)
        status, _, _ = self._request(
            "POST",
            "/unknown",
            headers={"Host": demo.HOST, "Origin": demo.ORIGIN, "Content-Length": "0"},
        )
        self.assertEqual(status, 404)

    def test_wrong_content_type_on_predict_returns_415(self):
        status, _, _ = self._request(
            "POST",
            "/predict",
            body=b"hello",
            headers={
                "Host": demo.HOST,
                "Origin": demo.ORIGIN,
                "Content-Type": "text/plain",
                "Content-Length": "5",
            },
        )
        self.assertEqual(status, 415)

    def test_missing_or_bad_content_length_on_predict_returns_400(self):
        base = (
            f"POST /predict HTTP/1.1\r\n"
            f"Host: {demo.HOST}\r\n"
            f"Origin: {demo.ORIGIN}\r\n"
            f"Content-Type: image/jpeg\r\n"
            f"Connection: close\r\n"
        )
        self.assertEqual(_raw_http_status(self.port, (base + "\r\n").encode("ascii")), 400)
        self.assertEqual(
            _raw_http_status(self.port, (base + "Content-Length: abc\r\n\r\n").encode("ascii")),
            400,
        )
        self.assertEqual(
            _raw_http_status(
                self.port,
                (base + "Content-Length: 1\r\nContent-Length: 1\r\n\r\n").encode("ascii"),
            ),
            400,
        )

    def test_oversized_content_length_on_predict_returns_413(self):
        raw = (
            f"POST /predict HTTP/1.1\r\n"
            f"Host: {demo.HOST}\r\n"
            f"Origin: {demo.ORIGIN}\r\n"
            f"Content-Type: image/jpeg\r\n"
            f"Content-Length: {demo.MAX_BYTES + 1}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("ascii")
        self.assertEqual(_raw_http_status(self.port, raw), 413)

    def test_predict_with_valid_jpeg_returns_200(self):
        jpeg = _make_jpeg_bytes()
        status, body, headers = self._request(
            "POST",
            "/predict",
            body=jpeg,
            headers={
                "Host": demo.HOST,
                "Origin": demo.ORIGIN,
                "Content-Type": "image/jpeg",
                "Content-Length": str(len(jpeg)),
            },
        )
        self.assertEqual(status, 200)
        self.assertEqual(headers.get("Content-Type"), "application/json")
        payload = json.loads(body.decode("utf-8"))
        self.assertEqual(payload["labels"], _StubModel.labels)
        self.assertEqual(len(payload["logits"]), len(_StubModel.labels))


if __name__ == "__main__":
    unittest.main()
