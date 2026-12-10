"""
Katzenerkennung in Blink-Clips.

Nutzt ein YOLO-Modell im ONNX-Format über onnxruntime – gleiche Gewichte wie
Ultralytics, aber ohne PyTorch im Image (~120 MB statt ~3 GB).

Das Modell wird beim ersten Start nach DATA_DIR/models/ geladen und bleibt
dort über Neustarts erhalten.
"""

import asyncio
import json
import logging
import os
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

log = logging.getLogger(__name__)

# COCO-Klassen
COCO_CAT = 15
COCO_DOG = 16
INPUT_SIZE = 640

MODEL_URL = (
    "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.onnx"
)
MODEL_NAME = "yolo11n.onnx"


class CatDetector:
    """Erkennt Katzen in einzelnen Bildern. Thread-sicher ist nur das Laden,
    die Inferenz selbst wird vom Aufrufer serialisiert."""

    def __init__(self, model_dir: Path, confidence: float = 0.35):
        self.model_dir = Path(model_dir)
        self.confidence = confidence
        self._sess = None
        self._iname = None
        self._np = None
        self._cv2 = None

    # ── Modell bereitstellen ──────────────────────────────

    def _model_path(self) -> Path:
        return self.model_dir / MODEL_NAME

    def ensure_model(self) -> bool:
        """Lädt das Modell herunter, falls noch nicht vorhanden."""
        path = self._model_path()
        if path.exists() and path.stat().st_size > 1_000_000:
            return True
        try:
            self.model_dir.mkdir(parents=True, exist_ok=True)
            log.info("Lade Erkennungsmodell nach %s …", path)
            tmp = path.with_suffix(".part")
            urllib.request.urlretrieve(MODEL_URL, tmp)
            tmp.replace(path)
            log.info("Modell geladen (%.1f MB).", path.stat().st_size / 1e6)
            return True
        except Exception as exc:
            log.error("Modell konnte nicht geladen werden: %s", exc)
            return False

    def _load(self) -> bool:
        """Initialisiert die ONNX-Sitzung beim ersten Gebrauch."""
        if self._sess is not None:
            return True
        if not self.ensure_model():
            return False
        try:
            import numpy as np
            import cv2
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = max(1, (os.cpu_count() or 2) // 2)
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._sess = ort.InferenceSession(
                str(self._model_path()), opts, providers=["CPUExecutionProvider"]
            )
            self._iname = self._sess.get_inputs()[0].name
            self._np, self._cv2 = np, cv2
            log.info("Katzenerkennung bereit (%s).", MODEL_NAME)
            return True
        except Exception as exc:
            log.error("Erkennung nicht verfügbar: %s", exc)
            return False

    @property
    def available(self) -> bool:
        return self._load()

    # ── Inferenz ──────────────────────────────────────────

    def _letterbox(self, img):
        np, cv2 = self._np, self._cv2
        h, w = img.shape[:2]
        r = min(INPUT_SIZE / h, INPUT_SIZE / w)
        nh, nw = int(round(h * r)), int(round(w * r))
        canvas = np.full((INPUT_SIZE, INPUT_SIZE, 3), 114, dtype=np.uint8)
        top, left = (INPUT_SIZE - nh) // 2, (INPUT_SIZE - nw) // 2
        canvas[top:top + nh, left:left + nw] = cv2.resize(
            img, (nw, nh), interpolation=cv2.INTER_LINEAR
        )
        return canvas, r, left, top

    def detect_in_image(self, img_bgr, want_class: int = COCO_CAT) -> List[Tuple]:
        """Gibt [(confidence, x1, y1, x2, y2), …] für die gesuchte Klasse zurück."""
        if not self._load():
            return []
        np, cv2 = self._np, self._cv2

        canvas, r, dx, dy = self._letterbox(img_bgr)
        blob = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        out = self._sess.run(None, {self._iname: blob})[0]
        pred = out[0].T if out.shape[1] < out.shape[2] else out[0]

        scores = pred[:, 4 + want_class]
        keep = scores > self.confidence
        if not keep.any():
            return []

        boxes, scores = pred[keep, :4], scores[keep]
        cx, cy, bw, bh = boxes.T
        x1 = (cx - bw / 2 - dx) / r
        y1 = (cy - bh / 2 - dy) / r
        x2 = (cx + bw / 2 - dx) / r
        y2 = (cy + bh / 2 - dy) / r

        idx = cv2.dnn.NMSBoxes(
            np.stack([x1, y1, x2 - x1, y2 - y1], 1).tolist(),
            scores.tolist(), self.confidence, 0.45,
        )
        if len(idx) == 0:
            return []
        return [
            (float(scores[i]), int(x1[i]), int(y1[i]), int(x2[i]), int(y2[i]))
            for i in np.array(idx).flatten()
        ]

    def detect_tiled(self, img_bgr, want_class: int = COCO_CAT,
                     spalten: int = 3, zeilen: int = 2,
                     ueberlappung: float = 0.2) -> List[Tuple]:
        """
        Zerlegt das Bild in überlappende Felder und untersucht jedes einzeln,
        zusätzlich zum ganzen Bild.

        Grund: Für die Auswertung wird das Bild auf 640 Pixel gestaucht. Ein
        1280 Pixel breites Bild halbiert sich dabei, und ein kleines Tier
        verliert so viel Fläche, dass es nicht mehr erkannt wird. Gemessen an
        einem Objekt von 70 Pixel Höhe: 0,013 über das ganze Bild gegenüber
        0,588 über die Felder. Die Überlappung verhindert, dass ein Tier
        genau auf einer Feldgrenze zerschnitten wird.

        Kostet eine Auswertung je Feld, also das Siebenfache bei 3×2.
        """
        if not self._load():
            return []
        np, cv2 = self._np, self._cv2
        H, W = img_bgr.shape[:2]

        alle: List[Tuple] = list(self.detect_in_image(img_bgr, want_class))

        kw, kh = W // spalten, H // zeilen
        for iy in range(zeilen):
            for ix in range(spalten):
                x1 = max(0, int(ix * kw - kw * ueberlappung))
                x2 = min(W, int((ix + 1) * kw + kw * ueberlappung))
                y1 = max(0, int(iy * kh - kh * ueberlappung))
                y2 = min(H, int((iy + 1) * kh + kh * ueberlappung))
                feld = img_bgr[y1:y2, x1:x2]
                if feld.size == 0:
                    continue
                for conf, fx1, fy1, fx2, fy2 in self.detect_in_image(feld, want_class):
                    # Zurück in die Koordinaten des ganzen Bildes
                    alle.append((conf, fx1 + x1, fy1 + y1, fx2 + x1, fy2 + y1))

        if len(alle) <= 1:
            return alle

        # Gemeinsames NMS über alle Felder, sonst zählt ein Tier an einer
        # Feldgrenze doppelt.
        boxen = [[x1, y1, x2 - x1, y2 - y1] for _, x1, y1, x2, y2 in alle]
        werte = [c for c, *_ in alle]
        idx = cv2.dnn.NMSBoxes(boxen, werte, self.confidence, 0.45)
        if len(idx) == 0:
            return []
        return [alle[i] for i in np.array(idx).flatten()]

    def _suchen(self, frame, felder: str) -> List[Tuple]:
        """Sucht Katzen – über Felder, oder über das ganze Bild bei felder='aus'."""
        if not felder or felder.lower() in ("aus", "off", "0", "1x1"):
            return self.detect_in_image(frame)
        try:
            sp, _, ze = felder.lower().partition("x")
            return self.detect_tiled(frame, spalten=int(sp), zeilen=int(ze))
        except (ValueError, TypeError):
            log.warning("Feldaufteilung '%s' unbrauchbar, nehme 3x2", felder)
            return self.detect_tiled(frame)

    def analyze_video(self, video_bytes: bytes, frames: int = 5,
                      save_crops_to: Optional[Path] = None,
                      crop_prefix: str = "", felder: str = "3x2") -> Dict:
        """
        Untersucht einen Clip auf Katzen.

        Mehrere Frames über den Clip verteilt, weil die Aufnahme mit der
        Bewegung startet und das Tier im ersten Bild oft noch gar nicht
        oder nur am Rand zu sehen ist.

        Rückgabe: {"cats": <max. Anzahl in einem Frame>,
                   "confidence": <höchste>, "frames_with_cats": n}
        """
        if not self._load():
            return {"cats": 0, "confidence": 0.0, "frames_with_cats": 0,
                    "error": "Erkennung nicht verfügbar"}

        import tempfile
        cv2 = self._cv2
        result = {"cats": 0, "confidence": 0.0, "frames_with_cats": 0}

        tmp = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
                f.write(video_bytes)
                tmp = f.name

            cap = cv2.VideoCapture(tmp)
            if not cap.isOpened():
                result["error"] = "Clip nicht lesbar"
                return result

            # Sequenziell lesen statt Einzelbilder anzuspringen: Die Bildanzahl
            # ist bei manchen MP4s nicht abfragbar, und gezieltes Anspringen
            # schlägt je nach Codec fehl. Beides führte vorher dazu, dass gar
            # kein Bild geprüft wurde – das Ergebnis war stillschweigend "0".
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            step = max(1, total // (frames + 1)) if total > 0 else 8

            best_crop = None
            idx = 0
            checked = 0
            while checked < frames:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break                      # Ende des Clips
                if idx % step == 0 and idx > 0:
                    checked += 1
                    hits = self._suchen(frame, felder)
                    if hits:
                        result["frames_with_cats"] += 1
                        result["cats"] = max(result["cats"], len(hits))
                        top = max(hits, key=lambda h: h[0])
                        if top[0] > result["confidence"]:
                            result["confidence"] = round(top[0], 3)
                            if save_crops_to is not None:
                                _, x1, y1, x2, y2 = top
                                h, w = frame.shape[:2]
                                pad = 20
                                best_crop = frame[
                                    max(0, y1 - pad):min(h, y2 + pad),
                                    max(0, x1 - pad):min(w, x2 + pad),
                                ].copy()
                idx += 1
            cap.release()

            result["frames_checked"] = checked
            if checked == 0:
                result["error"] = "kein Bild lesbar"

            # Ausschnitt sichern – Trainingsmaterial für eine spätere
            # Unterscheidung der einzelnen Tiere.
            if best_crop is not None and best_crop.size > 0:
                try:
                    save_crops_to.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(
                        str(save_crops_to / f"{crop_prefix}.jpg"), best_crop,
                        [cv2.IMWRITE_JPEG_QUALITY, 90],
                    )
                except Exception as exc:
                    log.debug("Ausschnitt nicht gespeichert: %s", exc)

        except Exception as exc:
            log.warning("Clip-Analyse fehlgeschlagen: %s", exc)
            result["error"] = str(exc)
        finally:
            if tmp:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
        return result


# ──────────────────────────────────────────────
#  Domoticz-Meldung
# ──────────────────────────────────────────────

class DomoticzNotifier:
    """Meldet Katzensichtungen an Domoticz.

    Der Schalter wird nur eingeschaltet; zum automatischen Ausschalten
    eignet sich die Option 'Off Delay' am Gerät in Domoticz selbst.
    """

    def __init__(self, base_url: str = "", switch_idx: str = "",
                 text_idx: str = "", user: str = "", password: str = ""):
        self.base_url = (base_url or "").rstrip("/")
        self.switch_idx = switch_idx or ""
        self.text_idx = text_idx or ""
        self.auth = (user, password) if user else None

    @property
    def enabled(self) -> bool:
        return bool(self.base_url and (self.switch_idx or self.text_idx))

    async def _get(self, params: Dict[str, str]) -> bool:
        import urllib.parse
        url = f"{self.base_url}/json.htm?" + urllib.parse.urlencode(params)
        try:
            import aiohttp
            kw = {}
            if self.auth:
                kw["auth"] = aiohttp.BasicAuth(*self.auth)
            timeout = aiohttp.ClientTimeout(total=10)
            async with aiohttp.ClientSession(timeout=timeout, **kw) as s:
                async with s.get(url) as r:
                    if r.status != 200:
                        log.warning("Domoticz antwortete mit HTTP %s", r.status)
                        return False
                    return True
        except Exception as exc:
            log.warning("Domoticz nicht erreichbar: %s", exc)
            return False

    async def notify(self, count: int, camera: str, when: str) -> None:
        if not self.enabled:
            return
        if self.switch_idx:
            await self._get({
                "type": "command", "param": "switchlight",
                "idx": self.switch_idx, "switchcmd": "On",
            })
        if self.text_idx:
            label = "1 Katze" if count == 1 else f"{count} Katzen"
            await self._get({
                "type": "command", "param": "udevice",
                "idx": self.text_idx, "nvalue": "0",
                "svalue": f"{label} · {camera} · {when}",
            })
        log.info("Domoticz benachrichtigt: %d Katze(n) an '%s'", count, camera)


# ──────────────────────────────────────────────
#  Ergebnis-Speicher
# ──────────────────────────────────────────────

class DetectionStore:
    """Hält die Analyseergebnisse, damit kein Clip zweimal untersucht wird."""

    def __init__(self, path: Path, keep: int = 500):
        self.path = Path(path)
        self.keep = keep
        self._data: Dict[str, Dict] = {}
        self._load()

    def _load(self) -> None:
        if self.path.exists():
            try:
                self._data = json.loads(self.path.read_text(encoding="utf-8"))
            except Exception as exc:
                log.warning("Erkennungs-Speicher nicht lesbar: %s", exc)
                self._data = {}

    def _save(self) -> None:
        try:
            if len(self._data) > self.keep:
                for k in sorted(self._data)[:len(self._data) - self.keep]:
                    self._data.pop(k, None)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self._data, indent=1), encoding="utf-8")
        except Exception as exc:
            log.warning("Erkennungs-Speicher nicht schreibbar: %s", exc)

    def has(self, clip_id) -> bool:
        return str(clip_id) in self._data

    def get(self, clip_id) -> Optional[Dict]:
        return self._data.get(str(clip_id))

    def put(self, clip_id, result: Dict) -> None:
        self._data[str(clip_id)] = result
        self._save()

    def clear(self) -> None:
        """Alle Ergebnisse verwerfen – nach einer Änderung an der Erkennung."""
        self._data = {}
        self._save()
