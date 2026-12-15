"""
Katzenerkennung in Blink-Clips.

Nutzt ein YOLO-Modell im ONNX-Format über onnxruntime – gleiche Gewichte wie
Ultralytics, aber ohne PyTorch im Image (~120 MB statt ~3 GB).

Das Modell wird beim ersten Start nach DATA_DIR/models/ geladen und bleibt
dort über Neustarts erhalten.
"""

import asyncio
import json
import time
import re
import logging
import os
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

log = logging.getLogger(__name__)

# COCO-Klassen
COCO_CAT = 15
COCO_PERSON = 0


def sicher_schreiben(pfad: Path, inhalt: str) -> None:
    """
    Schreibt eine Datei vollständig oder gar nicht.

    Erst in eine Nebendatei, dann umbenennen – das Umbenennen ist auf
    allen gängigen Dateisystemen unteilbar. Wird der Container mitten im
    Schreiben gestoppt, etwa beim Einspielen einer neuen Fassung, bleibt
    sonst eine abgeschnittene Datei zurück, und beim nächsten Start sind
    alle Ergebnisse verloren.
    """
    pfad = Path(pfad)
    pfad.parent.mkdir(parents=True, exist_ok=True)
    neben = pfad.with_suffix(pfad.suffix + ".neu")
    neben.write_text(inhalt, encoding="utf-8")
    os.replace(neben, pfad)
COCO_DOG = 16
INPUT_SIZE = 640

MODEL_URL = (
    "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.onnx"
)
MODEL_NAME = "yolo11n.onnx"


class CatDetector:
    """Erkennt Katzen in einzelnen Bildern. Thread-sicher ist nur das Laden,
    die Inferenz selbst wird vom Aufrufer serialisiert."""

    def __init__(self, model_dir: Path, confidence: float = 0.35,
                 modell: str = "", eingabe: int = 0, eigene_klassen: int = 0):
        """
        modell: Dateiname eines eigenen, nachtrainierten Modells im
            Modellordner. Leer bedeutet das allgemeine Modell, das bei
            Bedarf heruntergeladen wird.
        eingabe: Kantenlänge der Modelleingabe. Ein eigenes Modell wird
            sinnvollerweise auf 960 statt 640 trainiert, weil die Tiere
            im Bild klein sind.
        eigene_klassen: Anzahl der Klassen eines eigenen Modells
            (0 weiße Katze, 1 graue Katze, 2 Mensch). Bei 0 gilt die
            COCO-Einteilung des allgemeinen Modells.
        """
        self.model_dir = Path(model_dir)
        self.confidence = confidence
        self.modell = modell.strip()
        self.eingabe = int(eingabe) if eingabe else INPUT_SIZE
        self.eigene_klassen = int(eigene_klassen)
        self._sess = None
        self._iname = None
        self._np = None
        self._cv2 = None

    @property
    def ist_eigenes(self) -> bool:
        return bool(self.modell)

    # ── Modell bereitstellen ──────────────────────────────

    def _model_path(self) -> Path:
        return self.model_dir / (self.modell or MODEL_NAME)

    def ensure_model(self) -> bool:
        """Lädt das Modell herunter, falls noch nicht vorhanden."""
        path = self._model_path()
        if path.exists() and path.stat().st_size > 1_000_000:
            return True
        if self.ist_eigenes:
            # Ein eigenes Modell gibt es nirgends zum Herunterladen.
            log.error("Eigenes Modell '%s' liegt nicht in %s. Entweder dorthin "
                      "legen oder CAT_MODELL leeren.", self.modell, self.model_dir)
            return False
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
        r = min(self.eingabe / h, self.eingabe / w)
        nh, nw = int(round(h * r)), int(round(w * r))
        canvas = np.full((self.eingabe, self.eingabe, 3), 114, dtype=np.uint8)
        top, left = (self.eingabe - nh) // 2, (self.eingabe - nw) // 2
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

    def detect_alle(self, img_bgr, klassen=None) -> Dict[int, List[Tuple]]:
        """
        Alle gesuchten Klassen in einem einzigen Durchlauf.

        Das Modell rechnet ohnehin sämtliche Klassen aus; sie einzeln
        abzufragen heißt, dieselbe Rechnung mehrfach anzustellen. Bei drei
        Klassen kostet das auf der CPU das Dreifache – bei knapp zwei
        Sekunden je Durchlauf fällt das sofort auf.
        """
        if not self._load():
            return {}
        np, cv2 = self._np, self._cv2
        klassen = list(klassen or [COCO_CAT])

        canvas, r, dx, dy = self._letterbox(img_bgr)
        blob = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        out = self._sess.run(None, {self._iname: blob})[0]
        pred = out[0].T if out.shape[1] < out.shape[2] else out[0]

        ergebnis: Dict[int, List[Tuple]] = {}
        for klasse in klassen:
            scores = pred[:, 4 + klasse]
            keep = scores > self.confidence
            if not keep.any():
                continue
            boxes, werte = pred[keep, :4], scores[keep]
            cx, cy, bw, bh = boxes.T
            x1 = (cx - bw / 2 - dx) / r
            y1 = (cy - bh / 2 - dy) / r
            x2 = (cx + bw / 2 - dx) / r
            y2 = (cy + bh / 2 - dy) / r
            idx = cv2.dnn.NMSBoxes(
                np.stack([x1, y1, x2 - x1, y2 - y1], 1).tolist(),
                werte.tolist(), self.confidence, 0.45,
            )
            if len(idx) == 0:
                continue
            ergebnis[klasse] = [
                (float(werte[i]), int(x1[i]), int(y1[i]), int(x2[i]), int(y2[i]))
                for i in np.array(idx).flatten()
            ]
        return ergebnis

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

    # Reichlich bemessen: Ein Eintrag kostet gut 200 Byte, und ein Clip,
    # der aus dem Speicher fällt, während er im Manifest noch steht, wird
    # erneut untersucht und erneut gemeldet.
    def __init__(self, path: Path, keep: int = 3000):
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

    def _kuerzen(self) -> None:
        """
        Den Speicher auf self.keep Einträge bringen.

        Entfernt wird nach Reihenfolge des Eintragens, nicht nach der
        Kennung: Blinks Clip-Kennungen sehen aus wie Zahlen, steigen aber
        nicht mit der Zeit an. Wer nach ihnen sortiert, wirft immer
        dieselben niedrigen Kennungen weg – auch die gerade erst
        geschriebene, die dann beim nächsten Durchlauf erneut untersucht
        wird, gespeichert wird, verworfen wird. Ein Clip kam so nie zur
        Ruhe und wurde bei jedem Durchlauf neu gemeldet.

        Von Hand gefällte Urteile bleiben in jedem Fall erhalten; die sind
        nicht wiederherstellbar.
        """
        zuviel = len(self._data) - self.keep
        if zuviel <= 0:
            return
        for kennung in list(self._data):
            if zuviel <= 0:
                break
            eintrag = self._data[kennung]
            if isinstance(eintrag, dict) and (eintrag.get("urteil")
                                              or eintrag.get("ins_training")):
                continue
            self._data.pop(kennung, None)
            zuviel -= 1

    def _save(self) -> None:
        try:
            self._kuerzen()
            sicher_schreiben(self.path, json.dumps(self._data, indent=1))
        except Exception as exc:
            log.warning("Erkennungs-Speicher nicht schreibbar: %s", exc)

    def has(self, clip_id) -> bool:
        return str(clip_id) in self._data

    def get(self, clip_id) -> Optional[Dict]:
        return self._data.get(str(clip_id))

    def put(self, clip_id, result: Dict) -> None:
        # Ein bereits gefälltes Urteil überlebt die Neuauswertung
        alt = self._data.get(str(clip_id)) or {}
        for feld in ("urteil", "ins_training"):
            if isinstance(alt, dict) and alt.get(feld) and feld not in result:
                result[feld] = alt[feld]
        # Neu schreiben heißt ans Ende: So trifft das Kürzen oben die
        # Einträge, die am längsten nicht mehr angefasst wurden.
        self._data.pop(str(clip_id), None)
        self._data[str(clip_id)] = result
        self._save()

    def clear(self) -> None:
        """
        Erkennungsergebnisse verwerfen, damit der Bestand neu untersucht
        wird – nach einer Änderung an der Erkennung.

        Eigene Urteile über Treffer bleiben erhalten: Die sind von Hand
        vergeben und wären beim nächsten Durchlauf nicht wiederherstellbar.
        """
        behalten = {}
        for kennung, eintrag in self._data.items():
            if isinstance(eintrag, dict) and eintrag.get("urteil"):
                behalten[kennung] = {"urteil": eintrag["urteil"]}
                if eintrag.get("ins_training"):
                    behalten[kennung]["ins_training"] = True
        self._data = behalten
        self._save()


# ──────────────────────────────────────────────
#  Bewegungsbasierte Erkennung
# ──────────────────────────────────────────────

class MotionDetector:
    """
    Findet Tiere darüber, was sich im Clip bewegt, statt danach, wonach es
    aussieht.

    Hintergrund: Ein auf Alltagsfotos trainiertes Netz erkennt eine Katze
    aus vier Metern Höhe, im Fischauge und nachts im Infrarotbild nicht –
    gemessen an acht echten Aufnahmen blieb es unter 0,2, nachts bei null.
    Die Kamera zeichnet ohnehin nur bei Bewegung auf, und innerhalb eines
    Clips ist alles unverändert außer dem, was sich bewegt. Das lässt sich
    zuverlässig finden, unabhängig von Perspektive und Tageszeit.

    Unterschieden wird dann über die Größe: Ein Mensch auf der Terrasse ist
    im Bild mehrere hundert Pixel hoch, eine Katze wenige Dutzend.
    """

    def __init__(self, min_flaeche: int = 250, max_flaeche: int = 20000,
                 max_hoehe: int = 170, min_bodenanteil: float = 0.25,
                 min_frames: int = 3, schwelle: int = 25,
                 min_strecke: int = 45, min_fuellung: float = 0.40,
                 max_unruhe: float = 0.12, min_regung: float = 5.0,
                 max_buntanteil: float = 0.75, farbe_je_punkt: bool = False,
                 zonen: Optional[List[Tuple[int, int, int, int]]] = None):
        # Darf klein bleiben, weil der Farbfilter unten das Gras abfängt:
        # Eine laufende Katze zerfällt in der Maske in Teile, die einzeln
        # unter einer hohen Schwelle verschwinden würden.
        self.min_flaeche = min_flaeche
        self.max_flaeche = max_flaeche        # darüber: Mensch
        self.max_hoehe = max_hoehe            # darüber: Mensch
        # Nur der untere Bildteil ist Terrasse; darüber liegen Rasen,
        # Sträucher und Gras, die bei Wind ständig auslösen. Der Wert gibt
        # an, ab welchem Anteil der Bildhöhe gesucht wird, und hängt vom
        # Blickwinkel der jeweiligen Kamera ab.
        self.min_bodenanteil = min_bodenanteil
        self.min_frames = min_frames          # in so vielen Bildern gesehen
        self.schwelle = schwelle              # Helligkeitsunterschied
        # Ein Tier legt Strecke zurück, wehendes Gras schwingt hin und her
        # und kehrt an seinen Platz zurück. Ohne dieses Maß wird jeder
        # Grasbusch im Wind gemeldet.
        self.min_strecke = min_strecke
        # Ein Tier ist eine zusammenhängende Masse, Zweige sind spillerig.
        self.min_fuellung = min_fuellung
        # Bei Regen, Schneefall, Lichtwechsel oder wackelnder Kamera ist das
        # ganze Bild in Bewegung, nicht nur ein Fleck. Solche Bilder taugen
        # nicht zur Aussage und werden übersprungen.
        self.max_unruhe = max_unruhe
        # Beide Katzen sind unbunt – grau, weiß, schwarz –, das Ziergras
        # dagegen kräftig orange bis grün. Gemessen an echten Aufnahmen:
        # Gras 0,77 bis 0,99 farbige Bildpunkte, Katzen 0,03 bis 0,28.
        # Das trennt die häufigste Fehlerquelle ohne feste Maske und hält
        # über den Jahresverlauf, weil welkes Gras ebenso farbig ist wie
        # grünes. Bei Nacht ist das Bild durchgehend unbunt, dann greift
        # das Merkmal nicht und wird übersprungen.
        self.max_buntanteil = max_buntanteil
        # Farbprüfung je Bildpunkt statt je Fund: naheliegend, aber über
        # zwölf beschriftete Clips in jeder geprüften Kombination schlechter
        # (8 von 12 gegenüber 10 von 12). Sie trennt zwar Katze und Gras, wo
        # beide zusammenwachsen, zerschneidet aber öfter die Katze selbst.
        # Bleibt abschaltbar erhalten, standardmäßig aus.
        self.farbe_je_punkt = farbe_je_punkt
        # Ein Gegenstand, der seit dem letzten Referenzbild verrückt wurde
        # – ein Stuhl, ein Blumentopf –, weicht davon ab, ohne sich im Clip
        # zu rühren. Ein Tier bewegt wenigstens Kopf oder Schwanz. Gemessen:
        # Stuhl 1,97, Katze 12,60.
        self.min_regung = min_regung
        # Bereiche, in denen nicht gesucht wird: Ziergras, Sträucher, eine
        # Straße am Bildrand. Eine waagerechte Grenze reicht dafür nicht –
        # bei der rechten Kamera steht das Gras rechts, bei der linken oben.
        # Rechtecke in Bildkoordinaten (x1, y1, x2, y2).
        self.zonen = list(zonen or [])

    def analyze_video(self, video_bytes: bytes, max_frames: int = 40,
                      save_crops_to: Optional[Path] = None,
                      crop_prefix: str = "",
                      personen_pruefer: Optional["CatDetector"] = None,
                      personen_schwelle: float = 0.30,
                      personen_min_hoehe: int = 110,
                      referenz: Optional["np.ndarray"] = None,
                      bilder_fertig: Optional[List] = None) -> Dict:
        """
        Untersucht einen Clip auf bewegte Tiere.

        personen_pruefer: Objekterkennung, die Menschen ausschließt. Nötig,
        weil eine Person in der Bewegungsmaske häufig nur teilweise
        erscheint – bei Tag, weil sich bei langsamer Bewegung nur die Ränder
        abheben, nachts, weil im Infrarotbild bloß helle Kleidung hervortritt.
        Übrig bleibt dann ein katzengroßes Stück. Gemessen an echten Clips
        erkennt das Modell Personen mit 0,41 bis 0,93, während Katzen nie
        über 0,2 kamen – als Ausschluss taugt es also, auch wenn es Katzen
        nicht findet. Funde, die auf einer erkannten Person liegen, fallen
        weg; andere bleiben, damit eine Katze neben einem Menschen zählt.
        """
        try:
            import cv2
            import numpy as np
        except ImportError:
            return {"cats": 0, "confidence": 0.0, "frames_with_cats": 0,
                    "error": "OpenCV fehlt"}

        import tempfile
        ergebnis = {"cats": 0, "confidence": 0.0, "frames_with_cats": 0,
                    "frames_checked": 0, "verfahren": "bewegung"}
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
                f.write(video_bytes)
                tmp = f.name

            if bilder_fertig is not None:
                # Schon eingelesen – ein Clip muss nicht zweimal dekodiert
                # werden, nur weil zwei Verfahren ihn ansehen.
                bilder = list(bilder_fertig)[:max_frames]
            else:
                cap = cv2.VideoCapture(tmp)
                bilder = []
                while len(bilder) < max_frames:
                    ok, fr = cap.read()
                    if not ok or fr is None:
                        break
                    bilder.append(fr)
                cap.release()

            if len(bilder) < 3:
                ergebnis["error"] = f"nur {len(bilder)} Bilder im Clip"
                return ergebnis
            ergebnis["frames_checked"] = len(bilder)

            H, W = bilder[0].shape[:2]
            grau = [cv2.cvtColor(b, cv2.COLOR_BGR2GRAY) for b in bilder]
            # Der Median über alle Bilder ist die ruhende Szene: Was sich
            # bewegt, ist in der Mehrzahl der Bilder nicht an dieser Stelle.
            ruhe = np.median(np.stack(grau), axis=0).astype(np.uint8)
            # Ein Tier, das den ganzen Clip über still sitzt, steckt in
            # diesem Median mit drin und hebt sich dann von ihm nicht ab –
            # ausgerechnet der Fall einer Katze, die vor der Tür wartet.
            # Ein über viele Clips gelerntes Bild der leeren Szene zeigt sie.


            kern = np.ones((3, 3), np.uint8)
            funde: List[Tuple] = []
            unruhig = 0

            # Farbige Bildpunkte vorab aus der Betrachtung nehmen. Läuft eine
            # Katze dicht am Ziergras entlang, das im Wind mitwackelt, wächst
            # beides sonst zu einem einzigen Fund zusammen, der dann als
            # „bunt“ verworfen wird – und mit ihm die Katze. Auf Punktebene
            # trennen sie sich von selbst.
            ist_farbbild = False
            try:
                probe = cv2.cvtColor(bilder[len(bilder) // 2], cv2.COLOR_BGR2HSV)
                ist_farbbild = float(probe[:, :, 1].mean()) > 25
            except Exception as exc:
                log.debug("Farbprüfung fehlgeschlagen: %s", exc)
            for i, (g, bgr) in enumerate(zip(grau, bilder)):
                roh = cv2.absdiff(g, ruhe)
                if referenz is not None and referenz.shape == g.shape:
                    # Gegen das gelernte Bild der leeren Szene zusätzlich
                    # prüfen, sonst bleibt ein still sitzendes Tier unsichtbar.
                    # Strenger gewichtet, weil die Referenz älter ist und
                    # Lichtwechsel sie unschärfer macht.
                    gegen_referenz = cv2.absdiff(g, referenz)
                    gegen_referenz[gegen_referenz < self.schwelle * 1.6] = 0
                    roh = np.maximum(roh, gegen_referenz)
                diff = cv2.GaussianBlur(roh, (5, 5), 0)
                _, maske = cv2.threshold(diff, self.schwelle, 255, cv2.THRESH_BINARY)
                maske = cv2.morphologyEx(maske, cv2.MORPH_OPEN, kern, iterations=1)
                if ist_farbbild and self.farbe_je_punkt:
                    # Aus dem aktuellen Bild, nicht aus einem Mittel: Läuft
                    # die Katze vor dem Gras, verdeckt sie es, und die Stelle
                    # ist in diesem Augenblick unbunt – ein Mittelwert würde
                    # sie samt Katze ausblenden.
                    satt = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[:, :, 1]
                    maske = cv2.bitwise_and(
                        maske, (satt <= 70).astype(np.uint8) * 255)
                unruhe = float(maske.mean()) / 255.0
                if unruhe > self.max_unruhe:
                    unruhig += 1
                    continue
                maske = cv2.dilate(maske, np.ones((7, 7), np.uint8), iterations=2)
                konturen, _ = cv2.findContours(
                    maske, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for k in konturen:
                    x, y, w, h = cv2.boundingRect(k)
                    flaeche = w * h
                    if cv2.contourArea(k) / max(1, flaeche) < self.min_fuellung:
                        continue                  # zerfranst: Zweige, Gras
                    if not (self.min_flaeche <= flaeche <= self.max_flaeche):
                        continue
                    if h > self.max_hoehe:            # zu hoch: Mensch
                        continue
                    if (y + h) < H * self.min_bodenanteil:   # zu weit oben
                        continue
                    mitte_x, mitte_y = x + w / 2, y + h / 2
                    if any(zx1 <= mitte_x <= zx2 and zy1 <= mitte_y <= zy2
                           for zx1, zy1, zx2, zy2 in self.zonen):
                        continue                  # in einer Ausschlusszone
                    seitenverhaeltnis = w / max(1, h)
                    if not (0.4 <= seitenverhaeltnis <= 4.0):
                        continue
                    # Deckungsgrad: Wie viel des Rahmens ist wirklich bewegt?
                    anteil = float(maske[y:y + h, x:x + w].mean()) / 255.0
                    if anteil < 0.25:
                        continue
                    funde.append((i, x, y, w, h, flaeche, anteil))

            if unruhig:
                ergebnis["unruhige_bilder"] = unruhig
            if unruhig > len(bilder) * 0.6:
                # Fast durchgehend unruhig: keine verlässliche Aussage.
                ergebnis["error"] = (f"Bild zu unruhig ({unruhig} von "
                                     f"{len(bilder)}) – Regen, Schnee oder "
                                     f"Lichtwechsel")
                return ergebnis
            if not funde:
                return ergebnis

            # Nur was in mehreren Bildern an ähnlicher Stelle auftaucht, ist
            # ein Tier; einzelne Ausschläge sind Regen, Schatten oder Rauschen.
            gruppen: List[List[Tuple]] = []
            for f in sorted(funde, key=lambda t: t[0]):
                _, x, y, w, h, _, _ = f
                mx, my = x + w / 2, y + h / 2
                passend = None
                for g in gruppen:
                    # Gegen jedes Mitglied prüfen: Bei schneller Bewegung
                    # reißt die Kette sonst und ein Tier zählt doppelt.
                    for _, gx, gy, gw, gh, _, _ in g:
                        if (abs(mx - (gx + gw / 2)) < 260
                                and abs(my - (gy + gh / 2)) < 190):
                            passend = g
                            break
                    if passend is not None:
                        break
                if passend is None:
                    gruppen.append([f])
                else:
                    passend.append(f)

            def _am_stueck(g) -> int:
                """
                Längste Folge aufeinanderfolgender Bilder, in denen die
                Gruppe vorkommt (ein ausgelassenes Bild ist erlaubt).

                Ein Tier ist durchgehend zu sehen. Regen und Rauschen
                erzeugen Flecken, die zufällig mehrfach in dieselbe Gegend
                fallen, aber nicht in einer Folge.
                """
                nummern = sorted({e[0] for e in g})
                lang = beste_lang = 1
                for a, b in zip(nummern, nummern[1:]):
                    if b - a <= 2:
                        lang += 1
                        beste_lang = max(beste_lang, lang)
                    else:
                        lang = 1
                return beste_lang

            def _strecke(g) -> float:
                """Luftlinie zwischen der ersten und der letzten Position."""
                nach_zeit = sorted(g, key=lambda t: t[0])
                _, x1, y1, w1, h1, _, _ = nach_zeit[0]
                _, x2, y2, w2, h2, _, _ = nach_zeit[-1]
                return float(np.hypot((x2 + w2 / 2) - (x1 + w1 / 2),
                                      (y2 + h2 / 2) - (y1 + h1 / 2)))

            echte = [g for g in gruppen
                     if len({e[0] for e in g}) >= self.min_frames
                     and _am_stueck(g) >= self.min_frames
                     and _strecke(g) >= self.min_strecke]
            if not echte:
                return ergebnis

            # Zusätzliche Prüfung auf Fensterebene: fängt Funde ab, die
            # überwiegend aus Bewuchs bestehen.
            if ist_farbbild and self.max_buntanteil < 1.0:
                def _buntanteil(g) -> float:
                    _, x, y, w, h, _, _ = max(g, key=lambda t: t[5])
                    teil = cv2.cvtColor(bilder[max(g, key=lambda t: t[5])[0]]
                                        [y:y + h, x:x + w], cv2.COLOR_BGR2HSV)
                    return float((teil[:, :, 1] > 70).mean())

                bunt_raus = []
                for g in echte:
                    try:
                        if _buntanteil(g) <= self.max_buntanteil:
                            bunt_raus.append(g)
                    except Exception:
                        bunt_raus.append(g)
                if len(bunt_raus) != len(echte):
                    ergebnis["bunt_verworfen"] = len(echte) - len(bunt_raus)
                echte = bunt_raus
                if not echte:
                    return ergebnis

            # Unbelebtes aussortieren: Was sich im Ausschnitt über den
            # Clip nicht verändert, ist kein Tier.
            def _regung(g) -> float:
                _, x, y, w, h, _, _ = max(g, key=lambda t: t[5])
                teil = np.stack([b[y:y + h, x:x + w].astype(np.float32)
                                 for b in grau])
                return float(teil.std(axis=0).mean())

            lebendig = []
            for g in echte:
                try:
                    if _regung(g) >= self.min_regung:
                        lebendig.append(g)
                except Exception:
                    lebendig.append(g)      # im Zweifel behalten
            if len(lebendig) != len(echte):
                ergebnis["unbelebt_verworfen"] = len(echte) - len(lebendig)
            echte = lebendig
            if not echte:
                return ergebnis

            # Menschen ausschließen, bevor gezählt wird
            if personen_pruefer is not None and echte:
                alt = personen_pruefer.confidence
                personen_pruefer.confidence = personen_schwelle
                kaesten: List[Tuple[int, int, int, int]] = []
                try:
                    schritt = max(1, len(bilder) // 6)
                    for b in bilder[::schritt]:
                        for _, px1, py1, px2, py2 in personen_pruefer.detect_tiled(
                                b, want_class=COCO_PERSON):
                            # Nur ausgewachsene Funde: Gemessen sind echte
                            # Personen auf der Terrasse 258 bis 381 Pixel
                            # hoch, Fehlalarme dagegen rund 30 – ohne diese
                            # Grenze würde ein Fehlalarm eine echte Katze
                            # unterdrücken.
                            if (py2 - py1) >= personen_min_hoehe:
                                kaesten.append((px1, py1, px2, py2))
                except Exception as exc:
                    log.warning("Personenprüfung fehlgeschlagen: %s", exc)
                finally:
                    personen_pruefer.confidence = alt

                if kaesten:
                    ergebnis["personen"] = len(kaesten)

                    def _auf_person(g) -> bool:
                        # Etwas Rand, weil der Bewegungsfund meist nur ein
                        # Teil der Person ist und neben oder unter ihr liegt –
                        # aber nicht zu viel, sonst fällt eine Katze mit weg,
                        # die in der Nähe eines Menschen läuft.
                        rand = 50
                        for _, x, y, w, h, _, _ in g:
                            mx, my = x + w / 2, y + h / 2
                            for px1, py1, px2, py2 in kaesten:
                                if (px1 - rand <= mx <= px2 + rand
                                        and py1 - rand <= my <= py2 + rand):
                                    return True
                        return False

                    vorher = len(echte)
                    echte = [g for g in echte if not _auf_person(g)]
                    if vorher != len(echte):
                        ergebnis["als_mensch_verworfen"] = vorher - len(echte)
                    if not echte:
                        return ergebnis

            ergebnis["cats"] = len(echte)
            ergebnis["frames_with_cats"] = len({e[0] for g in echte for e in g})
            # Als Maß dient, wie klar und wie oft die Bewegung war.
            beste = max(echte, key=lambda g: len(g))
            sicht = min(1.0, len({e[0] for e in beste}) / max(3, len(bilder) * 0.25))
            ergebnis["confidence"] = round(0.3 + 0.6 * sicht, 3)
            ergebnis["stellen"] = [
                {"bild": e[0], "x": e[1], "y": e[2], "b": e[3], "h": e[4]}
                for g in echte for e in (max(g, key=lambda t: t[5]),)
            ]

            if save_crops_to is not None:
                _, x, y, w, h, _, _ = max(beste, key=lambda t: t[5])
                nr = max(beste, key=lambda t: t[5])[0]
                rand = 25
                aus = bilder[nr][max(0, y - rand):min(H, y + h + rand),
                                 max(0, x - rand):min(W, x + w + rand)]
                if aus.size:
                    try:
                        save_crops_to.mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(str(save_crops_to / f"{crop_prefix}.jpg"), aus,
                                    [cv2.IMWRITE_JPEG_QUALITY, 92])
                    except Exception as exc:
                        log.debug("Ausschnitt nicht gespeichert: %s", exc)

        except Exception as exc:
            log.warning("Bewegungsanalyse fehlgeschlagen: %s", exc)
            ergebnis["error"] = str(exc)
        finally:
            if tmp:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
        return ergebnis


class SzenenSpeicher:
    """
    Pflegt je Kamera ein Bild der leeren Szene und die Ausschlusszonen.

    Das Referenzbild entsteht aus dem Median vieler Clips: Was in der
    Mehrzahl der Aufnahmen an derselben Stelle steht, gehört zur Szene.
    Ein Tier taucht nur vereinzelt auf und fällt dabei heraus. Dadurch
    wird auch ein Tier gefunden, das während eines ganzen Clips still
    sitzt – aus dem Clip allein ließe es sich nicht herauslösen.
    """

    def __init__(self, ordner: Path, max_bilder: int = 12):
        self.ordner = Path(ordner)
        self.max_bilder = max_bilder
        self.ordner.mkdir(parents=True, exist_ok=True)
        self._zonen_datei = self.ordner / "zonen.json"

    @staticmethod
    def _schluessel(kamera: str) -> str:
        return re.sub(r"\W+", "_", kamera or "kamera")

    # ---- Ausschlusszonen -------------------------------------------------
    def zonen(self, kamera: str) -> List[Tuple[int, int, int, int]]:
        try:
            if self._zonen_datei.exists():
                daten = json.loads(self._zonen_datei.read_text(encoding="utf-8"))
                return [tuple(z) for z in daten.get(kamera, [])]
        except Exception as exc:
            log.warning("Zonen nicht lesbar: %s", exc)
        return []

    def alle_zonen(self) -> Dict:
        try:
            if self._zonen_datei.exists():
                return json.loads(self._zonen_datei.read_text(encoding="utf-8"))
        except Exception as exc:
            log.warning("Zonen nicht lesbar: %s", exc)
        return {}

    def zonen_setzen(self, kamera: str, zonen: List[List[int]]) -> None:
        daten = self.alle_zonen()
        daten[kamera] = [list(map(int, z)) for z in zonen]
        sicher_schreiben(self._zonen_datei, json.dumps(daten, indent=1))
        log.info("Zonen für '%s' gespeichert: %s", kamera, daten[kamera])

    # ---- Referenzbild ----------------------------------------------------
    def _referenz_datei(self, kamera: str) -> Path:
        return self.ordner / f"ref_{self._schluessel(kamera)}.png"

    def referenz(self, kamera: str):
        try:
            import cv2
            p = self._referenz_datei(kamera)
            if p.exists():
                return cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        except Exception as exc:
            log.debug("Referenzbild nicht lesbar: %s", exc)
        return None

    def beitragen(self, kamera: str, graubild) -> None:
        """
        Nimmt ein Einzelbild in den Vorrat auf und bildet das Referenzbild neu.

        Es wird der Median über die zuletzt gesammelten Bilder gebildet, nicht
        der Mittelwert: Ein einzelnes Bild mit Tier verschiebt den Median nicht.

        Beitragen dürfen nur Clips, in denen nichts gefunden wurde – sonst
        wandert ein still sitzendes Tier in die Referenz und wird anschließend
        in anderen Clips an seiner alten Stelle gemeldet. Genau das trat im
        Test auf und ließ eine Auswertung richtig aussehen, die den falschen
        Fleck gefunden hatte.
        """
        try:
            import cv2
            import numpy as np
            vorrat = self.ordner / f"roh_{self._schluessel(kamera)}"
            vorrat.mkdir(parents=True, exist_ok=True)
            # Eindeutiger Name: Mehrere Bilder treffen in derselben
            # Sekunde ein und würden sich sonst überschreiben.
            name = f"{time.time():.6f}".replace(".", "_")
            cv2.imwrite(str(vorrat / f"{name}.png"), graubild)
            vorhandene = sorted(vorrat.glob("*.png"))
            while len(vorhandene) > self.max_bilder:
                vorhandene.pop(0).unlink(missing_ok=True)

            bilder = []
            for p in sorted(vorrat.glob("*.png"))[-self.max_bilder:]:
                b = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                if b is not None and (not bilder or b.shape == bilder[0].shape):
                    bilder.append(b)
            if len(bilder) >= 5:
                ref = np.median(np.stack(bilder), axis=0).astype(np.uint8)
                cv2.imwrite(str(self._referenz_datei(kamera)), ref)
        except Exception as exc:
            log.debug("Referenzbild nicht aktualisiert: %s", exc)
