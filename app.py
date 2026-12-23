"""
Blink Outdoor 4 – Web-Dashboard
Startet einen lokalen Webserver mit Videoübersicht und Stream/Download.

Installation:
    pip install -r requirements.txt

Start:
    python app.py
Dann im Browser öffnen: http://localhost:9999
"""

import asyncio
import json
import logging
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional, List, Dict

import uvicorn
from aiohttp import ClientSession
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import (HTMLResponse, StreamingResponse, JSONResponse,
                               RedirectResponse, Response, FileResponse)
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from blinkpy.blinkpy import Blink, BlinkTwoFARequiredError
from blinkpy.auth import Auth, UnauthorizedError, TokenRefreshFailed, LoginError

# ──────────────────────────────────────────────
#  Pfade & Logging
# ──────────────────────────────────────────────
BASE_DIR  = Path(__file__).parent
DATA_DIR  = Path(os.environ.get("DATA_DIR", BASE_DIR))  # überschreibbar per Env-Var

CREDENTIALS_FILE = DATA_DIR / "blink_credentials.json"
TEMPLATES_DIR    = BASE_DIR          # HTML-Dateien liegen direkt neben app.py
STATIC_DIR       = BASE_DIR / "static"
CACHE_DIR        = DATA_DIR / "video_cache"
LOG_FILE         = DATA_DIR / "blink_webapp.log"
THUMB_CACHE_DIR_DEFAULT = DATA_DIR / "thumb_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
THUMB_CACHE_DIR_DEFAULT.mkdir(parents=True, exist_ok=True)

# ──────────────────────────────────────────────
#  Konfiguration
# ──────────────────────────────────────────────
PORT = 9999   # Web-Server Port – hier ändern falls gewünscht

# Zeitzone für die Anzeige der Aufnahmezeiten.
# Blink liefert alle Zeitstempel in UTC; ohne Umrechnung würde die Anzeige
# um den UTC-Versatz abweichen (in Mitteleuropa 1–2 Stunden).
# Quelle: Umgebungsvariable TZ (z.B. "Europe/Berlin"), sonst Systemzeit.
_tz_name = os.environ.get("TZ", "").strip()
DISPLAY_TZ = None  # None = lokale Zeit des Systems
if _tz_name:
    try:
        from zoneinfo import ZoneInfo
        DISPLAY_TZ = ZoneInfo(_tz_name)
    except Exception:
        pass  # Unbekannte Zone oder fehlende tzdata -> Systemzeit verwenden


def _fmt_local(dt: datetime) -> str:
    """Rechnet einen (UTC-)Zeitstempel in die Anzeige-Zeitzone um und formatiert ihn."""
    try:
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(DISPLAY_TZ).strftime("%d.%m.%Y  %H:%M:%S")
    except Exception:
        return dt.strftime("%d.%m.%Y  %H:%M:%S")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)

# ──────────────────────────────────────────────
#  Globaler Blink-State
# ──────────────────────────────────────────────
_blink: Optional[Blink] = None
_session: Optional[ClientSession] = None
_pending_2fa: bool          = False
_session_was_invalidated: bool = False  # True, wenn die Session wegen Ablauf verworfen wurde
_video_cache: List[Dict]    = []
_last_refresh: Optional[datetime] = None
_thumb_cache: Dict[str, bytes] = {}   # camera_name -> JPEG bytes
# ──────────────────────────────────────────────
#  Zentrale Poll-Konfiguration
# ──────────────────────────────────────────────
# Einheitliches Intervall für Clip-Sync, Arm-/Motion-Status (Back- & Frontend).
# Kürzer heißt: Eine Katze wird früher bemerkt, aber das Sync Module wird
# häufiger abgefragt. Unter 15 Sekunden wird nicht gegangen.
POLL_INTERVAL_SECONDS = max(15, int(os.environ.get("POLL_INTERVAL_SECONDS", "60")))
CACHE_TTL_SECONDS = POLL_INTERVAL_SECONDS  # Video-Cache-TTL an Poll-Intervall angeglichen

# Takt, in dem sich die Seite im Browser neu holt. Bewusst getrennt vom
# Poll oben: Die Erkennung soll früh von einem neuen Clip erfahren, die
# Anzeige muss deshalb nicht häufiger zappeln.
ANZEIGE_INTERVAL_SECONDS = max(10, int(os.environ.get(
    "ANZEIGE_INTERVAL_SECONDS", "60")))
THUMB_CACHE_SECONDS = 300  # Auffrisch-Intervall für das gespeicherte Fallback-Thumbnail
THUMB_CACHE_DIR = THUMB_CACHE_DIR_DEFAULT

# ──────────────────────────────────────────────
#  Katzenerkennung (optional)
# ──────────────────────────────────────────────
# Untersucht neue Clips darauf, ob Katzen zu sehen sind, und meldet das
# an Domoticz. Abschaltbar über CAT_DETECTION=0.
CAT_DETECTION      = os.environ.get("CAT_DETECTION", "1").strip() not in ("0", "false", "no")
CAT_CONFIDENCE     = float(os.environ.get("CAT_CONFIDENCE", "0.35"))
CAT_FRAMES         = int(os.environ.get("CAT_FRAMES", "5"))
# Bildzerlegung: Ein kleines Tier geht beim Stauchen auf 640 Pixel unter.
# "3x2" untersucht sechs überlappende Felder zusätzlich zum ganzen Bild,
# "aus" nur das ganze Bild (schneller, erkennt aber nur große Tiere).
CAT_TILES          = os.environ.get("CAT_TILES", "3x2")
# Verfahren: "bewegung" wertet aus, was sich im Clip bewegt – das einzige,
# das bei dieser Kameraperspektive und nachts im Infrarotbild verlässlich
# arbeitet. "modell" nutzt die Objekterkennung (erkennt kleine Tiere aus
# dieser Höhe kaum), "beides" meldet, wenn eines von beiden anschlägt.
CAT_METHOD         = os.environ.get("CAT_METHOD", "bewegung").lower()
# Eigenes, auf den eigenen Aufnahmen nachtrainiertes Modell. Liegt eines
# vor, erübrigen sich die Filter für Gras, Möbel und Menschen: Es kennt
# die Perspektive, beide Katzen und die Nachtaufnahmen.
CAT_MODELL         = os.environ.get("CAT_MODELL", "").strip()
CAT_MODELL_GROESSE = int(os.environ.get("CAT_MODELL_GROESSE", "960"))
# Jede Katzenart höchstens einmal je Clip. Zwei Tiere derselben Art kann
# es im Haushalt nicht geben – eine weiße und eine graue –, zwei Rahmen
# derselben Art sind also dasselbe Tier, doppelt erfasst. Auf 0 stellen,
# falls fremde Katzen mitgezählt werden sollen.
CAT_EINE_JE_ART = os.environ.get("CAT_EINE_JE_ART", "1") not in ("0","false","no")
# Namen der beiden Katzen für Anzeige und Meldungen. Das Modell kennt sie
# als Klasse 0 und 1; wie sie heißen, ist reine Darstellung.
KATZE_HELL  = os.environ.get("KATZE_HELL", "weiße Katze").strip() or "weiße Katze"
KATZE_DUNKEL = os.environ.get("KATZE_DUNKEL", "graue Katze").strip() or "graue Katze"
KLASSEN_NAMEN = {0: KATZE_HELL, 1: KATZE_DUNKEL, 2: "Mensch"}
# Grenzwerte der Bewegungsauswertung, je nach Kamerahöhe anzupassen
MOT_MIN_FLAECHE    = int(os.environ.get("MOT_MIN_FLAECHE", "250"))
MOT_MAX_FLAECHE    = int(os.environ.get("MOT_MAX_FLAECHE", "20000"))
MOT_MAX_HOEHE      = int(os.environ.get("MOT_MAX_HOEHE", "170"))
MOT_MIN_STRECKE    = int(os.environ.get("MOT_MIN_STRECKE", "45"))
MOT_SCHWELLE       = int(os.environ.get("MOT_SCHWELLE", "25"))
MOT_MIN_BODEN      = float(os.environ.get("MOT_MIN_BODEN", "0.25"))
# Menschen ausschließen: Eine Person erscheint in der Bewegungsmaske oft nur
# teilweise und bleibt dann katzengroß übrig. Die Objekterkennung findet
# Personen zuverlässig (an echten Clips 0,41 bis 0,93) und sortiert sie aus.
# Kostet rund fünf Sekunden je Clip, läuft nur bei einem Verdacht.
MOT_PERSONENFILTER = os.environ.get("MOT_PERSONENFILTER", "1") not in ("0","false","no")
# Lokales Vision-Modell, das die Trainingsdaten vorbeschriftet. Läuft nur
# für diesen einen Durchlauf, nicht im Dauerbetrieb.
VLM_URL    = os.environ.get("VLM_URL", "http://192.168.100.128:11434")
VLM_MODELL = os.environ.get("VLM_MODELL",
                            "unsloth/gemma-4-26B-A4B-it-GGUF:MXFP4_MOE")
CAT_SAVE_CROPS     = os.environ.get("CAT_SAVE_CROPS", "1").strip() not in ("0", "false", "no")
CAT_CAMERAS        = [c.strip() for c in os.environ.get("CAT_CAMERAS", "").split(",") if c.strip()]
# Rückfalltakt der Analyse-Schleife. Im Regelfall weckt der Video-Poll sie
# direkt, sobald er neue Clips gefunden hat; dieser Wert greift nur, wenn
# dabei nichts anfiel.
CAT_INTERVAL_SECONDS = int(os.environ.get("CAT_INTERVAL_SECONDS", "30"))
# Clips je Durchlauf – begrenzt die Last auf dem Sync Module
CAT_BATCH_SIZE       = int(os.environ.get("CAT_BATCH_SIZE", "10"))
# Nur Sichtungen aus diesem Zeitfenster an Domoticz melden. Verhindert eine
# Meldungsflut, wenn beim ersten Start der Altbestand nachgeholt wird.
CAT_NOTIFY_MAX_AGE_MIN = int(os.environ.get("CAT_NOTIFY_MAX_AGE_MIN", "15"))

# ── Meldung aufs Telefon ──────────────────────────────────────────
# Weg: telegram | ntfy | waha | threema | aus
MELDE_WEG      = os.environ.get("MELDE_WEG", "").strip().lower()
# Sperrzeit je Katze: Ein Besuch löst mehrere Clips an beiden Kameras aus.
MELDE_SPERRE_MIN = int(os.environ.get("MELDE_SPERRE_MIN", "10"))
MELDE_MIT_BILD   = os.environ.get("MELDE_MIT_BILD", "1") not in ("0","false","no")

DOMOTICZ_URL       = os.environ.get("DOMOTICZ_URL", "").strip()
DOMOTICZ_CAT_IDX   = os.environ.get("DOMOTICZ_CAT_IDX", "").strip()
DOMOTICZ_TEXT_IDX  = os.environ.get("DOMOTICZ_TEXT_IDX", "").strip()
DOMOTICZ_USER      = os.environ.get("DOMOTICZ_USER", "").strip()
DOMOTICZ_PASSWORD  = os.environ.get("DOMOTICZ_PASSWORD", "").strip()

MODELS_DIR = DATA_DIR / "models"
CROPS_DIR  = DATA_DIR / "cat_crops"

_cat_detector = None
_cat_motion   = None
_cat_szenen   = None
_training     = None
_sammel_job   = {"laeuft": False, "fertig": 0, "gesamt": 0, "neu": 0, "meldung": ""}
_vlm_job      = {"laeuft": False, "fertig": 0, "gesamt": 0, "fehler": 0, "meldung": ""}
_cat_store    = None
_cat_notifier = None
_melder       = None
# Fortschritt der laufenden Analyse. Ohne sichtbaren Fortschritt entsteht
# leicht der Eindruck, es ginge nichts weiter – ein Clip braucht mit dem
# eigenen Modell knapp eine halbe Minute.
_analyse = {"laeuft": False, "clip": "", "fertig": 0, "offen": 0,
            "seit": 0.0, "zuletzt": ""}
# Nur ein Durchlauf zur Zeit. Sonst laufen die reguläre Schleife und ein
# von Hand angestoßener Rescan nebeneinander, greifen auf dieselbe Sperre
# für die Auswertung zu und warten abwechselnd aufeinander – die Zeit je
# Clip verdoppelt sich, ohne dass mehr geschafft wird.
_analyse_lock = asyncio.Lock()
_cat_lock     = asyncio.Lock()   # Auswertung serialisieren (CPU-gebunden)
# Der Video-Poll weckt damit die Analyse-Schleife, sobald er neue Clips
# mitgebracht hat – siehe _cat_analysis_loop().
_neue_clips   = asyncio.Event()


def _init_cat_detection() -> None:
    """Richtet Erkennung, Ergebnisspeicher und Domoticz-Meldung ein."""
    global _cat_detector, _cat_motion, _cat_store, _cat_notifier, _cat_szenen
    global _melder
    if not CAT_DETECTION:
        log.info("Katzenerkennung ist abgeschaltet (CAT_DETECTION=0).")
        return
    try:
        from catdetect import (CatDetector, DetectionStore, DomoticzNotifier,
                               MotionDetector, SzenenSpeicher)
        _cat_detector = CatDetector(
            MODELS_DIR, confidence=CAT_CONFIDENCE, modell=CAT_MODELL,
            eingabe=CAT_MODELL_GROESSE if CAT_MODELL else 0,
            eigene_klassen=len(["weisse_katze", "graue_katze", "mensch"])
            if CAT_MODELL else 0)
        _cat_motion   = MotionDetector(
            min_flaeche=MOT_MIN_FLAECHE, max_flaeche=MOT_MAX_FLAECHE,
            max_hoehe=MOT_MAX_HOEHE, min_bodenanteil=MOT_MIN_BODEN,
            min_strecke=MOT_MIN_STRECKE, schwelle=MOT_SCHWELLE,
        )
        _cat_szenen   = SzenenSpeicher(DATA_DIR / "szene")
        from melden import Melder
        globals()["_melder"] = Melder(
            weg=MELDE_WEG, sperre_minuten=MELDE_SPERRE_MIN,
            zustand=DATA_DIR / "melde_sperre.json",
            telegram_token=os.environ.get("TELEGRAM_TOKEN"),
            telegram_chat=os.environ.get("TELEGRAM_CHAT"),
            ntfy_url=os.environ.get("NTFY_URL"),
            ntfy_thema=os.environ.get("NTFY_THEMA"),
            ntfy_token=os.environ.get("NTFY_TOKEN"),
            waha_url=os.environ.get("WAHA_URL"),
            waha_chat=os.environ.get("WAHA_CHAT"),
            waha_session=os.environ.get("WAHA_SESSION"),
            waha_key=os.environ.get("WAHA_KEY"),
            threema_from=os.environ.get("THREEMA_FROM"),
            threema_to=os.environ.get("THREEMA_TO"),
            threema_secret=os.environ.get("THREEMA_SECRET"),
        )
        if _melder.aktiv:
            log.info("Meldungen über %s, Sperrzeit %d Minuten.",
                     " und ".join(_melder.wege), MELDE_SPERRE_MIN)
        from training import Trainingsdaten
        globals()["_training"] = Trainingsdaten(DATA_DIR / "training")
        _cat_store    = DetectionStore(DATA_DIR / "cat_detections.json")
        _cat_notifier = DomoticzNotifier(
            DOMOTICZ_URL, DOMOTICZ_CAT_IDX, DOMOTICZ_TEXT_IDX,
            DOMOTICZ_USER, DOMOTICZ_PASSWORD,
        )
        log.info("Katzenerkennung aktiv, Verfahren '%s'%s.", CAT_METHOD,
                 f", meldet an Domoticz ({DOMOTICZ_URL})"
                 if _cat_notifier.enabled else ", ohne Domoticz-Meldung")
    except Exception as exc:
        log.error("Katzenerkennung konnte nicht eingerichtet werden: %s", exc)
        _cat_detector = None


def _clip_untersuchen(data: bytes, crops_dir, prefix: str,
                      kamera: str = "") -> Dict:
    """
    Untersucht einen Clip nach dem eingestellten Verfahren.

    Die Bewegungsauswertung ist der Normalfall: Die Objekterkennung findet
    eine Katze aus dieser Kamerahöhe nicht – an acht echten Aufnahmen
    gemessen blieb sie unter 0,2, nachts bei null.
    """
    if _cat_detector is not None and _cat_detector.ist_eigenes \
            and CAT_METHOD not in ("bewegung", "motion"):
        return _eigenes_modell_auswerten(data, crops_dir, prefix)
    if CAT_METHOD in ("bewegung", "motion") and _cat_motion is not None:
        _cat_motion.zonen = (_cat_szenen.zonen(kamera)
                             if _cat_szenen is not None else [])
        referenz = _cat_szenen.referenz(kamera) if _cat_szenen is not None else None
        r = _cat_motion.analyze_video(
            data, save_crops_to=crops_dir, crop_prefix=prefix,
            personen_pruefer=_cat_detector if MOT_PERSONENFILTER else None,
            referenz=referenz)
        _referenz_pflegen(data, kamera, r)
        return r
    if CAT_METHOD in ("beides", "both") and _cat_motion is not None:
        r = _cat_motion.analyze_video(
            data, save_crops_to=crops_dir, crop_prefix=prefix,
            personen_pruefer=_cat_detector if MOT_PERSONENFILTER else None)
        if r.get("cats"):
            return r
        zweit = _cat_detector.analyze_video(
            data, CAT_FRAMES, crops_dir, prefix, CAT_TILES)
        zweit["verfahren"] = "modell (Bewegung fand nichts)"
        return zweit
    return _cat_detector.analyze_video(data, CAT_FRAMES, crops_dir,
                                       prefix, CAT_TILES)


def _eigenes_modell_auswerten(data: bytes, crops_dir, prefix: str) -> Dict:
    """
    Wertet einen Clip mit dem eigenen Modell aus und unterscheidet dabei
    die beiden Katzen. Menschen sind mittrainiert und werden gemeldet,
    aber nicht als Katze gezählt.
    """
    ergebnis = {"cats": 0, "confidence": 0.0, "frames_with_cats": 0,
                "verfahren": f"eigenes Modell ({CAT_MODELL})"}
    namen = dict(KLASSEN_NAMEN)
    je_klasse: Dict[str, float] = {}
    try:
        import tempfile, cv2
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
            f.write(data); tmp = f.name
        try:
            cap = cv2.VideoCapture(tmp)
            bilder = []
            while len(bilder) < 40:
                ok, fr = cap.read()
                if not ok or fr is None:
                    break
                bilder.append(fr)
            cap.release()
            if not bilder:
                ergebnis["error"] = "Clip nicht lesbar"
                return ergebnis

            # Welche Bilder prüfen? Auf der CPU kostet jedes mehrere
            # Sekunden, es können also nicht alle sein. Eine gleichmäßige
            # Stichprobe verfehlt aber eine Katze, die nur kurz durchs Bild
            # läuft. Deshalb zuerst dorthin schauen, wo sich überhaupt etwas
            # bewegt – das kostet nur Sekundenbruchteile – und den Rest mit
            # gleichmäßigen Proben auffüllen, damit auch ein still sitzendes
            # Tier gefunden wird.
            auswahl: List[int] = []
            if _cat_motion is not None:
                try:
                    bewegt = _cat_motion.analyze_video(data, bilder_fertig=bilder)
                    for st in bewegt.get("stellen", [])[:3]:
                        nr = min(st["bild"], len(bilder) - 1)
                        if nr not in auswahl:
                            auswahl.append(nr)
                except Exception as exc:
                    log.debug("Bewegungsvorauswahl übersprungen: %s", exc)

            schritt = max(1, len(bilder) // (CAT_FRAMES + 1))
            for k in range(1, CAT_FRAMES + 1):
                nr = min(len(bilder) - 1, k * schritt)
                if nr not in auswahl:
                    auswahl.append(nr)
            auswahl = sorted(auswahl)[:CAT_FRAMES + 2]

            bester = None       # (Konfidenz, Bildnummer, Rahmen, Klasse)
            meiste: List[str] = []   # Klassen des ergiebigsten Bildes

            for nr in auswahl:
                # Erst alle Funde dieses Bildes sammeln, dann überlappende
                # zusammenführen: Dieselbe Katze wird gelegentlich sowohl
                # als weiß wie als grau gemeldet, und nur die stärkere
                # Deutung darf zählen.
                funde = []
                # Alle drei Klassen in einem Durchlauf: Das Modell rechnet
                # sie ohnehin gemeinsam aus.
                for klasse, treffer in _cat_detector.detect_alle(
                        bilder[nr], klassen=namen.keys()).items():
                    for conf, x1, y1, x2, y2 in treffer:
                        funde.append((conf, klasse, namen[klasse], x1, y1, x2, y2))
                funde.sort(reverse=True, key=lambda f: f[0])

                behalten = []
                for f in funde:
                    _, klasse, _, x1, y1, x2, y2 = f
                    doppelt = False
                    for g in behalten:
                        gklasse = g[1]
                        gx1, gy1, gx2, gy2 = g[3:]
                        ux1, uy1 = max(x1, gx1), max(y1, gy1)
                        ux2, uy2 = min(x2, gx2), min(y2, gy2)
                        if ux2 > ux1 and uy2 > uy1:
                            schnitt = (ux2 - ux1) * (uy2 - uy1)
                            klein = min((x2 - x1) * (y2 - y1),
                                        (gx2 - gx1) * (gy2 - gy1))
                            if klein and schnitt / klein > 0.5:
                                doppelt = True
                                break
                        # Zwei Rahmen derselben Art dicht beieinander sind
                        # ein Tier, das doppelt erfasst wurde – etwa Kopf
                        # und Rumpf getrennt. Zwei verschiedene Tiere halten
                        # Abstand, schon weil sie Platz brauchen.
                        if klasse == gklasse:
                            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
                            gmx, gmy = (gx1 + gx2) / 2, (gy1 + gy2) / 2
                            breite = max(x2 - x1, gx2 - gx1)
                            hoehe = max(y2 - y1, gy2 - gy1)
                            if (abs(mx - gmx) < breite * 0.9
                                    and abs(my - gmy) < hoehe * 0.9):
                                doppelt = True
                                break
                    if not doppelt:
                        behalten.append(f)

                if CAT_EINE_JE_ART:
                    # Je Art nur den besten Rahmen behalten
                    gesehen = set()
                    einmalig = []
                    for f in behalten:          # nach Zuversicht sortiert
                        if f[1] in gesehen:
                            continue
                        gesehen.add(f[1])
                        einmalig.append(f)
                    behalten = einmalig

                tiere = [f for f in behalten if f[1] <= 1]
                if len(tiere) > len(meiste):
                    # Die Zahl der Tiere in einem einzelnen Bild ist die
                    # Zahl der Tiere – nicht die Summe über den ganzen Clip.
                    meiste = [f[2] for f in tiere]
                for conf, klasse, name, x1, y1, x2, y2 in behalten:
                    je_klasse[name] = max(je_klasse.get(name, 0.0), conf)
                    if klasse <= 1 and (bester is None or conf > bester[0]):
                        bester = (conf, nr, (x1, y1, x2, y2), name)

            ergebnis["frames_checked"] = len(auswahl)
            ergebnis["bilder_im_clip"] = len(bilder)

            # Ausschnitt sichern: Damit lässt sich hinterher auf einen Blick
            # prüfen, ob das Modell richtig lag, ohne jeden Clip zu öffnen.
            if bester is not None and crops_dir is not None:
                conf, nr, (x1, y1, x2, y2), name = bester
                H, W = bilder[nr].shape[:2]
                rand = 25
                aus = bilder[nr][max(0, y1 - rand):min(H, y2 + rand),
                                 max(0, x1 - rand):min(W, x2 + rand)]
                if aus.size:
                    try:
                        crops_dir.mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(str(crops_dir / f"{prefix}.jpg"), aus,
                                    [cv2.IMWRITE_JPEG_QUALITY, 90])
                    except Exception as exc:
                        log.debug("Ausschnitt nicht gesichert: %s", exc)
        finally:
            try:
                os.unlink(tmp)
            except OSError:
                pass
    except Exception as exc:
        ergebnis["error"] = str(exc)
        return ergebnis

    ergebnis["cats"] = len(meiste)
    # Mehrfach dieselbe Art im selben Bild zusammenfassen: "2x graue Katze"
    ergebnis["welche"] = sorted(set(meiste), key=meiste.index)
    if len(meiste) > len(set(meiste)):
        ergebnis["welche"] = [f"{meiste.count(n)}x {n}" if meiste.count(n) > 1
                              else n for n in sorted(set(meiste), key=meiste.index)]
    if je_klasse:
        ergebnis["je_klasse"] = {k: round(v, 3) for k, v in je_klasse.items()}
        # Die Zuversicht bezieht sich auf die gezählten Tiere, nicht auf
        # einen mitgefundenen Menschen.
        ergebnis["confidence"] = round(
            max([je_klasse[n] for n in set(meiste) if n in je_klasse],
                default=0.0), 3)
    if "Mensch" in je_klasse:
        ergebnis["personen"] = 1
    return ergebnis


def _referenz_pflegen(data: bytes, kamera: str, ergebnis: Dict) -> None:
    """
    Steuert ein paar Bilder zum Bild der leeren Szene bei – aber nur aus
    einem Clip, in dem nichts gefunden wurde und der ruhig war.
    """
    if _cat_szenen is None or not kamera:
        return
    if ergebnis.get("cats") or ergebnis.get("error"):
        return
    if ergebnis.get("personen") or ergebnis.get("unruhige_bilder"):
        return
    try:
        import tempfile, cv2
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
            f.write(data); tmp = f.name
        try:
            cap = cv2.VideoCapture(tmp)
            i = 0
            while i < 30:
                ok, fr = cap.read()
                if not ok:
                    break
                if i % 12 == 0:
                    _cat_szenen.beitragen(kamera, cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
                i += 1
            cap.release()
        finally:
            try:
                os.unlink(tmp)
            except OSError:
                pass
    except Exception as exc:
        log.debug("Referenzbild nicht gepflegt: %s", exc)

# ──────────────────────────────────────────────
#  FastAPI-App
# ──────────────────────────────────────────────
app = FastAPI(title="Blink Dashboard")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ──────────────────────────────────────────────
#  Blink Auth-Hilfsfunktionen
# ──────────────────────────────────────────────

# Felder, die niemals auf die Platte geschrieben werden.
# Das Passwort wird für die Token-Erneuerung nicht benötigt: blinkpy nutzt
# dafür ausschließlich den refresh_token. Es zu speichern würde es nur im
# Klartext auf der Platte ablegen.
_SECRET_FIELDS = ("password",)


def load_credentials() -> Optional[Dict]:
    if not CREDENTIALS_FILE.exists():
        return None
    with open(CREDENTIALS_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Altbestand bereinigen: frühere Versionen haben das Passwort im Klartext
    # mitgespeichert. Beim ersten Start einer neuen Version wird es entfernt.
    if any(k in data for k in _SECRET_FIELDS):
        data = {k: v for k, v in data.items() if k not in _SECRET_FIELDS}
        try:
            with open(CREDENTIALS_FILE, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            log.warning("Gespeichertes Passwort aus %s entfernt. "
                        "Falls diese Datei je geteilt wurde: Blink-Passwort ändern!",
                        CREDENTIALS_FILE.name)
        except Exception as exc:
            log.warning("Bereinigung der Anmeldedaten fehlgeschlagen: %s", exc)
    return data


def _sanitized_credentials(auth: Auth) -> Dict:
    """Anmeldedaten ohne Passwort – alles, was für einen Token-Refresh nötig ist."""
    return {k: v for k, v in auth.login_attributes.items() if k not in _SECRET_FIELDS}


def _write_credentials(auth: Auth) -> None:
    """Schreibt die Anmeldedaten mit restriktiven Dateirechten (nur Eigentümer)."""
    CREDENTIALS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(CREDENTIALS_FILE, "w", encoding="utf-8") as f:
        json.dump(_sanitized_credentials(auth), f, indent=2)
    try:
        os.chmod(CREDENTIALS_FILE, 0o600)  # unter Windows wirkungslos, aber unschädlich
    except OSError:
        pass


def save_credentials(blink: Blink) -> None:
    _write_credentials(blink.auth)
    log.info("Anmeldedaten gespeichert (ohne Passwort).")


def _make_token_callback(auth: Auth):
    """
    Callback für blinkpy: wird aufgerufen, sobald die Bibliothek intern den
    Token erneuert hat. Blink rotiert dabei auch den Refresh-Token – ohne
    Speichern wäre der auf der Platte veraltet und würde später abgelehnt
    (Folge: erneute Anmeldung inkl. 2FA).
    """
    def _cb() -> None:
        try:
            _write_credentials(auth)
            log.info("Token erneuert – Anmeldedaten aktualisiert.")
        except Exception as exc:
            log.warning("Token-Callback: Speichern fehlgeschlagen: %s", exc)
    return _cb


def _attach_token_callback(blink: Blink) -> None:
    """Verknüpft den Persistenz-Callback mit der Auth-Instanz."""
    try:
        blink.auth.callback = _make_token_callback(blink.auth)
    except Exception as exc:
        log.warning("Token-Callback konnte nicht gesetzt werden: %s", exc)


def is_logged_in() -> bool:
    return _blink is not None and not _pending_2fa


def _is_auth_error(exc: Exception) -> bool:
    """
    Prüft, ob eine Exception wirklich eine ungültige Anmeldung bedeutet.

    Bewusst eng gefasst: Netzwerk-Aussetzer, Timeouts oder kurzzeitige
    Blink-Serverfehler dürfen NICHT zum Löschen der gespeicherten Anmeldung
    führen – sonst wäre bei jeder Störung ein neuer 2FA-Login nötig.
    """
    return isinstance(exc, (UnauthorizedError, BlinkTwoFARequiredError))


async def invalidate_session(reason: str = "") -> None:
    """Session verwerfen, damit die App zur Anmeldemaske zurückkehrt."""
    global _blink, _session, _pending_2fa, _video_cache, _last_refresh
    global _session_was_invalidated
    log.warning("Session ungültig – Neuanmeldung erforderlich. %s", reason)
    _session_was_invalidated = True
    CREDENTIALS_FILE.unlink(missing_ok=True)
    if _session and not _session.closed:
        try:
            await _session.close()
        except Exception:
            pass
    _blink        = None
    _session      = None
    _pending_2fa  = False
    _video_cache  = []
    _last_refresh = None


async def handle_possible_auth_error(exc: Exception) -> bool:
    """Verwirft die Session, wenn die Exception auf einen Auth-Fehler hindeutet.
    Gibt True zurück, wenn die Session verworfen wurde."""
    if _is_auth_error(exc):
        await invalidate_session(f"Auslöser: {exc}")
        return True
    return False


async def ensure_token_fresh() -> bool:
    """Erneuert den Zugriffstoken, bevor er abläuft.
    Gibt False zurück, wenn eine komplette Neuanmeldung nötig ist."""
    if _blink is None or _blink.auth is None:
        return False
    try:
        if _blink.auth.need_refresh():
            log.info("Token läuft ab – wird erneuert …")
            await _blink.auth.refresh_tokens(refresh=True)
            save_credentials(_blink)
            log.info("Token erfolgreich erneuert.")
        return True
    except (UnauthorizedError, BlinkTwoFARequiredError) as exc:
        # Blink lehnt den Refresh-Token ab -> Neuanmeldung unvermeidbar
        await invalidate_session(f"Refresh-Token abgelehnt: {exc}")
        return False
    except Exception as exc:
        # Netzwerkproblem o.ä. – Anmeldung behalten, beim nächsten Mal erneut versuchen
        log.warning("Token-Erneuerung vorübergehend fehlgeschlagen: %s", exc)
        return True


async def try_restore_session() -> bool:
    """Versucht, eine gespeicherte Session wiederherzustellen.
    Bei vorübergehenden Fehlern (Netzwerk beim Container-Start noch nicht bereit)
    werden mehrere Versuche unternommen, ohne die Anmeldung zu verwerfen."""
    global _blink, _session, _pending_2fa
    saved = load_credentials()
    if not saved:
        return False

    for attempt in range(3):
        try:
            _session = ClientSession()
            blink    = Blink(session=_session)
            auth     = Auth(saved, no_prompt=True)
            blink.auth = auth
            _attach_token_callback(blink)
            await blink.start()
            _blink      = blink
            _pending_2fa = False
            log.info("Session aus Credentials wiederhergestellt.")
            return True

        except (UnauthorizedError, BlinkTwoFARequiredError) as exc:
            # Blink lehnt die gespeicherte Anmeldung endgültig ab
            log.warning("Gespeicherte Anmeldung ungültig (%s) – Neuanmeldung nötig.", type(exc).__name__)
            CREDENTIALS_FILE.unlink(missing_ok=True)
            if _session and not _session.closed:
                await _session.close()
            _blink = None
            return False

        except Exception as exc:
            # Vorübergehendes Problem – Credentials NICHT löschen
            log.warning("Session-Wiederherstellung Versuch %d/3 fehlgeschlagen: %s",
                        attempt + 1, exc)
            if _session and not _session.closed:
                await _session.close()
            _session = None
            _blink   = None
            if attempt < 2:
                await asyncio.sleep(5 * (attempt + 1))

    log.warning("Session konnte nicht wiederhergestellt werden – Anmeldung bleibt gespeichert, "
                "es wird beim nächsten Poll erneut versucht.")
    return False


async def start_login(email: str, password: str) -> dict:
    """Startet den Login-Prozess. Gibt {'ok': True} oder {'needs_2fa': True} zurück."""
    global _blink, _session, _pending_2fa
    if _session and not _session.closed:
        await _session.close()
    _session = ClientSession()
    blink    = Blink(session=_session)
    auth     = Auth({"username": email, "password": password}, no_prompt=True)
    blink.auth = auth
    _attach_token_callback(blink)
    try:
        await blink.start()
        _blink       = blink
        _pending_2fa = False
        globals()["_session_was_invalidated"] = False
        save_credentials(blink)
        return {"ok": True}
    except BlinkTwoFARequiredError:
        # 2FA erforderlich – Session offen lassen für den PIN-Schritt
        _blink       = blink
        _pending_2fa = True
        log.info("2FA erforderlich – warte auf PIN.")
        return {"needs_2fa": True}
    except Exception as exc:
        log.error("Login-Fehler: %s", exc)
        if _session and not _session.closed:
            await _session.close()
        _blink       = None
        _pending_2fa = False
        return {"error": str(exc) or "Anmeldung fehlgeschlagen. Bitte Zugangsdaten prüfen."}


async def submit_2fa(pin: str) -> dict:
    global _blink, _pending_2fa
    if _blink is None:
        return {"error": "Kein laufender Login-Vorgang."}
    try:
        success = await _blink.auth.complete_2fa_login(pin)
        if not success:
            return {"error": "Ungültiger Code. Bitte erneut versuchen."}
        # URLs initialisieren (wird normalerweise in Blink.start() gemacht,
        # das bei 2FA aber vorzeitig abbricht)
        _blink.setup_urls()
        await _blink.setup_post_verify()
        _pending_2fa = False
        globals()["_session_was_invalidated"] = False
        save_credentials(_blink)
        return {"ok": True}
    except Exception as exc:
        log.error("2FA-Fehler: %s", exc)
        return {"error": str(exc)}


# ──────────────────────────────────────────────
#  Video-Abruf
# ──────────────────────────────────────────────

async def fetch_videos(days: int = 30) -> List[Dict]:
    global _video_cache, _last_refresh
    now = datetime.now(timezone.utc)
    if (
        _video_cache
        and _last_refresh
        and (now - _last_refresh).total_seconds() < CACHE_TTL_SECONDS
    ):
        return _video_cache

    if _blink is None:
        return []

    cutoff = now - timedelta(days=days)
    videos: List[Dict] = []

    for sync_name, sync in _blink.sync.items():
        log.info("Sync Module '%s': local_storage=%s", sync_name, sync.local_storage)

        # ── Local Storage (Sync Module 2) ──────────────────
        if sync.local_storage:
            log.info("Lade lokales Manifest für '%s' …", sync_name)
            # Manifest leeren, damit gelöschte Clips nicht weiter angezeigt werden.
            # update_local_storage_manifest() fügt nur hinzu, entfernt aber nie.
            sync._local_storage["manifest"] = set()
            try:
                await sync.update_local_storage_manifest()
            except Exception as exc:
                log.error("Manifest-Fehler für '%s': %s", sync_name, exc)
                if await handle_possible_auth_error(exc):
                    return []

            manifest = sync._local_storage.get("manifest", set())
            manifest_id = sync._local_storage.get("last_manifest_id")
            log.info("Manifest enthält %d Clips (manifest_id=%s)", len(manifest), manifest_id)

            # Kamera-Thumbnails vorab laden (mit frischer Thumbnail-URL)
            for cam_name, cam_obj in sync.cameras.items():
                safe = "".join(c if c.isalnum() else "_" for c in cam_name)
                cache_file = THUMB_CACHE_DIR / f"{safe}.jpg"
                if not cache_file.exists() or (datetime.now(timezone.utc).timestamp() - cache_file.stat().st_mtime) > THUMB_CACHE_SECONDS:
                    try:
                        # Konfiguration frisch holen, damit cam_obj.thumbnail den
                        # aktuellen ts-Zeitstempel enthält.
                        # unique_info mitgeben: Minis und Doorbells haben keinen
                        # /config-Endpunkt, ihre Daten stehen im Homescreen.
                        info = await sync.get_camera_info(
                            cam_obj.camera_id,
                            unique_info=sync.get_unique_info(cam_name),
                        )
                        if info:
                            await cam_obj.update(info, force_cache=True, expire_clips=False)
                        if cam_obj.thumbnail:
                            from blinkpy.api import http_get as _hg
                            r = await _hg(_blink, cam_obj.thumbnail, stream=False, json=False)
                            if r and r.status == 200:
                                data = await r.read()
                                cache_file.write_bytes(data)
                                cam_obj._cached_image = data
                    except Exception as te:
                        log.warning("Thumbnail-Fehler für Kamera '%s': %s", cam_name, te)

            for item in manifest:
                try:
                    created = item.created_at  # datetime object
                    if created.tzinfo is None:
                        created = created.replace(tzinfo=timezone.utc)
                    if created < cutoff:
                        continue
                    videos.append({
                        "device_name":  item.name,
                        "created_at":   created.isoformat(),
                        "_ts_display":  _fmt_local(created),
                        "_ts_sort":     created.isoformat(),
                        "_item":        item,
                        "_manifest_id": manifest_id,
                        "_clip_id":     item.id,
                        "_sync_name":   sync_name,
                        "_proxy_url":   f"/proxy/local?clip_id={item.id}&sync={sync_name}",
                        "_thumb_url":   f"/proxy/thumb/clip?clip_id={item.id}&sync={sync_name}",
                        "media":        f"/local/{sync_name}/{item.id}",
                    })
                except Exception as exc:
                    log.warning("Fehler bei Clip-Item: %s", exc)

        # ── Cloud-Storage (Fallback) ────────────────────────
        else:
            log.info("Sync Module '%s' hat kein Local Storage – versuche Cloud-API.", sync_name)
            try:
                since_dt  = now - timedelta(days=days)
                since_str = since_dt.strftime("%Y/%m/%d %H:%M:%S")
                cloud_vids = await _blink.get_videos_metadata(since=since_str, stop=20)
                log.info("Cloud lieferte %d Videos.", len(cloud_vids))
                for v in cloud_vids:
                    raw = v.get("created_at", "")
                    try:
                        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
                        if dt.tzinfo is None:
                            dt = dt.replace(tzinfo=timezone.utc)
                        if dt < cutoff:
                            continue
                        v["_ts_display"] = _fmt_local(dt)
                        v["_ts_sort"]    = dt.isoformat()
                        v["_proxy_url"]  = video_proxy_url(v.get("media", ""))
                        v["_thumb_url"]  = thumb_proxy_url(v.get("thumbnail", "")) if v.get("thumbnail") else ""
                    except Exception:
                        v["_ts_display"] = raw
                        v["_ts_sort"]    = raw
                    videos.append(v)
            except Exception as exc:
                log.error("Cloud-API Fehler: %s", exc)

    # Sortieren: neueste zuerst
    videos.sort(key=lambda v: v.get("_ts_sort", ""), reverse=True)

    _video_cache  = videos
    _last_refresh = now
    log.info("%d Videos insgesamt geladen.", len(videos))
    return videos


def video_proxy_url(media_path: str) -> str:
    """Baut die interne Proxy-URL für ein Video."""
    import urllib.parse
    return "/proxy/video?path=" + urllib.parse.quote(media_path, safe="")


def thumb_proxy_url(thumb_path: str) -> str:
    import urllib.parse
    return "/proxy/thumb?path=" + urllib.parse.quote(thumb_path, safe="")


# ──────────────────────────────────────────────
#  Startup: Session wiederherstellen
# ──────────────────────────────────────────────
_poll_task: Optional[asyncio.Task] = None
_cat_task: Optional[asyncio.Task] = None


def _is_recent(video: Dict, max_age_minutes: int) -> bool:
    """Prüft, ob ein Clip jünger als die angegebene Zeitspanne ist."""
    try:
        created = video.get("_ts_sort") or video.get("created_at", "")
        dt = datetime.fromisoformat(created)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        age = (datetime.now(timezone.utc) - dt).total_seconds() / 60
        return age <= max_age_minutes
    except Exception:
        return False   # im Zweifel nicht melden


async def _fetch_clip_bytes(sync_module, item) -> Optional[bytes]:
    """Lädt einen Clip vom Sync Module herunter."""
    from blinkpy.api import http_get
    try:
        await item.prepare_download(_blink)
    except Exception as exc:
        log.debug("prepare_download für Clip %s: %s", item.id, exc)
    manifest_id = sync_module._local_storage.get("last_manifest_id")
    url = _blink.urls.base_url + item.url(manifest_id)
    response = await http_get(_blink, url, stream=False, json=False)
    if response is None or response.status != 200:
        return None
    return await response.read()


def _offene_clips() -> bool:
    """Steht mindestens ein Clip zur Untersuchung an?"""
    if _cat_store is None:
        return False
    return any(
        v.get("_clip_id") is not None
        and not _cat_store.has(v["_clip_id"])
        and (not CAT_CAMERAS or v.get("device_name") in CAT_CAMERAS)
        for v in _video_cache
    )


async def analyze_new_clips(max_clips: int = None) -> int:
    """
    Untersucht noch nicht analysierte Clips auf Katzen und meldet Funde
    an Domoticz. Gibt die Zahl der neu analysierten Clips zurück.

    Läuft in einer eigenen Schleife, nicht beim Seitenaufruf: Jeder Clip
    muss dafür heruntergeladen werden.
    """
    if _cat_detector is None or _blink is None:
        return 0
    if max_clips is None:
        max_clips = CAT_BATCH_SIZE
    if _analyse_lock.locked():
        # Es läuft schon einer – der nimmt die offenen Clips ohnehin mit.
        return 0

    async with _analyse_lock:
        return await _analyse_durchlauf(max_clips)


async def _analyse_durchlauf(max_clips: int) -> int:
    # Was steht überhaupt an?
    pending = [
        v for v in _video_cache
        if v.get("_clip_id") is not None
        and not _cat_store.has(v["_clip_id"])
        and (not CAT_CAMERAS or v.get("device_name") in CAT_CAMERAS)
    ]
    if not pending:
        _analyse.update({"laeuft": False, "offen": 0})
        return 0

    _analyse.update({"laeuft": True, "fertig": 0, "offen": len(pending),
                     "seit": time.time()})
    analyzed = 0
    for v in pending:
        if analyzed >= max_clips:
            break
        clip_id = v["_clip_id"]
        camera = v.get("device_name", "?")

        sync_module = _blink.sync.get(v.get("_sync_name", ""))
        item = v.get("_item")
        if sync_module is None or item is None:
            continue

        try:
            data = await _fetch_clip_bytes(sync_module, item)
            if not data:
                continue

            # Inferenz ist CPU-gebunden: serialisieren und in einen Thread
            # auslagern, damit der Webserver antwortfähig bleibt.
            async with _cat_lock:
                result = await asyncio.to_thread(
                    _clip_untersuchen, data,
                    CROPS_DIR if CAT_SAVE_CROPS else None,
                    f"{camera.replace(' ', '_')}_{clip_id}",
                    camera,
                )

            result["camera"] = camera
            result["created_at"] = v.get("_ts_display", "")
            _analyse.update({"clip": f"{camera} {v.get('_ts_display','')}",
                             "fertig": analyzed + 1,
                             "zuletzt": time.strftime("%H:%M:%S"),
                             "letzte_bilder": result.get("frames_checked", 0)})
            _cat_store.put(clip_id, result)
            analyzed += 1

            if result.get("cats", 0) > 0:
                log.info("Clip %s (%s): %d Katze(n), Konfidenz %.2f",
                         clip_id, camera, result["cats"], result.get("confidence", 0))
                # Nur frische Sichtungen melden. Beim ersten Lauf wird der
                # gesamte Bestand nachgeholt – ohne diese Grenze käme für
                # jeden alten Clip eine Domoticz-Meldung.
                if _is_recent(v, CAT_NOTIFY_MAX_AGE_MIN):
                    if _cat_notifier is not None:
                        await _cat_notifier.notify(
                            result["cats"], camera, result.get("created_at", "")
                        )
                    if _melder is not None and _melder.aktiv:
                        welche = result.get("welche") or []
                        text = (f"{' und '.join(welche)} auf der Terrasse"
                                if welche else
                                f"{result['cats']} Katze(n) auf der Terrasse")
                        text += f"\n{camera}, {result.get('created_at', '')}"
                        bild = (CROPS_DIR /
                                f"{camera.replace(' ', '_')}_{clip_id}.jpg")
                        antwort = await asyncio.to_thread(
                            _melder.melden, text, welche,
                            bild if (MELDE_MIT_BILD and bild.exists()) else None)
                        if antwort.get("gesendet"):
                            log.info("Gemeldet über %s: %s",
                                     antwort.get("weg", "?"),
                                     text.replace("\n", " – "))
                            if antwort.get("grund"):
                                # Ein Weg hat geklappt, ein anderer nicht –
                                # das soll nicht untergehen.
                                log.warning("Dabei fehlgeschlagen: %s",
                                            antwort["grund"])
                        elif antwort.get("grund") != "Sperrzeit läuft noch":
                            log.warning("Meldung nicht zugestellt: %s",
                                        antwort.get("grund"))
        except Exception as exc:
            log.warning("Analyse von Clip %s fehlgeschlagen: %s", clip_id, exc,
                        exc_info=True)
            # Als gescheitert vermerken, sonst versucht es die Schleife
            # endlos erneut: Ein Fehler, der alle Clips mit Fund betrifft,
            # legt dann den ganzen Durchlauf lahm, ohne dass es auffällt.
            try:
                _cat_store.put(clip_id, {
                    "cats": 0, "confidence": 0.0, "camera": camera,
                    "created_at": v.get("_ts_display", ""),
                    "error": str(exc)[:200],
                })
            except Exception:
                pass

    _analyse["laeuft"] = False
    _analyse["offen"] = max(0, len(pending) - analyzed)
    if analyzed:
        remaining = len(pending) - analyzed
        if remaining > 0:
            log.info("Katzenerkennung: %d Clips untersucht, %d noch offen.",
                     analyzed, remaining)
        else:
            log.info("Katzenerkennung: %d Clips untersucht, Bestand vollständig.",
                     analyzed)
    return analyzed


async def _cat_analysis_loop():
    """
    Untersucht neue Clips auf Katzen – in einer eigenen Schleife, damit die
    Dauer der Analyse den Takt des Video-Polls nicht verschiebt (das Frontend
    zählt diesen Takt herunter).

    Geweckt wird sie vom Video-Poll, sobald der neue Clips mitgebracht hat.
    Das spart die Wartezeit, die ein eigener Takt zwangsläufig kostet: Die
    Information ist ja schon da. Der Takt bleibt als Rückfallebene bestehen.
    """
    await asyncio.sleep(15)   # ersten Video-Poll abwarten
    while True:
        # Vor dem Durchlauf löschen: Was währenddessen eintrifft, setzt das
        # Signal erneut und geht damit nicht verloren.
        _neue_clips.clear()
        try:
            if _cat_detector is not None and is_logged_in():
                await analyze_new_clips()
        except Exception as exc:
            log.warning("Katzenerkennung fehlgeschlagen: %s", exc)

        # Rückstand? Dann gleich weiter, statt eine Runde zu warten.
        if _cat_detector is not None and _offene_clips():
            await asyncio.sleep(2)
            continue

        try:
            await asyncio.wait_for(_neue_clips.wait(), timeout=CAT_INTERVAL_SECONDS)
        except asyncio.TimeoutError:
            pass


async def _background_poll_loop():
    """Aktualisiert das Video-Manifest periodisch im Hintergrund (Polling statt Push,
    da Blink keine öffentlich nutzbare Push-Notification-API anbietet)."""
    while True:
        await asyncio.sleep(POLL_INTERVAL_SECONDS)
        try:
            # Nicht angemeldet, aber Credentials vorhanden -> erneut versuchen
            if not is_logged_in() and CREDENTIALS_FILE.exists():
                log.info("Erneuter Versuch, die gespeicherte Session wiederherzustellen …")
                await try_restore_session()

            if is_logged_in():
                global _last_refresh
                # Token proaktiv erneuern, bevor er abläuft
                await ensure_token_fresh()
                if not is_logged_in():
                    continue  # Session wurde verworfen -> Anmeldung nötig
                _last_refresh = None  # Cache invalidieren, erzwingt echten Refresh
                count = len(await fetch_videos())
                log.info("Hintergrund-Refresh: %d Videos.", count)
                # Analyse-Schleife sofort wecken, statt sie auf ihren
                # eigenen Takt warten zu lassen.
                if _cat_detector is not None and _offene_clips():
                    _neue_clips.set()
        except Exception as exc:
            log.warning("Hintergrund-Refresh fehlgeschlagen: %s", exc)
            await handle_possible_auth_error(exc)


@app.on_event("startup")
async def on_startup():
    global _poll_task, _cat_task
    _init_cat_detection()
    await try_restore_session()
    _poll_task = asyncio.create_task(_background_poll_loop())
    if _cat_detector is not None:
        _cat_task = asyncio.create_task(_cat_analysis_loop())


@app.on_event("shutdown")
async def on_shutdown():
    if _poll_task:
        _poll_task.cancel()
    if _cat_task:
        _cat_task.cancel()
    if _session and not _session.closed:
        await _session.close()


# ──────────────────────────────────────────────
#  Routes
# ──────────────────────────────────────────────

@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    from fastapi.responses import Response
    svg = (BASE_DIR / "favicon.svg").read_bytes() if (BASE_DIR / "favicon.svg").exists() else b""
    return Response(content=svg, media_type="image/svg+xml")


@app.get("/apple-touch-icon.png", include_in_schema=False)
@app.get("/apple-touch-icon-precomposed.png", include_in_schema=False)
async def apple_touch_icon():
    """Icon für den iOS-Homescreen. iOS fragt beide Namen ohne Zutun der Seite ab."""
    from fastapi.responses import Response
    path = BASE_DIR / "apple-touch-icon.png"
    if not path.exists():
        raise HTTPException(status_code=404)
    return Response(
        content=path.read_bytes(),
        media_type="image/png",
        headers={"Cache-Control": "public, max-age=86400"},
    )


@app.get("/", response_class=HTMLResponse)
async def root(request: Request):
    if not is_logged_in():
        return templates.TemplateResponse(
            request=request,
            name="login.html",
            context={
                "pending_2fa": _pending_2fa,
                "session_expired": _session_was_invalidated,
            },
        )
    return RedirectResponse("/dashboard")


@app.get("/dashboard", response_class=HTMLResponse)
async def dashboard(request: Request, days: int = 30):
    if not is_logged_in():
        return RedirectResponse("/")

    # Token proaktiv erneuern; bei abgelaufener Session zurück zur Anmeldung
    await ensure_token_fresh()
    if not is_logged_in():
        return RedirectResponse("/")

    videos  = await fetch_videos(days=days)

    # fetch_videos kann die Session bei Auth-Fehlern verwerfen
    if not is_logged_in():
        return RedirectResponse("/")

    # Alle bekannten Kameras aus dem Blink-System (unabhängig von vorhandenen Clips)
    all_cameras = set()
    if _blink:
        for sync in _blink.sync.values():
            all_cameras.update(sync.cameras.keys())
    # Kameras aus den Videos mit einbeziehen (falls eine Kamera nicht mehr im System ist)
    all_cameras.update(v.get("device_name", "Unbekannt") for v in videos)
    cameras = sorted(all_cameras)
    sync_names = sorted(_blink.sync.keys()) if _blink else []

    # Gruppen nach Kamera
    by_camera: Dict[str, list] = {c: [] for c in cameras}
    for v in videos:
        cam = v.get("device_name", "Unbekannt")
        by_camera.setdefault(cam, []).append(v)

    # Proxy-URLs nur setzen wenn nicht schon von fetch_videos gesetzt (Local Storage)
    for v in videos:
        if "_proxy_url" not in v:
            v["_proxy_url"] = video_proxy_url(v.get("media", ""))
        if "_thumb_url" not in v:
            thumb = v.get("thumbnail", "")
            v["_thumb_url"] = thumb_proxy_url(thumb) if thumb else ""
        # Download-URL
        if "_item" in v:
            # Local Storage Clip
            import urllib.parse
            cam_safe = urllib.parse.quote(v.get("device_name", "kamera"))
            ts_safe  = v.get("_ts_display", "")[:10].replace(".", "-")
            v["_download_url"] = f"/proxy/local/download?clip_id={v['_clip_id']}&sync={urllib.parse.quote(v.get('_sync_name', list(_blink.sync.keys())[0]))}&filename={cam_safe}_{ts_safe}.mp4"
        else:
            import urllib.parse
            cam_safe = urllib.parse.quote(v.get("device_name", "kamera"))
            ts_safe  = v.get("_ts_display", "")[:10].replace(".", "-")
            v["_download_url"] = f"/proxy/download?path={urllib.parse.quote(v.get('media', ''))}&filename={cam_safe}_{ts_safe}.mp4"

    # Erkennungsergebnis an die Kacheln hängen
    if _cat_store is not None:
        for v in videos:
            det = _cat_store.get(v.get("_clip_id"))
            v["_cats"] = det.get("cats", 0) if det else None   # None = noch nicht untersucht
            # Mit eigenem Modell steht fest, welche Katze es war
            v["_welche"] = det.get("welche") if det else None

    return templates.TemplateResponse(
        request=request,
        name="dashboard.html",
        context={
            "videos":    videos,
            "cameras":   cameras,
            "sync_names": sync_names,
            "by_camera": by_camera,
            "days":      days,
            "total":     len(videos),
            "poll_interval": ANZEIGE_INTERVAL_SECONDS,
            "last_refresh_epoch": _last_refresh.timestamp() if _last_refresh else None,
        },
    )


# ── Login-API ──────────────────────────────────

@app.post("/api/login")
async def api_login(request: Request):
    body = await request.json()
    result = await start_login(body.get("email", ""), body.get("password", ""))
    return JSONResponse(result)


@app.post("/api/2fa")
async def api_2fa(request: Request):
    body = await request.json()
    result = await submit_2fa(body.get("pin", ""))
    return JSONResponse(result)


@app.post("/api/logout")
async def api_logout():
    global _blink, _session, _pending_2fa, _video_cache, _last_refresh
    if _session and not _session.closed:
        await _session.close()
    _blink        = None
    _session      = None
    _pending_2fa  = False
    _video_cache  = []
    _last_refresh = None
    CREDENTIALS_FILE.unlink(missing_ok=True)
    return JSONResponse({"ok": True})


@app.post("/api/refresh")
async def api_refresh():
    global _last_refresh
    _last_refresh = None  # Cache leeren
    await fetch_videos()
    return JSONResponse({"ok": True, "count": len(_video_cache)})


@app.get("/api/status")
async def api_status():
    cams = []
    syncs = []

    # Token proaktiv erneuern; schlägt das fehl, ist eine Neuanmeldung nötig
    if _blink is not None:
        await ensure_token_fresh()

    if not is_logged_in():
        return JSONResponse(
            {"logged_in": False, "cameras": [], "syncs": [], "session_expired": True},
            status_code=401,
        )

    if _blink:
        # Netzwerk-Info aktualisieren, damit sync.arm (System scharf/unscharf) aktuell ist
        for sync_name, sync in _blink.sync.items():
            try:
                await sync.get_network_info()
            except Exception as exc:
                log.warning("Netzwerk-Refresh für '%s' fehlgeschlagen: %s", sync_name, exc)
                if await handle_possible_auth_error(exc):
                    return JSONResponse(
                        {"logged_in": False, "cameras": [], "syncs": [], "session_expired": True},
                        status_code=401,
                    )

            syncs.append({"name": sync_name, "armed": bool(sync.arm)})

            for cam_name, cam in sync.cameras.items():
                # Kamera-Info direkt und ungecacht von der Blink-API abrufen,
                # damit Änderungen aus der offiziellen App (z.B. motion_enabled)
                # sofort erkannt werden.
                camera_info = None
                try:
                    # unique_info mitgeben: Minis und Doorbells haben keinen
                    # /config-Endpunkt, ihre Daten stehen im Homescreen.
                    camera_info = await sync.get_camera_info(
                        cam.camera_id,
                        unique_info=sync.get_unique_info(cam_name),
                    )
                    if camera_info:
                        await cam.update(camera_info, force_cache=True, expire_clips=False)
                except Exception as exc:
                    log.warning("Kamera-Refresh für '%s' fehlgeschlagen: %s", cam_name, exc)
                    await handle_possible_auth_error(exc)

                a = cam.attributes
                cams.append({
                    "sync":    sync_name,
                    "name":    cam_name,
                    "battery": a.get("battery_voltage", "n/a"),
                    "wifi":    a.get("wifi_strength", "n/a"),
                    "motion":  a.get("motion_enabled", False),
                    # 'armed' = System-weiter Scharf/Unscharf-Status (Schloss-Symbol in der App).
                    "armed":   bool(sync.arm),
                })
    return JSONResponse({"logged_in": is_logged_in(), "cameras": cams, "syncs": syncs})


@app.post("/api/sync/arm")
async def api_sync_arm(request: Request):
    """System scharf/unscharf schalten (entspricht dem Schloss-Symbol in der Blink-App)."""
    if _blink is None:
        raise HTTPException(status_code=401, detail="Nicht eingeloggt")

    body     = await request.json()
    sync_name = body.get("sync", "")
    enable    = bool(body.get("enable", True))

    sync = _blink.sync.get(sync_name)
    if sync is None:
        raise HTTPException(status_code=404, detail=f"Sync Module '{sync_name}' nicht gefunden")

    try:
        await sync.async_arm(enable)
        log.info("System '%s': %s", sync_name, "scharf geschaltet" if enable else "unscharf geschaltet")
        return JSONResponse({"ok": True, "sync": sync_name, "armed": enable})
    except Exception as exc:
        log.error("Fehler beim Umschalten von Sync Module '%s': %s", sync_name, exc)
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/camera/motion")
async def api_camera_motion(request: Request):
    """Bewegungserkennung einer einzelnen Kamera aktivieren oder deaktivieren
    (Pro-Kamera-Einstellung, unabhängig vom System-weiten Scharf/Unscharf-Status)."""
    if _blink is None:
        raise HTTPException(status_code=401, detail="Nicht eingeloggt")

    body      = await request.json()
    cam_name  = body.get("camera", "")
    enable    = bool(body.get("enable", True))

    camera = None
    for sync in _blink.sync.values():
        if cam_name in sync.cameras:
            camera = sync.cameras[cam_name]
            break

    if camera is None:
        raise HTTPException(status_code=404, detail=f"Kamera '{cam_name}' nicht gefunden")

    try:
        await camera.async_arm(enable)
        # Lokalen Zustand sofort aktualisieren, damit die UI ohne Verzögerung stimmt
        camera.motion_enabled = enable
        log.info("Bewegungserkennung für '%s': %s", cam_name, "aktiviert" if enable else "deaktiviert")
        return JSONResponse({"ok": True, "camera": cam_name, "motion_enabled": enable})
    except Exception as exc:
        log.error("Fehler beim Umschalten der Bewegungserkennung für '%s': %s", cam_name, exc)
        raise HTTPException(status_code=500, detail=str(exc))


# ── Video-Proxy ───────────────────────────────

async def _proxy_stream(blink_path: str, content_type: str):
    """Streamt Blink-Mediendaten durch den lokalen Server."""
    if _blink is None:
        raise HTTPException(status_code=401, detail="Nicht eingeloggt")

    from blinkpy.api import http_get
    base = _blink.urls.base_url if _blink.urls else "https://rest-prod.immedia-semi.com"
    url  = base + blink_path if blink_path.startswith("/") else blink_path

    response = await http_get(_blink, url, stream=True, json=False)
    if response is None or response.status != 200:
        raise HTTPException(status_code=502, detail="Blink API Fehler")

    async def generator():
        async for chunk in response.content.iter_chunked(65536):
            yield chunk

    return StreamingResponse(generator(), media_type=content_type)


@app.get("/proxy/local")
async def proxy_local(clip_id: int, sync: str, request: Request):
    """
    Streamt einen Clip aus dem lokalen Sync-Module-Speicher.
    Unterstützt Range-Requests (erforderlich für Safari/iOS).
    """
    if _blink is None:
        raise HTTPException(status_code=401)
    sync_module = _blink.sync.get(sync)
    if sync_module is None:
        raise HTTPException(status_code=404, detail=f"Sync Module '{sync}' nicht gefunden")

    manifest = sync_module._local_storage.get("manifest", set())
    item = next((i for i in manifest if i.id == clip_id), None)
    if item is None:
        raise HTTPException(status_code=404, detail=f"Clip {clip_id} nicht im Manifest")

    try:
        await item.prepare_download(_blink)
        manifest_id = sync_module._local_storage.get("last_manifest_id")
        url = _blink.urls.base_url + item.url(manifest_id)
        from blinkpy.api import http_get
        response = await http_get(_blink, url, stream=False, json=False)
        if response is None or response.status != 200:
            raise HTTPException(status_code=502, detail="Clip konnte nicht geladen werden")

        data = await response.read()
        return _range_response(data, request, "video/mp4")

    except HTTPException:
        raise
    except Exception as exc:
        log.error("Fehler beim Laden von Local-Storage-Clip %d: %s", clip_id, exc)
        raise HTTPException(status_code=500, detail=str(exc))


def _range_response(data: bytes, request: Request, content_type: str):
    """
    Gibt eine HTTP-Response mit Range-Request-Support zurück.
    Safari benötigt das für die <video>-Wiedergabe.
    """
    total = len(data)
    range_header = request.headers.get("range")

    base_headers = {
        "Accept-Ranges": "bytes",
        "Content-Type": content_type,
    }

    if range_header:
        # Range: bytes=START-END
        try:
            range_val = range_header.strip().replace("bytes=", "")
            start_str, end_str = range_val.split("-")
            start = int(start_str) if start_str else 0
            end   = int(end_str)   if end_str   else total - 1
            end   = min(end, total - 1)
            chunk = data[start:end + 1]
            headers = {
                **base_headers,
                "Content-Range":  f"bytes {start}-{end}/{total}",
                "Content-Length": str(len(chunk)),
            }
            return Response(content=chunk, status_code=206, headers=headers)
        except Exception:
            pass  # Ungültiger Range → vollständige Antwort

    # Vollständige Antwort
    return Response(
        content=data,
        status_code=200,
        headers={**base_headers, "Content-Length": str(total)},
    )


@app.get("/proxy/local/download")
async def proxy_local_download(clip_id: int, sync: str, filename: str = "clip.mp4"):
    """Download eines Local-Storage-Clips."""
    if _blink is None:
        raise HTTPException(status_code=401)
    sync_module = _blink.sync.get(sync)
    if sync_module is None:
        raise HTTPException(status_code=404)

    manifest = sync_module._local_storage.get("manifest", set())
    item = next((i for i in manifest if i.id == clip_id), None)
    if item is None:
        raise HTTPException(status_code=404)

    try:
        await item.prepare_download(_blink)
        manifest_id = sync_module._local_storage.get("last_manifest_id")
        url = _blink.urls.base_url + item.url(manifest_id)
        from blinkpy.api import http_get
        response = await http_get(_blink, url, json=False)
        if response is None or response.status != 200:
            raise HTTPException(status_code=502)
        data = await response.read()
        return Response(
            content=data,
            media_type="video/mp4",
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
                "Content-Length": str(len(data)),
            },
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


async def _refresh_manifest(sync_module) -> Optional[str]:
    """
    Lädt das lokale Manifest neu und liefert die aktuelle manifest_id.

    Das Sync Module erzeugt sein Manifest nach jeder Änderung (z.B. einem
    Löschvorgang) neu. Die in den Clip-Objekten gespeicherte manifest_id ist
    danach veraltet – Löschanfragen damit laufen ins Leere.
    """
    try:
        sync_module._local_storage["manifest"] = set()
        await sync_module.update_local_storage_manifest()
        return sync_module._local_storage.get("last_manifest_id")
    except Exception as exc:
        log.warning("Manifest-Refresh fehlgeschlagen: %s", exc)
        return sync_module._local_storage.get("last_manifest_id")


async def _delete_clip(sync_module, item, manifest_id) -> bool:
    """Löscht einen Clip mit der aktuellen manifest_id.

    max_retries=1, weil blinkpy sonst bis zu ~47 s pro Fehlversuch wartet.
    Wiederholungen mit frischem Manifest steuern wir selbst.
    """
    if manifest_id:
        item.url(manifest_id)  # aktualisiert item._manifest_id
    try:
        return await item.delete_video(_blink, max_retries=1)
    except Exception as exc:
        log.warning("Löschen von Clip %s fehlgeschlagen: %s", item.id, exc)
        return False


def _get_item(sync_name: str, clip_id: int):
    """Hilfsfunktion: Sync-Module und LocalStorageMediaItem anhand von IDs finden."""
    if _blink is None:
        raise HTTPException(status_code=401)
    sync_module = _blink.sync.get(sync_name)
    if sync_module is None:
        raise HTTPException(status_code=404, detail=f"Sync Module '{sync_name}' nicht gefunden")
    manifest = sync_module._local_storage.get("manifest", set())
    item = next((i for i in manifest if i.id == clip_id), None)
    if item is None:
        raise HTTPException(status_code=404, detail=f"Clip {clip_id} nicht im Manifest")
    return sync_module, item


@app.delete("/api/video")
async def api_delete_video(clip_id: int, sync: str):
    """Einzelnen Clip vom Sync Module löschen."""
    global _video_cache, _last_refresh
    sync_module, item = _get_item(sync, clip_id)
    try:
        manifest_id = sync_module._local_storage.get("last_manifest_id")
        success = await _delete_clip(sync_module, item, manifest_id)

        if not success:
            # Manifest-ID war vermutlich veraltet -> neu laden und einmal wiederholen
            log.info("Clip %d: Löschen fehlgeschlagen, Manifest wird neu geladen …", clip_id)
            manifest_id = await _refresh_manifest(sync_module)
            manifest = sync_module._local_storage.get("manifest", set())
            item = next((i for i in manifest if i.id == clip_id), None)
            if item is None:
                # Clip ist nicht mehr im Manifest -> bereits gelöscht
                _video_cache = [v for v in _video_cache if v.get("_clip_id") != clip_id]
                log.info("Clip %d war bereits gelöscht.", clip_id)
                return JSONResponse({"ok": True})
            success = await _delete_clip(sync_module, item, manifest_id)

        if not success:
            raise HTTPException(status_code=502, detail="Löschen fehlgeschlagen")

        _video_cache = [v for v in _video_cache if v.get("_clip_id") != clip_id]
        sync_module._local_storage["manifest"].discard(item)
        log.info("Clip %d gelöscht.", clip_id)
        return JSONResponse({"ok": True})
    except HTTPException:
        raise
    except Exception as exc:
        log.error("Fehler beim Löschen von Clip %d: %s", clip_id, exc)
        raise HTTPException(status_code=500, detail=str(exc))


# Zustand des Hintergrund-Löschvorgangs
_delete_job: Dict = {
    "running": False, "total": 0, "deleted": 0, "failed": 0,
    "finished": False, "error": None,
}
_delete_task: Optional[asyncio.Task] = None


async def _delete_all_worker():
    """Löscht alle Clips im Hintergrund – mit Manifest-Refresh zwischen den Runden."""
    global _video_cache, _last_refresh, _delete_job

    try:
        for sync_name, sync_module in _blink.sync.items():
            # Bis zu 5 Runden: nach jeder Runde Manifest neu laden, da sich die
            # manifest_id durch die Löschvorgänge ändert.
            for round_no in range(5):
                manifest_id = await _refresh_manifest(sync_module)
                items = sorted(sync_module._local_storage.get("manifest", set()),
                               key=lambda i: i.id)
                if not items:
                    break

                if round_no == 0:
                    _delete_job["total"] = len(items)
                    log.info("Massenlöschen '%s': %d Clips.", sync_name, len(items))
                else:
                    log.info("Massenlöschen '%s': Runde %d, %d Clips verbleiben.",
                             sync_name, round_no + 1, len(items))
                    _delete_job["total"] = _delete_job["deleted"] + len(items)

                round_deleted = 0
                for item in items:
                    ok = await _delete_clip(sync_module, item, manifest_id)
                    if ok:
                        sync_module._local_storage["manifest"].discard(item)
                        _delete_job["deleted"] += 1
                        round_deleted += 1
                    else:
                        # manifest_id vermutlich veraltet -> Runde abbrechen,
                        # Manifest neu laden und mit dem Rest weitermachen
                        log.info("Clip %s: Löschen fehlgeschlagen – Manifest wird erneuert.",
                                 item.id)
                        break
                    await asyncio.sleep(0.4)  # Sync Module nicht überfahren

                if round_deleted == 0:
                    # Keine Fortschritte mehr -> abbrechen
                    _delete_job["failed"] = len(items)
                    log.warning("Massenlöschen '%s': keine Fortschritte mehr, %d Clips übrig.",
                                sync_name, len(items))
                    break

        _video_cache  = []
        _last_refresh = None
        log.info("Massenlöschen fertig: %d gelöscht, %d fehlgeschlagen.",
                 _delete_job["deleted"], _delete_job["failed"])

    except Exception as exc:
        log.error("Massenlöschen abgebrochen: %s", exc)
        _delete_job["error"] = str(exc)
        await handle_possible_auth_error(exc)
    finally:
        _delete_job["running"]  = False
        _delete_job["finished"] = True


@app.delete("/api/videos/all")
async def api_delete_all_videos():
    """Startet das Löschen aller Clips im Hintergrund und kehrt sofort zurück.

    Bei vielen Clips dauert der Vorgang mehrere Minuten – würde er innerhalb der
    HTTP-Anfrage laufen, liefe diese in den Timeout.
    """
    global _delete_task, _delete_job
    if _blink is None:
        raise HTTPException(status_code=401)

    if _delete_job["running"]:
        return JSONResponse({"ok": True, "already_running": True, **_delete_job})

    _delete_job = {
        "running": True, "total": 0, "deleted": 0, "failed": 0,
        "finished": False, "error": None,
    }
    _delete_task = asyncio.create_task(_delete_all_worker())
    return JSONResponse({"ok": True, "started": True})


@app.get("/api/diag")
async def api_diag():
    """
    Übersicht über das, was die App tatsächlich sieht: welche Kameras im
    System sind, wie viele Clips je Kamera und Tag im lokalen Manifest
    stehen und wie weit die Analyse ist. Zum Abgleich mit der Blink-App.
    """
    if _blink is None:
        raise HTTPException(status_code=401, detail="Nicht eingeloggt")

    syncs = []
    for sync_name, sync in _blink.sync.items():
        manifest = sync._local_storage.get("manifest", set())
        syncs.append({
            "name": sync_name,
            "local_storage": bool(sync.local_storage),
            "manifest_id": sync._local_storage.get("last_manifest_id"),
            "clips_im_manifest": len(manifest),
            "kameras": [
                {
                    "name": n,
                    "typ": getattr(c, "camera_type", "?"),
                    "speichert_lokal": getattr(c, "camera_type", "") not in ("mini", "doorbell"),
                }
                for n, c in sync.cameras.items()
            ],
        })

    # Clips je Kamera und Tag, dazu Analysestand
    per_cam: Dict[str, Dict] = {}
    heute = datetime.now(timezone.utc).astimezone(DISPLAY_TZ).strftime("%d.%m.%Y")
    for v in _video_cache:
        cam = v.get("device_name", "?")
        tag = (v.get("_ts_display") or "")[:10]
        e = per_cam.setdefault(cam, {"clips_gesamt": 0, "heute": 0,
                                     "analysiert": 0, "mit_katze": 0,
                                     "fehlgeschlagen": 0, "offen": 0})
        e["clips_gesamt"] += 1
        if tag == heute:
            e["heute"] += 1
        det = _cat_store.get(v.get("_clip_id")) if _cat_store else None
        if det is None:
            e["offen"] += 1
        else:
            e["analysiert"] += 1
            if det.get("error"):
                e["fehlgeschlagen"] += 1
            elif det.get("cats", 0) > 0:
                e["mit_katze"] += 1

    # Die zehn jüngsten Clips im Klartext – direkt mit der App vergleichbar
    neueste = [
        {
            "zeit": v.get("_ts_display"),
            "kamera": v.get("device_name"),
            "clip_id": v.get("_clip_id"),
            "analyse": (lambda d: "offen" if d is None
                        else (f"{d['cats']} Katze(n), {d.get('confidence', 0):.2f}"
                              if d.get("cats", 0) else "keine Katze"))(
                _cat_store.get(v.get("_clip_id")) if _cat_store else None),
        }
        for v in _video_cache[:10]
    ]

    # Rohes Manifest vom Sync Module holen und gegen die Namenstabelle halten.
    # blinkpy übernimmt nur Clips, deren Kameraname dort steht – alle anderen
    # verwirft es stillschweigend. Nach einer Umbenennung tragen ältere Clips
    # noch den alten Namen und verschwinden damit unbemerkt.
    roh = {}
    try:
        from blinkpy import api as blink_api
        for sync_name, sync in _blink.sync.items():
            if not sync.local_storage:
                continue
            r1 = await blink_api.request_local_storage_manifest(
                _blink, sync.network_id, sync.sync_id)
            await blink_api.wait_for_command(_blink, r1)
            r2 = await blink_api.get_local_storage_manifest(
                _blink, sync.network_id, sync.sync_id, r1.get("id"))
            clips = (r2 or {}).get("clips", [])

            bekannt = dict(sync._names_table)
            zaehler: Dict[str, Dict] = {}
            for c in clips:
                n = c.get("camera_name", "?")
                e = zaehler.setdefault(n, {"anzahl": 0, "uebernommen": n in bekannt,
                                           "juengster": "", "aeltester": ""})
                e["anzahl"] += 1
                ts = c.get("created_at", "")
                if not e["juengster"] or ts > e["juengster"]:
                    e["juengster"] = ts
                if not e["aeltester"] or ts < e["aeltester"]:
                    e["aeltester"] = ts

            roh[sync_name] = {
                "clips_laut_sync_module": len(clips),
                "namenstabelle": bekannt,
                "je_name_im_manifest": zaehler,
                "verworfen": sum(v["anzahl"] for v in zaehler.values()
                                 if not v["uebernommen"]),
            }
    except Exception as exc:
        roh = {"fehler": str(exc)}

    dauer = time.time() - _analyse["seit"] if _analyse.get("seit") else 0
    je_clip = (dauer / _analyse["fertig"]) if _analyse.get("fertig") else 0
    noch = _analyse["offen"] - _analyse["fertig"]
    return JSONResponse({
        "analyse": {
            **{k: v for k, v in _analyse.items() if k != "seit"},
            "sekunden_je_clip": round(je_clip, 1) if je_clip else None,
            "restzeit_minuten": round(noch * je_clip / 60) if (je_clip and noch > 0) else 0,
        },
        "zeitzone": str(DISPLAY_TZ) if DISPLAY_TZ else "Systemzeit",
        "clips_im_cache": len(_video_cache),
        "sync_module": syncs,
        "je_kamera": per_cam,
        "neueste_clips": neueste,
        "rohes_manifest": roh,
        "hinweis": "'verworfen' > 0 bedeutet: Das Sync Module meldet Clips unter "
                   "einem Kameranamen, den blinkpy nicht kennt (z.B. nach einer "
                   "Umbenennung). Diese Clips erscheinen nicht im Dashboard.",
    })


@app.get("/api/cats")
async def api_cats(limit: int = 20):
    """
    Letzte Katzensichtungen. Praktisch zum Abfragen aus Domoticz oder
    anderen Systemen, unabhängig von der Push-Meldung.
    """
    if _cat_store is None:
        return JSONResponse({"enabled": False, "detections": []})

    out = []
    for v in _video_cache[:limit]:
        det = _cat_store.get(v.get("_clip_id"))
        if det and det.get("cats", 0) > 0:
            out.append({
                "clip_id":    v.get("_clip_id"),
                "camera":     det.get("camera", v.get("device_name")),
                "cats":       det["cats"],
                "confidence": det.get("confidence", 0),
                "created_at": det.get("created_at", v.get("_ts_display")),
            })

    latest = out[0] if out else None
    return JSONResponse({
        "enabled": True,
        "model_ready": bool(_cat_detector and _cat_detector.available),
        "latest": latest,
        "detections": out,
    })


@app.get("/api/cats/test")
async def api_cats_test(clip_id: Optional[int] = None, nr: int = 1,
                        kamera: str = "", sync: str = "", frames: int = 12):
    """
    Untersucht einen einzelnen Clip und zeigt, was dabei passiert –
    inklusive mehrerer Schwellwerte. Zur Klärung, warum ein Clip mit
    sichtbarer Katze als leer gilt.
    """
    if _cat_detector is None:
        raise HTTPException(status_code=404, detail="Katzenerkennung ist abgeschaltet")
    if _blink is None:
        raise HTTPException(status_code=401)

    v = _clip_waehlen(clip_id, nr, kamera)

    sync_module = _blink.sync.get(sync or v.get("_sync_name", ""))
    item = v.get("_item")
    if sync_module is None or item is None:
        raise HTTPException(status_code=404, detail="Clip nicht abrufbar")

    data = await _fetch_clip_bytes(sync_module, item)
    if not data:
        raise HTTPException(status_code=502, detail="Clip konnte nicht geladen werden")

    # Mit eigenem Modell genügt ein schlanker Durchlauf: Es erkennt die
    # Tiere unmittelbar, ohne Feldzerlegung und ohne Schwellwertreihe.
    # Die ausführliche Variante darunter stammt aus der Zeit des
    # allgemeinen Modells und braucht auf der CPU mehrere Minuten.
    if _cat_detector is not None and _cat_detector.ist_eigenes:
        import time as _zeit
        t0 = _zeit.time()
        async with _cat_lock:
            r = await asyncio.to_thread(_eigenes_modell_auswerten, data, None, "")
        dauer = _zeit.time() - t0
        return JSONResponse({
            "clip_id": v.get("_clip_id"),
            "kamera": v.get("device_name"),
            "zeit": v.get("_ts_display"),
            "groesse_kb": round(len(data) / 1024),
            "modell": CAT_MODELL,
            "dauer_sekunden": round(dauer, 1),
            "je_bild_ms": round(dauer * 1000 / max(1, r.get("frames_checked", 1))),
            "ergebnis": r,
        })

    # Bewegungsauswertung – das eingestellte Hauptverfahren
    bewegung = {}
    if _cat_motion is not None:
        async with _cat_lock:
            bewegung = await asyncio.to_thread(
                _cat_motion.analyze_video, data, 40, None, "",
                _cat_detector if MOT_PERSONENFILTER else None)

    original = _cat_detector.confidence
    versuche = {}
    try:
        for schwelle in (0.5, 0.35, 0.25, 0.15, 0.10):
            _cat_detector.confidence = schwelle
            async with _cat_lock:
                r = await asyncio.to_thread(
                    _cat_detector.analyze_video, data, frames, None, "",
                    CAT_TILES,
                )
            versuche[f"{schwelle:.2f}"] = {
                "katzen": r.get("cats", 0),
                "konfidenz": r.get("confidence", 0),
                "bilder_geprueft": r.get("frames_checked", 0),
                "bilder_mit_katze": r.get("frames_with_cats", 0),
                "fehler": r.get("error"),
            }
        # Gegenprobe: Werden überhaupt Objekte gefunden? Hunde und Menschen
        # zeigen, ob die Erkennung grundsätzlich arbeitet.
        gegenprobe = {}
        import tempfile, cv2
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
            f.write(data); tmp = f.name
        try:
            cap = cv2.VideoCapture(tmp)
            ok, frame = cap.read()
            for _ in range(10):
                cap.read()
            ok2, frame2 = cap.read()
            cap.release()
            _cat_detector.confidence = 0.20
            for name, cls in (("person", 0), ("hund", 16), ("vogel", 14), ("katze", 15)):
                n = 0
                for fr in (frame, frame2):
                    if fr is not None:
                        n = max(n, len(_cat_detector.detect_tiled(fr, want_class=cls)))
                gegenprobe[name] = n
            if frame is not None:
                gegenprobe["bildgroesse"] = f"{frame.shape[1]}x{frame.shape[0]}"
        finally:
            try:
                os.unlink(tmp)
            except OSError:
                pass
    finally:
        _cat_detector.confidence = original

    return JSONResponse({
        "clip_id": clip_id,
        "kamera": v.get("device_name"),
        "zeit": v.get("_ts_display"),
        "groesse_kb": round(len(data) / 1024),
        "verfahren": CAT_METHOD,
        "bewegung": bewegung,
        "je_schwellwert": versuche,
        "gegenprobe_bei_0.20": gegenprobe,
        "hinweis": "'bewegung' ist das Hauptverfahren; die Schwellwerte "
                   "darunter betreffen nur die Objekterkennung, die aus dieser "
                   "Kamerahöhe kaum eine Katze findet.",
    })



def _clip_waehlen(clip_id: Optional[int], nr: int, kamera: str):
    """
    Sucht den gemeinten Clip. Ohne clip_id den n-jüngsten (nr=1 = neuester),
    wahlweise auf eine Kamera eingegrenzt. Manifest-IDs wechseln bei einem
    Neustart, deshalb ist die Position der verlässlichere Zugriff.
    """
    if clip_id is not None:
        v = next((x for x in _video_cache if x.get("_clip_id") == clip_id), None)
        if v is None:
            raise HTTPException(
                status_code=404,
                detail=f"Clip {clip_id} nicht im Cache. Die IDs wechseln bei "
                       f"einem Neustart – ohne clip_id wird der neueste Clip "
                       f"genommen, mit nr=2 der zweitneueste.")
        return v

    kandidaten = [x for x in _video_cache
                  if not kamera or kamera.lower() in (x.get("device_name") or "").lower()]
    if not kandidaten:
        raise HTTPException(status_code=404,
                            detail=f"Keine Clips{' für ' + kamera if kamera else ''} im Cache")
    if nr < 1 or nr > len(kandidaten):
        raise HTTPException(status_code=404,
                            detail=f"nr={nr} liegt außerhalb (1…{len(kandidaten)})")
    return kandidaten[nr - 1]


@app.get("/api/cats/frames")
async def api_cats_frames(clip_id: Optional[int] = None, nr: int = 1,
                          kamera: str = "", sync: str = "", frames: int = 9,
                          schwelle: float = 0.10, felder: str = ""):
    """
    Gibt die untersuchten Bilder eines Clips als ein JPEG zurück – als
    Raster, mit allen gefundenen Objekten beschriftet. Damit lässt sich
    sehen, was die Erkennung sieht, statt es zu erraten.
    """
    if _cat_detector is None:
        raise HTTPException(status_code=404, detail="Katzenerkennung ist abgeschaltet")
    if _blink is None:
        raise HTTPException(status_code=401)

    v = _clip_waehlen(clip_id, nr, kamera)
    sync_module = _blink.sync.get(sync or v.get("_sync_name", ""))
    item = v.get("_item")
    if sync_module is None or item is None:
        raise HTTPException(status_code=404, detail="Clip nicht abrufbar")
    data = await _fetch_clip_bytes(sync_module, item)
    if not data:
        raise HTTPException(status_code=502, detail="Clip konnte nicht geladen werden")

    aufteilung = felder or CAT_TILES

    def _bauen() -> bytes:
        import tempfile, cv2, numpy as np, math
        # Interessante Klassen: Tiere und Menschen
        if _cat_detector is not None and _cat_detector.ist_eigenes:
            klassen = {k: v.upper() if k <= 1 else v
                       for k, v in KLASSEN_NAMEN.items()}
        else:
            klassen = {0: "Person", 14: "Vogel", 15: "KATZE", 16: "Hund",
                       17: "Pferd", 20: "Schaf", 21: "Kuh"}
        alt = _cat_detector.confidence
        _cat_detector.confidence = schwelle
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
                f.write(data); tmp = f.name
            cap = cv2.VideoCapture(tmp)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            step = max(1, total // (frames + 1)) if total > 0 else 8
            # Bewegungsfunde vorab bestimmen, um sie einzeichnen zu können
            bewegt = {}
            if _cat_motion is not None and not (
                    _cat_detector is not None and _cat_detector.ist_eigenes):
                mr = _cat_motion.analyze_video(
                    data, 40, None, "",
                    _cat_detector if MOT_PERSONENFILTER else None)
                for st in mr.get("stellen", []):
                    bewegt.setdefault(st["bild"], []).append(st)

            kacheln, i, n = [], 0, 0
            while n < frames:
                ok, fr = cap.read()
                if not ok or fr is None:
                    break
                if i % step == 0:
                    n += 1
                    for cls, name in klassen.items():
                        if _cat_detector.ist_eigenes:
                            # Eigenes Modell: direkt, ohne Felder
                            treffer = _cat_detector.detect_in_image(fr, want_class=cls)
                        elif aufteilung and aufteilung.lower() not in ("aus", "off", "0"):
                            try:
                                sp, _, ze = aufteilung.lower().partition("x")
                                treffer = _cat_detector.detect_tiled(
                                    fr, want_class=cls,
                                    spalten=int(sp), zeilen=int(ze))
                            except (ValueError, TypeError):
                                treffer = _cat_detector.detect_tiled(fr, want_class=cls)
                        else:
                            treffer = _cat_detector.detect_in_image(fr, want_class=cls)
                        for conf, x1, y1, x2, y2 in treffer:
                            farbe = (0, 220, 0) if cls == 15 else (0, 160, 255)
                            cv2.rectangle(fr, (x1, y1), (x2, y2), farbe, 3)
                            cv2.putText(fr, f"{name} {conf:.2f}", (x1, max(18, y1 - 8)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, farbe, 2)
                    # Bildnummer und Helligkeit einblenden: zeigt dunkle
                    # oder leere Bilder auf den ersten Blick.
                    for st in bewegt.get(i, []):
                        cv2.rectangle(fr, (st["x"], st["y"]),
                                      (st["x"] + st["b"], st["y"] + st["h"]),
                                      (255, 0, 255), 3)
                        cv2.putText(fr, "BEWEGUNG", (st["x"], max(18, st["y"] - 8)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)
                    hell = int(fr.mean())
                    cv2.putText(fr, f"#{i}  Helligkeit {hell}", (10, fr.shape[0] - 12),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    kacheln.append(cv2.resize(fr, (480, 270)))
                i += 1
            cap.release()
            if not kacheln:
                return b""
            spalten = 3
            zeilen = math.ceil(len(kacheln) / spalten)
            blatt = np.zeros((zeilen * 270, spalten * 480, 3), np.uint8)
            for k, bild in enumerate(kacheln):
                zy, zx = divmod(k, spalten)
                blatt[zy * 270:(zy + 1) * 270, zx * 480:(zx + 1) * 480] = bild
            ok, buf = cv2.imencode(".jpg", blatt, [cv2.IMWRITE_JPEG_QUALITY, 85])
            return buf.tobytes() if ok else b""
        finally:
            _cat_detector.confidence = alt
            if tmp:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass

    async with _cat_lock:
        jpg = await asyncio.to_thread(_bauen)
    if not jpg:
        raise HTTPException(status_code=502, detail="Kein Bild lesbar")
    return Response(content=jpg, media_type="image/jpeg", headers={
        "Cache-Control": "no-store",
        "X-Clip": f"{v.get('device_name')} {v.get('_ts_display')} "
                  f"id={v.get('_clip_id')}",
    })


def _ist_nachtaufnahme(bild) -> bool:
    """Infrarotaufnahmen sind durchgehend unbunt."""
    try:
        import cv2
        hsv = cv2.cvtColor(bild, cv2.COLOR_BGR2HSV)
        return float(hsv[:, :, 1].mean()) <= 25
    except Exception:
        return False


async def _kandidaten_sammeln(max_clips: int, je_clip: int) -> None:
    """
    Durchsucht gespeicherte Clips nach Kandidaten für das Training.

    Bewusst empfindlicher eingestellt als die laufende Erkennung: Ein
    Vorschlag zu viel kostet einen Tastendruck, ein übersehener kostet ein
    Trainingsbild. Gegenbeispiele – Gras, Möbel, leere Terrasse – sind
    ausdrücklich erwünscht, denn ohne sie meldet das fertige Modell später
    jeden Grasbusch.
    """
    from catdetect import MotionDetector
    sucher = MotionDetector(
        min_flaeche=200, min_strecke=10, min_regung=1.5,
        min_bodenanteil=0.15, min_frames=2, max_buntanteil=1.0,
    )
    clips = list(_video_cache)[:max_clips]
    _sammel_job.update({"laeuft": True, "fertig": 0, "gesamt": len(clips),
                        "neu": 0, "meldung": "läuft"})
    try:
        import cv2, tempfile
        for v in clips:
            if not _sammel_job["laeuft"]:
                break
            try:
                sync_module = _blink.sync.get(v.get("_sync_name", ""))
                item = v.get("_item")
                if sync_module is None or item is None:
                    continue
                data = await _fetch_clip_bytes(sync_module, item)
                if not data:
                    continue

                def _arbeiten(daten: bytes, kamera: str, clip_id) -> int:
                    r = sucher.analyze_video(daten)
                    stellen = r.get("stellen", [])[:je_clip]
                    if not stellen:
                        return 0
                    with tempfile.NamedTemporaryFile(suffix=".mp4",
                                                     delete=False) as f:
                        f.write(daten); tmp = f.name
                    try:
                        cap = cv2.VideoCapture(tmp)
                        bilder = []
                        while len(bilder) < 40:
                            ok, fr = cap.read()
                            if not ok:
                                break
                            bilder.append(fr)
                        cap.release()
                        n = 0
                        for st in stellen:
                            nr = min(st["bild"], len(bilder) - 1)
                            if nr < 0:
                                continue
                            # Zwei Nachbarbilder mitnehmen: Bei langer
                            # Belichtung ist ein laufendes Tier auf einem
                            # Einzelbild verwischt.
                            nachbarn = [bilder[k] for k in
                                        (max(0, nr - 4), min(len(bilder) - 1, nr + 4))
                                        if 0 <= k < len(bilder)]
                            if _training.aufnehmen(
                                    bilder[nr], kamera, f"{clip_id}_{nr}",
                                    (st["x"], st["y"], st["b"], st["h"]),
                                    nacht=_ist_nachtaufnahme(bilder[nr]),
                                    folge=[bilder[nr]] + nachbarn):
                                n += 1
                        return n
                    finally:
                        try:
                            os.unlink(tmp)
                        except OSError:
                            pass

                async with _cat_lock:
                    neu = await asyncio.to_thread(
                        _arbeiten, data, v.get("device_name", ""),
                        v.get("_clip_id"))
                _sammel_job["neu"] += neu
            except Exception as exc:
                log.debug("Clip übersprungen: %s", exc)
            finally:
                _sammel_job["fertig"] += 1
        _sammel_job["meldung"] = "fertig"
    finally:
        _sammel_job["laeuft"] = False


@app.post("/api/training/sammeln")
async def api_training_sammeln(max_clips: int = 200, je_clip: int = 2):
    """Startet die Suche nach Trainingskandidaten in den vorhandenen Clips."""
    if _training is None:
        raise HTTPException(status_code=404, detail="Trainingsteil nicht bereit")
    if _sammel_job["laeuft"]:
        return JSONResponse({"laeuft": True, **_sammel_job})
    asyncio.create_task(_kandidaten_sammeln(max_clips, je_clip))
    return JSONResponse({"gestartet": True, "clips": min(max_clips, len(_video_cache))})


@app.get("/api/training/stand")
async def api_training_stand():
    if _training is None:
        raise HTTPException(status_code=404, detail="Trainingsteil nicht bereit")
    return JSONResponse({"sammeln": dict(_sammel_job), "vlm": dict(_vlm_job),
                         **_training.stand()})


@app.get("/treffer", response_class=HTMLResponse)
async def seite_treffer(request: Request):
    if not is_logged_in():
        return RedirectResponse("/", status_code=302)
    return templates.TemplateResponse(request=request, name="treffer.html",
                                      context={})


@app.get("/training", response_class=HTMLResponse)
async def seite_training(request: Request):
    if not is_logged_in():
        return RedirectResponse("/", status_code=302)
    return templates.TemplateResponse(request=request, name="training.html",
                                      context={})


async def _vorbeschriften(grenze: int) -> None:
    """Lässt das lokale Vision-Modell die offenen Kandidaten einordnen."""
    from training import Vorbeschrifter
    import cv2

    v = Vorbeschrifter(VLM_URL, VLM_MODELL)
    offen = _training.offen()[:grenze]
    _vlm_job.update({"laeuft": True, "fertig": 0, "gesamt": len(offen),
                     "fehler": 0, "meldung": "läuft"})
    try:
        for kennung in offen:
            if not _vlm_job["laeuft"]:
                break
            eintrag = _training.eintrag(kennung)
            if eintrag is None:
                continue
            pfad = _training.bilder_dir / eintrag["bild"]
            bild = await asyncio.to_thread(cv2.imread, str(pfad))
            if bild is None:
                _vlm_job["fehler"] += 1
                _vlm_job["fertig"] += 1
                continue
            x, y, w, h = eintrag.get("rahmen") or eintrag["vorschlag"]
            folge = await asyncio.to_thread(_training.folge_laden, kennung)
            antwort = await asyncio.to_thread(v.fragen, bild, (x, y, w, h), folge)
            if antwort.get("fehler"):
                _vlm_job["fehler"] += 1
                if _vlm_job["fehler"] <= 3:
                    log.warning("Vision-Modell: %s", antwort["fehler"])
                if _vlm_job["fehler"] > 10 and _vlm_job["fertig"] < 15:
                    _vlm_job["meldung"] = (f"abgebrochen – {VLM_URL} antwortet "
                                           f"nicht wie erwartet: "
                                           f"{antwort['fehler'][:120]}")
                    break
            else:
                _training.vorschlag_merken(kennung, antwort.get("klasse"),
                                           antwort.get("sicher", False),
                                           antwort.get("roh", ""))
            _vlm_job["fertig"] += 1
        if not _vlm_job["meldung"].startswith("abgebrochen"):
            _vlm_job["meldung"] = "fertig"
    finally:
        _vlm_job["laeuft"] = False


@app.post("/api/training/vorbeschriften")
async def api_training_vorbeschriften(grenze: int = 500):
    if _training is None:
        raise HTTPException(status_code=404, detail="Trainingsteil nicht bereit")
    if _vlm_job["laeuft"]:
        return JSONResponse({"laeuft": True, **_vlm_job})
    offen = len(_training.offen())
    if not offen:
        return JSONResponse({"gestartet": False,
                             "hinweis": "Keine offenen Kandidaten – erst sammeln."})
    asyncio.create_task(_vorbeschriften(grenze))
    return JSONResponse({"gestartet": True, "kandidaten": min(grenze, offen),
                         "modell": VLM_MODELL, "adresse": VLM_URL})


@app.post("/api/training/abbrechen")
async def api_training_abbrechen():
    _sammel_job["laeuft"] = False
    _vlm_job["laeuft"] = False
    return JSONResponse({"ok": True})


@app.get("/api/training/naechster")
async def api_training_naechster():
    """Nächster zu prüfender Kandidat – die zweifelhaften zuerst."""
    if _training is None:
        raise HTTPException(status_code=404, detail="Trainingsteil nicht bereit")
    offen = _training.zu_pruefen()
    if not offen:
        return JSONResponse({"fertig": True, **_training.stand()})
    kennung = offen[0]
    e = _training.eintrag(kennung)
    return JSONResponse({
        "kennung": kennung,
        "bild": f"/api/training/bild/{kennung}",
        "rahmen": e.get("rahmen") or e["vorschlag"],
        "vorschlag": e.get("auto"),
        "sicher": e.get("auto_sicher"),
        "begruendung": e.get("auto_roh", ""),
        "kamera": e.get("kamera"),
        "nacht": e.get("nacht"),
        "verbleibend": len(offen),
    })


@app.get("/api/training/bild/{kennung}")
async def api_training_bild(kennung: str):
    if _training is None:
        raise HTTPException(status_code=404)
    e = _training.eintrag(kennung)
    if e is None:
        raise HTTPException(status_code=404)
    pfad = _training.bilder_dir / e["bild"]
    if not pfad.exists():
        raise HTTPException(status_code=404)
    return FileResponse(str(pfad), media_type="image/jpeg")


@app.post("/api/training/beschriften")
async def api_training_beschriften(request: Request):
    if _training is None:
        raise HTTPException(status_code=404, detail="Trainingsteil nicht bereit")
    daten = await request.json()
    kennung = daten.get("kennung")
    if not kennung:
        raise HTTPException(status_code=400, detail="kennung nötig")

    if "objekte" in daten:
        # Mehrere Tiere im Bild – jedes mit eigener Klasse und eigenem Rahmen
        if not _training.beschriften_mehrere(kennung, daten["objekte"] or []):
            raise HTTPException(status_code=404, detail="Unbekannter Kandidat")
    else:
        klasse = daten.get("klasse")
        if klasse is None:
            raise HTTPException(status_code=400, detail="klasse oder objekte nötig")
        if not _training.beschriften(kennung, int(klasse), daten.get("rahmen")):
            raise HTTPException(status_code=404, detail="Unbekannter Kandidat")
    return JSONResponse({"ok": True, **_training.stand()})


@app.post("/api/training/zuruecksetzen")
async def api_training_zuruecksetzen(was: str = "pruefungen"):
    """Beschriftungen verwerfen – siehe Trainingsdaten.zuruecksetzen."""
    if _training is None:
        raise HTTPException(status_code=404, detail="Trainingsteil nicht bereit")
    if was not in ("pruefungen", "vorschlaege", "uebersprungene", "alles"):
        raise HTTPException(
            status_code=400,
            detail="was: pruefungen | vorschlaege | uebersprungene | alles")
    return JSONResponse(await asyncio.to_thread(_training.zuruecksetzen, was))


@app.post("/api/training/export")
async def api_training_export():
    if _training is None:
        raise HTTPException(status_code=404, detail="Trainingsteil nicht bereit")
    ziel = DATA_DIR / "training" / "datensatz.zip"
    ergebnis = await asyncio.to_thread(_training.exportieren, ziel)
    return JSONResponse(ergebnis)


@app.get("/api/training/datensatz.zip")
async def api_training_datensatz():
    pfad = DATA_DIR / "training" / "datensatz.zip"
    if not pfad.exists():
        raise HTTPException(status_code=404,
                            detail="Noch nicht erzeugt – erst /api/training/export")
    return FileResponse(str(pfad), media_type="application/zip",
                        filename="katzen_datensatz.zip")


@app.get("/api/katzennamen")
async def api_katzennamen():
    """Wie die Klassen heißen – für die Beschriftung der Oberflächen."""
    return JSONResponse({str(k): v for k, v in KLASSEN_NAMEN.items()})


@app.get("/api/cats/treffer")
async def api_cats_treffer(limit: int = 300, nur_offen: bool = False):
    """
    Alle erkannten Katzen mit gespeichertem Ausschnitt, neueste zuerst.
    Grundlage für die Übersichtsseite, auf der sich die Erkennung
    beurteilen lässt, ohne jeden Clip einzeln zu öffnen.
    """
    if _cat_store is None:
        raise HTTPException(status_code=404, detail="Erkennung nicht aktiv")
    liste = []
    for v in _video_cache:
        det = _cat_store.get(v.get("_clip_id"))
        if not det or not det.get("cats"):
            continue
        kennung = f"{(v.get('device_name') or '').replace(' ', '_')}_{v.get('_clip_id')}"
        urteil = (det.get("urteil") if isinstance(det, dict) else None)
        if nur_offen and urteil:
            continue
        liste.append({
            "clip_id": v.get("_clip_id"),
            "kamera": v.get("device_name"),
            "zeit": v.get("_ts_display"),
            "anzahl": det.get("cats"),
            "welche": det.get("welche") or [],
            "konfidenz": det.get("confidence"),
            "ausschnitt": f"/api/cats/ausschnitt/{kennung}",
            "urteil": urteil,
        })
        if len(liste) >= limit:
            break
    richtig = sum(1 for x in liste if x["urteil"] == "richtig")
    falsch = sum(1 for x in liste if x["urteil"] == "falsch")
    return JSONResponse({
        "treffer": liste,
        "gesamt": len(liste),
        "beurteilt": richtig + falsch,
        "richtig": richtig,
        "falsch": falsch,
        "quote": round(100 * richtig / (richtig + falsch)) if (richtig + falsch) else None,
    })


@app.get("/api/cats/ausschnitt/{kennung}")
async def api_cats_ausschnitt(kennung: str):
    pfad = CROPS_DIR / f"{kennung}.jpg"
    if not pfad.exists():
        raise HTTPException(status_code=404)
    return FileResponse(str(pfad), media_type="image/jpeg")


@app.post("/api/cats/urteil")
async def api_cats_urteil(request: Request):
    """Hält fest, ob ein Treffer richtig war – als Grundlage für die Quote."""
    if _cat_store is None:
        raise HTTPException(status_code=404, detail="Erkennung nicht aktiv")
    daten = await request.json()
    clip_id = daten.get("clip_id")
    urteil = daten.get("urteil")
    if urteil not in ("richtig", "falsch", None):
        raise HTTPException(status_code=400, detail="urteil: richtig | falsch")
    det = _cat_store.get(clip_id)
    if det is None:
        raise HTTPException(status_code=404, detail="Unbekannter Clip")
    det["urteil"] = urteil
    _cat_store.put(clip_id, det)
    return JSONResponse({"ok": True})


@app.post("/api/cats/fehler_uebernehmen")
async def api_cats_fehler_uebernehmen():
    """
    Übernimmt alle als falsch markierten Treffer als Gegenbeispiele in die
    Trainingsdaten.

    Das schließt den Kreis: Was das Modell fälschlich für eine Katze hält,
    ist genau das Bild, das ihm beim Training gefehlt hat. Als Gegenbeispiel
    beschriftet und nachtrainiert, macht es denselben Fehler nicht wieder.
    Die Bilder werden sofort als „nichts“ beschriftet und geprüft markiert –
    du hast sie ja bereits beurteilt.
    """
    if _cat_store is None or _training is None:
        raise HTTPException(status_code=404, detail="Nicht bereit")

    import cv2, tempfile
    uebernommen, uebersprungen = 0, 0
    for v in list(_video_cache):
        det = _cat_store.get(v.get("_clip_id"))
        if not det or det.get("urteil") != "falsch":
            continue
        if det.get("ins_training"):
            uebersprungen += 1
            continue
        try:
            sync_module = _blink.sync.get(v.get("_sync_name", ""))
            item = v.get("_item")
            if sync_module is None or item is None:
                continue
            data = await _fetch_clip_bytes(sync_module, item)
            if not data:
                continue

            def _ablegen(daten: bytes, kamera: str, clip_id) -> int:
                with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
                    f.write(daten); tmp = f.name
                try:
                    cap = cv2.VideoCapture(tmp)
                    bilder = []
                    while len(bilder) < 40:
                        ok, fr = cap.read()
                        if not ok:
                            break
                        bilder.append(fr)
                    cap.release()
                    if not bilder:
                        return 0
                    # Zwei Bilder reichen; mehr vom selben Fehlgriff bringt
                    # dem Training nichts und verzerrt die Mischung.
                    n = 0
                    for nr in (len(bilder) // 3, 2 * len(bilder) // 3):
                        kennung = _training.aufnehmen(
                            bilder[nr], kamera, f"{clip_id}_neg{nr}",
                            (0, 0, 10, 10),
                            nacht=_ist_nachtaufnahme(bilder[nr]))
                        if kennung:
                            # Direkt als Gegenbeispiel festhalten
                            _training.vorschlag_merken(kennung, -1, True)
                            _training.beschriften_mehrere(kennung, [])
                            n += 1
                    return n
                finally:
                    try:
                        os.unlink(tmp)
                    except OSError:
                        pass

            async with _cat_lock:
                n = await asyncio.to_thread(
                    _ablegen, data, v.get("device_name", ""), v.get("_clip_id"))
            if n:
                det["ins_training"] = True
                _cat_store.put(v.get("_clip_id"), det)
                uebernommen += n
        except Exception as exc:
            log.debug("Fehltreffer nicht übernommen: %s", exc)

    return JSONResponse({
        "uebernommen": uebernommen,
        "schon_vorher": uebersprungen,
        "hinweis": "Als Gegenbeispiele in den Trainingsdaten. Für einen "
                   "zweiten Trainingslauf unter /training ausgeben lassen.",
        **_training.stand(),
    })


@app.post("/api/melden/probe")
async def api_melden_probe():
    """Verschickt eine Probemeldung – ohne Rücksicht auf die Sperrzeit."""
    if _melder is None or not _melder.aktiv:
        raise HTTPException(
            status_code=404,
            detail="Kein Meldeweg eingestellt (MELDE_WEG in der .env)")
    # Für die Probe das jüngste vorhandene Katzenbild mitschicken
    bild = None
    if MELDE_MIT_BILD and CROPS_DIR.exists():
        bilder = sorted(CROPS_DIR.glob("*.jpg"),
                        key=lambda p: p.stat().st_mtime, reverse=True)
        bild = bilder[0] if bilder else None
    sperre, _melder.sperre = _melder.sperre, 0
    try:
        antwort = await asyncio.to_thread(
            _melder.melden, "Probemeldung vom Blink-Dashboard", [], bild)
    finally:
        _melder.sperre = sperre
    return JSONResponse({**antwort, "eingestellt": MELDE_WEG,
                         "mit_bild": bild is not None})


@app.post("/api/cats/rescan")
async def api_cats_rescan(alle: bool = False):
    """
    Noch nicht untersuchte Clips sofort analysieren.
    Mit ?alle=1 werden die bisherigen Ergebnisse verworfen und der
    gesamte Bestand erneut untersucht – nötig nach einer Änderung an
    der Erkennung.
    """
    if _cat_detector is None:
        raise HTTPException(status_code=404, detail="Katzenerkennung ist abgeschaltet")
    if alle and _cat_store is not None:
        _cat_store.clear()
        log.info("Erkennungsergebnisse verworfen, Bestand wird neu untersucht.")

    # Nicht auf das Ergebnis warten: Mit eigenem Modell dauert ein Clip
    # mehrere Sekunden, 25 davon also Minuten – der Aufruf liefe in eine
    # Zeitüberschreitung. Die Analyseschleife arbeitet den Bestand ab.
    offen = sum(1 for v in _video_cache
                if _cat_store is not None and _cat_store.get(v.get("_clip_id")) is None)
    asyncio.create_task(analyze_new_clips(max_clips=25))
    return JSONResponse({
        "ok": True,
        "offen": offen,
        "hinweis": "Läuft im Hintergrund weiter. Fortschritt unter "
                   "/api/diag bei 'analysiert'.",
    })


@app.get("/api/videos/delete-status")
async def api_delete_status():
    """Fortschritt des Hintergrund-Löschvorgangs."""
    return JSONResponse(dict(_delete_job))


@app.get("/proxy/video")
async def proxy_video(path: str):
    return await _proxy_stream(path, "video/mp4")


@app.get("/proxy/thumb")
async def proxy_thumb(path: str):
    return await _proxy_stream(path, "image/jpeg")


def _stored_camera_thumb(name: str):
    """Liefert das zuletzt gespeicherte Kamera-Thumbnail von der Platte
    (ohne eine neue Aufnahme auszulösen). None, wenn keins vorhanden."""
    from fastapi.responses import Response
    safe_name = "".join(c if c.isalnum() else "_" for c in name)
    cache_file = THUMB_CACHE_DIR / f"{safe_name}.jpg"
    if cache_file.exists():
        return Response(
            content=cache_file.read_bytes(),
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
        )
    return None


@app.get("/proxy/thumb/camera/stored")
async def proxy_thumb_camera_stored(name: str):
    """Zuletzt gespeichertes Kamera-Thumbnail – löst KEINE neue Aufnahme aus.
    Wird als Fallback für Clip-Vorschaubilder verwendet."""
    result = _stored_camera_thumb(name)
    if result is None:
        raise HTTPException(status_code=404, detail="Kein Thumbnail verfügbar")
    return result


@app.get("/proxy/thumb/camera")
async def proxy_thumb_camera(name: str):
    """
    Liefert das aktuellste Vorschaubild dieser Kamera – identisch mit dem Bild,
    das im Dashboard auf der obersten Kachel steht (erster Frame des neuesten Clips).
    """
    return await thumb_latest(camera=name)


async def _extract_frame_ffmpeg(video_bytes: bytes) -> Optional[bytes]:
    """Extrahiert den ersten Frame eines Videos als JPEG via ffmpeg."""
    import shutil, asyncio.subprocess as asp

    # ffmpeg suchen: zuerst lokales Unterverzeichnis, dann PATH
    ffmpeg_candidates = [
        BASE_DIR / "ffmpeg" / "ffmpeg.exe",
        BASE_DIR / "ffmpeg" / "bin" / "ffmpeg.exe",  # typische ffmpeg-Zip-Struktur
        BASE_DIR / "ffmpeg" / "ffmpeg",
        BASE_DIR / "ffmpeg.exe",
        BASE_DIR / "ffmpeg",
    ]
    ffmpeg_bin = next((str(p) for p in ffmpeg_candidates if p.is_file()), None)
    if ffmpeg_bin is None:
        ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        log.warning("ffmpeg nicht gefunden (gesucht in %s und PATH)", BASE_DIR / "ffmpeg")
        return None

    log.debug("Nutze ffmpeg: %s", ffmpeg_bin)
    try:
        proc = await asp.create_subprocess_exec(
            ffmpeg_bin, "-hide_banner", "-loglevel", "error",
            "-i", "pipe:0",
            "-vframes", "1", "-q:v", "4",
            "-f", "image2", "-vcodec", "mjpeg",
            "pipe:1",
            stdin=asp.PIPE, stdout=asp.PIPE, stderr=asp.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(proc.communicate(input=video_bytes), timeout=30)
        if proc.returncode == 0 and stdout:
            log.debug("ffmpeg Thumbnail erstellt (%d bytes)", len(stdout))
            return stdout
        log.debug("ffmpeg stderr: %s", stderr.decode(errors="ignore")[:300])
    except Exception as exc:
        log.warning("ffmpeg Fehler: %s", exc)
    return None


@app.get("/proxy/thumb/clip")
async def proxy_thumb_clip(clip_id: int, sync: str):
    """
    Liefert ein echtes per-Clip-Vorschaubild (erster Frame).
    Beim ersten Aufruf: Clip laden + ffmpeg-Frame extrahieren, dann cachen.
    Fallback: Kamera-Thumbnail.
    """
    from fastapi.responses import Response

    # Cache-Datei prüfen
    cache_file = THUMB_CACHE_DIR / f"clip_{clip_id}.jpg"
    if cache_file.exists():
        return Response(content=cache_file.read_bytes(), media_type="image/jpeg")

    if _blink is None:
        raise HTTPException(status_code=401)

    sync_module = _blink.sync.get(sync)
    if sync_module is None:
        raise HTTPException(status_code=404)

    manifest = sync_module._local_storage.get("manifest", set())
    item = next((i for i in manifest if i.id == clip_id), None)
    if item is None:
        raise HTTPException(status_code=404)

    try:
        from blinkpy.api import http_get

        # Clip vorbereiten – Fehler hier nicht als fatal behandeln
        try:
            await item.prepare_download(_blink)
        except Exception as pe:
            log.warning("prepare_download für Clip %d: %s", clip_id, pe)

        manifest_id = sync_module._local_storage.get("last_manifest_id")
        url = _blink.urls.base_url + item.url(manifest_id)

        response = await http_get(_blink, url, stream=False, json=False)
        if response is None or response.status != 200:
            status = response.status if response else "None"
            log.warning("Clip %d: HTTP %s – Fallback auf Kamera-Thumbnail", clip_id, status)
            return RedirectResponse(f"/proxy/thumb/camera/stored?name={item.name}")

        video_bytes = await response.read()
        log.info("Clip %d geladen (%d bytes), extrahiere Frame …", clip_id, len(video_bytes))

        jpeg = await _extract_frame_ffmpeg(video_bytes)
        if jpeg:
            cache_file.write_bytes(jpeg)
            return Response(content=jpeg, media_type="image/jpeg")

    except Exception as exc:
        log.warning("Clip-Thumbnail Fehler für %d: %s – Fallback", clip_id, exc)

    # Fallback: Kamera-Thumbnail
    return RedirectResponse(f"/proxy/thumb/camera/stored?name={item.name}")


@app.get("/thumb/latest")
async def thumb_latest(camera: Optional[str] = None, no_cache: bool = True):
    """
    Liefert das Vorschaubild des zeitlich NEUESTEN Clips.
    Gedacht zum direkten Einbinden in externe Seiten, z.B.:
        <img src="http://<host>:9999/thumb/latest">
    Optional auf eine bestimmte Kamera einschränken: ?camera=Garten
    """
    from fastapi.responses import Response

    if _blink is None:
        log.warning("thumb_latest: Nicht eingeloggt (_blink ist None)")
        raise HTTPException(status_code=401, detail="Nicht eingeloggt")

    videos = await fetch_videos(days=30)
    log.info("thumb_latest: %d Videos gefunden (camera-Filter=%s)", len(videos), camera)

    if camera:
        videos = [v for v in videos if v.get("device_name") == camera]
        log.info("thumb_latest: nach Kamera-Filter '%s': %d Videos", camera, len(videos))

    if not videos:
        log.warning("thumb_latest: Keine Videos vorhanden – 404")
        raise HTTPException(status_code=404, detail="Kein Video gefunden")

    latest = videos[0]  # Liste ist bereits absteigend nach Datum sortiert
    thumb_url = latest.get("_thumb_url", "")
    log.info("thumb_latest: neuestes Video='%s' thumb_url='%s'", latest.get("device_name"), thumb_url)

    headers = {}
    if no_cache:
        # Verhindert, dass Browser/Proxys ein altes Bild zwischenspeichern
        headers["Cache-Control"] = "no-store, no-cache, must-revalidate"

    if not thumb_url:
        log.warning("thumb_latest: thumb_url ist leer – 404")
        raise HTTPException(status_code=404, detail="Kein Thumbnail verfügbar")

    # Internen Thumbnail-Endpunkt aufrufen und Bytes direkt zurückgeben
    # (kein Redirect, damit ein simples <img src="..."> ohne Redirect-Handling funktioniert)
    if "/proxy/thumb/clip" in thumb_url:
        import urllib.parse
        parsed = urllib.parse.urlparse(thumb_url)
        params = dict(urllib.parse.parse_qsl(parsed.query))
        clip_id = int(params.get("clip_id", 0))
        sync    = params.get("sync", "")
        cache_file = THUMB_CACHE_DIR / f"clip_{clip_id}.jpg"
        if cache_file.exists():
            return Response(content=cache_file.read_bytes(), media_type="image/jpeg", headers=headers)
        # Noch nicht gecacht -> on-demand erzeugen
        result = await proxy_thumb_clip(clip_id=clip_id, sync=sync)
        if isinstance(result, Response):
            result.headers.update(headers)
            return result
        return result  # RedirectResponse-Fallback

    if "/proxy/thumb/camera" in thumb_url:
        import urllib.parse
        parsed = urllib.parse.urlparse(thumb_url)
        params = dict(urllib.parse.parse_qsl(parsed.query))
        # Gespeichertes Bild verwenden – /thumb/latest soll keine Aufnahme auslösen
        result = _stored_camera_thumb(params.get("name", ""))
        if result is None:
            raise HTTPException(status_code=404, detail="Kein Thumbnail verfügbar")
        result.headers.update(headers)
        return result

    log.warning("thumb_latest: thumb_url '%s' matcht kein bekanntes Muster – 404", thumb_url)
    raise HTTPException(status_code=404, detail="Kein Thumbnail verfügbar")


@app.get("/proxy/download")
async def proxy_download(path: str, filename: str = "clip.mp4"):
    if _blink is None:
        raise HTTPException(status_code=401)
    from blinkpy.api import http_get
    base = _blink.urls.base_url if _blink.urls else "https://rest-prod.immedia-semi.com"
    url  = base + path if path.startswith("/") else path
    response = await http_get(_blink, url, stream=True, json=False)
    if response is None or response.status != 200:
        raise HTTPException(status_code=502)
    data = await response.read()
    return StreamingResponse(
        iter([data]),
        media_type="video/mp4",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


# ──────────────────────────────────────────────
#  Main
# ──────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print(f"  Blink Dashboard  →  http://localhost:{PORT}")
    print("=" * 55)
    uvicorn.run("app:app", host="0.0.0.0", port=PORT, reload=False)
