"""
Sammeln und Beschriften von Trainingsdaten für ein eigenes Erkennungsmodell.

Hintergrund: Ein auf Alltagsfotos trainiertes Modell erkennt diese Katzen
nicht – aus vier Metern Höhe, im Fischauge und nachts im Infrarotbild
blieb es unter 0,2 Konfidenz. Handgeschriebene Filter über Bewegung,
Farbe und Größe kamen auf eine Trefferquote, die im Betrieb bei etwa der
Hälfte lag, und jede weitere Regel verbesserte einen Fall auf Kosten
zweier anderer.

Ein auf den eigenen Aufnahmen nachtrainiertes Modell kennt dagegen genau
diese Perspektive, diese Kameras und diese beiden Tiere. Dieses Modul
liefert die Grundlage dafür: Es gewinnt Kandidaten aus vorhandenen Clips,
nimmt die Beschriftung entgegen und gibt den Datensatz im YOLO-Format aus.
"""

from __future__ import annotations

import json
import logging
import os
import random
import re
import shutil
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

log = logging.getLogger("blink.training")

# Klassen des eigenen Modells. Menschen werden mittrainiert, damit das
# Modell sie von sich aus unterscheidet – der bisherige Umweg über eine
# zweite Erkennung entfällt damit.
# Technische Namen im Datensatz – die stehen im trainierten Modell und
# dürfen sich nicht ändern, sonst passt ein später nachtrainiertes Modell
# nicht mehr zu einem früheren.
KLASSEN = ["weisse_katze", "graue_katze", "mensch"]

# Anzeigenamen: frei wählbar, etwa die Rufnamen der eigenen Tiere.
KLASSEN_ANZEIGE = {
    0: os.environ.get("KATZE_HELL", "weiße Katze").strip() or "weiße Katze",
    1: os.environ.get("KATZE_DUNKEL", "graue Katze").strip() or "graue Katze",
    2: "Mensch",
}


class Trainingsdaten:
    """
    Verwaltet den Vorrat an Trainingsbildern.

    Je Kandidat liegen ein Vollbild als JPEG und ein Eintrag in einer
    JSON-Datei. Das Vollbild wird gebraucht, nicht nur der Ausschnitt:
    Ein Erkennungsmodell lernt auch, wo im Bild etwas zu erwarten ist und
    wie der Hintergrund aussieht.
    """

    def __init__(self, ordner: Path):
        self.ordner = Path(ordner)
        self.bilder_dir = self.ordner / "bilder"
        self.bilder_dir.mkdir(parents=True, exist_ok=True)
        self._datei = self.ordner / "kandidaten.json"
        self._daten: Dict[str, Dict] = {}
        self._laden()

    def _laden(self) -> None:
        try:
            if self._datei.exists():
                self._daten = json.loads(self._datei.read_text(encoding="utf-8"))
        except Exception as exc:
            log.warning("Kandidaten nicht lesbar: %s", exc)
            self._daten = {}

    def _speichern(self) -> None:
        try:
            from catdetect import sicher_schreiben
            sicher_schreiben(self._datei, json.dumps(self._daten, indent=1))
        except Exception as exc:
            log.warning("Kandidaten nicht speicherbar: %s", exc)

    # ---- Kandidaten aufnehmen -------------------------------------------
    def aufnehmen(self, bild, kamera: str, clip_id, rahmen: Tuple[int, int, int, int],
                  nacht: bool = False, folge: Optional[List] = None) -> Optional[str]:
        """
        Legt ein Vollbild mit vorgeschlagenem Rahmen ab. Gibt die Kennung
        zurück, oder None, wenn schon genug Ähnliches vorliegt.
        """
        try:
            import cv2
        except ImportError:
            return None

        # Dateinamen ohne Leerzeichen und Umlaute: Die Bilder werden später
        # auf einem anderen Rechner und von anderen Werkzeugen gelesen.
        kurz = re.sub(r"[^A-Za-z0-9]+", "_", kamera).strip("_") or "kamera"
        kennung = f"{kurz}_{clip_id}_{int(time.time() * 1000) % 100000}"
        if kennung in self._daten:
            return None
        pfad = self.bilder_dir / f"{kennung}.jpg"
        try:
            cv2.imwrite(str(pfad), bild, [cv2.IMWRITE_JPEG_QUALITY, 92])
            # Zwei Nachbarbilder dazu: Ein laufendes Tier ist auf einem
            # Einzelbild verwischt, erst die Folge zeigt, was es ist. Sie
            # dienen nur der Beurteilung, nicht dem Training selbst.
            for nr, f in enumerate(folge or []):
                cv2.imwrite(str(self.bilder_dir / f"{kennung}_f{nr}.jpg"), f,
                            [cv2.IMWRITE_JPEG_QUALITY, 85])
        except Exception as exc:
            log.warning("Trainingsbild nicht gespeichert: %s", exc)
            return None

        x, y, w, h = rahmen
        self._daten[kennung] = {
            "bild": pfad.name,
            "kamera": kamera,
            "clip_id": str(clip_id),
            "vorschlag": [int(x), int(y), int(w), int(h)],
            "nacht": bool(nacht),
            "folge": len(folge or []),
            "klasse": None,          # endgültige Beschriftung
            "auto": None,            # Vorschlag des Vision-Modells
            "auto_sicher": False,    # hat es sich festgelegt?
            "geprueft": False,       # vom Menschen angesehen
            "rahmen": None,          # vom Menschen bestätigter Rahmen
            "zeit": time.time(),
        }
        self._speichern()
        return kennung

    # ---- Beschriften -----------------------------------------------------
    def offen(self) -> List[str]:
        """Kandidaten ohne Vorschlag des Vision-Modells."""
        return [k for k, v in self._daten.items() if v.get("auto") is None]

    def zu_pruefen(self) -> List[str]:
        """
        Vorbeschriftete, noch nicht geprüfte Kandidaten – die zweifelhaften
        zuerst. Wer von oben nach unten durchsieht, findet die Fehler in den
        ersten Minuten und kann den Rest guten Gewissens stehen lassen.
        """
        offen = [k for k, v in self._daten.items()
                 if v.get("auto") is not None and not v.get("geprueft")]

        def rang(k: str):
            v = self._daten[k]
            return (
                bool(v.get("auto_sicher")),      # unsichere zuerst
                v.get("auto") == -1,             # „nichts“ ist meist richtig
                not v.get("nacht"),              # Nachtaufnahmen früher
                v.get("zeit", 0),
            )

        offen.sort(key=rang)
        return offen

    def vorschlag_merken(self, kennung: str, klasse: Optional[int],
                         sicher: bool, roh: str = "") -> None:
        if kennung in self._daten:
            self._daten[kennung]["auto"] = klasse
            self._daten[kennung]["auto_sicher"] = bool(sicher)
            if roh:
                self._daten[kennung]["auto_roh"] = roh[:200]
            # Der Vorschlag gilt, bis ein Mensch widerspricht.
            if self._daten[kennung].get("klasse") is None:
                self._daten[kennung]["klasse"] = klasse
            self._speichern()

    def eintrag(self, kennung: str) -> Optional[Dict]:
        return self._daten.get(kennung)

    def folge_laden(self, kennung: str) -> List:
        """Die gespeicherten Nachbarbilder eines Kandidaten."""
        try:
            import cv2
        except ImportError:
            return []
        e = self._daten.get(kennung) or {}
        bilder = []
        for nr in range(int(e.get("folge", 0))):
            p = self.bilder_dir / f"{kennung}_f{nr}.jpg"
            if p.exists():
                b = cv2.imread(str(p))
                if b is not None:
                    bilder.append(b)
        return bilder

    def beschriften_mehrere(self, kennung: str,
                            objekte: List[Dict]) -> bool:
        """
        Beschriftet ein Bild mit beliebig vielen Objekten.

        Nötig, weil zwei Katzen oder Katze und Mensch regelmäßig zusammen
        im Bild sind. Eines davon wegzulassen wäre schädlich: Das Modell
        lernte an der Stelle „hier ist nichts" und übersähe das Tier
        künftig. Gerade gemischte Bilder sind die lehrreichsten, weil das
        Modell an ihnen den Unterschied lernt.

        objekte: [{"klasse": 0..2, "rahmen": [x, y, b, h]}, ...].
        Leere Liste bedeutet „nichts drauf“ – ein Gegenbeispiel.
        """
        if kennung not in self._daten:
            return False
        sauber = []
        for o in objekte:
            try:
                k = int(o["klasse"])
                r = [int(v) for v in o["rahmen"]]
            except (KeyError, TypeError, ValueError):
                continue
            if k >= 0 and len(r) == 4 and r[2] > 0 and r[3] > 0:
                sauber.append({"klasse": k, "rahmen": r})
        e = self._daten[kennung]
        e["objekte"] = sauber
        e["geprueft"] = True
        # Für Anzeige und Statistik: die erste Klasse führt
        e["klasse"] = sauber[0]["klasse"] if sauber else -1
        if sauber:
            e["rahmen"] = sauber[0]["rahmen"]
        self._speichern()
        return True

    def beschriften(self, kennung: str, klasse: Optional[int],
                    rahmen: Optional[List[int]] = None) -> bool:
        """
        klasse: 0..2 nach KLASSEN; -1 für „nichts drauf“ (taugt als
        Gegenbeispiel); -2 für „überspringen“; None setzt zurück.

        Übersprungen wird, was sich nicht mit einem einzigen Rahmen
        beschreiben lässt – vor allem zwei Tiere in einem Bild. Eines davon
        wegzulassen wäre schlimmer, als das Bild auszulassen: Das Modell
        lernte dann, dass an dieser Stelle nichts ist, und würde die zweite
        Katze künftig übersehen.
        """
        if kennung not in self._daten:
            return False
        self._daten[kennung]["klasse"] = klasse
        self._daten[kennung]["geprueft"] = True
        if rahmen:
            self._daten[kennung]["rahmen"] = [int(v) for v in rahmen]
        self._speichern()
        return True

    def zuruecksetzen(self, was: str = "pruefungen") -> Dict:
        """
        Setzt Beschriftungen zurück, ohne die gesammelten Bilder zu verlieren.

        was="pruefungen"    – eigene Entscheidungen verwerfen, die Vorschläge
                              des Vision-Modells bleiben stehen; alles kommt
                              erneut in die Prüfliste.
        was="vorschlaege"   – zusätzlich die Vorschläge verwerfen, sodass
                              Schritt 2 neu laufen kann (etwa nach einem
                              Wechsel des Modells oder der Fragestellung).
        was="uebersprungene" – nur die mit S beiseitegelegten zurückholen.
        was="alles"         – Kandidaten samt Bildern löschen, also von vorn.
        """
        betroffen = 0
        if was == "alles":
            betroffen = len(self._daten)
            self._daten = {}
            for p in self.bilder_dir.glob("*.jpg"):
                try:
                    p.unlink()
                except OSError:
                    pass
        elif was == "uebersprungene":
            for v in self._daten.values():
                if v.get("klasse") == -2:
                    v["klasse"] = v.get("auto")
                    v["geprueft"] = False
                    v.pop("objekte", None)
                    betroffen += 1
        else:
            for v in self._daten.values():
                if was == "vorschlaege":
                    v["auto"] = None
                    v["auto_sicher"] = False
                    v.pop("auto_roh", None)
                    v["klasse"] = None
                elif v.get("geprueft"):
                    # Der Vorschlag gilt wieder, die eigene Entscheidung fällt weg
                    v["klasse"] = v.get("auto")
                v["geprueft"] = False
                v.pop("objekte", None)
                v.pop("rahmen", None)
                betroffen += 1
        self._speichern()
        log.info("Zurückgesetzt (%s): %d Kandidaten", was, betroffen)
        return {"was": was, "betroffen": betroffen, **self.stand()}

    def stand(self) -> Dict:
        gesamt = len(self._daten)
        fertig = [v for v in self._daten.values()
                  if v.get("klasse") is not None and v.get("klasse") != -2]
        uebersprungen = sum(1 for v in self._daten.values()
                            if v.get("klasse") == -2)
        vorbeschriftet = sum(1 for v in self._daten.values()
                             if v.get("auto") is not None)
        geprueft = sum(1 for v in self._daten.values() if v.get("geprueft"))
        korrigiert = sum(1 for v in self._daten.values()
                         if v.get("geprueft") and v.get("auto") != v.get("klasse"))
        je_klasse: Dict[str, int] = {}
        for v in fertig:
            objekte = v.get("objekte")
            if objekte:
                for o in objekte:
                    name = KLASSEN_ANZEIGE.get(o["klasse"], str(o["klasse"]))
                    je_klasse[name] = je_klasse.get(name, 0) + 1
                continue
            k = v["klasse"]
            if k == -1:
                name = "nichts"
            elif k == -2:
                continue
            else:
                name = KLASSEN_ANZEIGE.get(k, str(k))
            je_klasse[name] = je_klasse.get(name, 0) + 1
        nacht_fertig = sum(1 for v in fertig if v.get("nacht"))
        return {
            "gesamt": gesamt,
            "vorbeschriftet": vorbeschriftet,
            "geprueft": geprueft,
            "davon_korrigiert": korrigiert,
            "beschriftet": len(fertig),
            "uebersprungen": uebersprungen,
            "offen": gesamt - len(fertig),
            "je_klasse": je_klasse,
            "nachtaufnahmen_beschriftet": nacht_fertig,
            "empfehlung": self._empfehlung(je_klasse, nacht_fertig),
        }

    @staticmethod
    def _empfehlung(je_klasse: Dict[str, int], nacht: int) -> str:
        katzen = (je_klasse.get(KLASSEN_ANZEIGE[0], 0)
                  + je_klasse.get(KLASSEN_ANZEIGE[1], 0))
        if katzen < 80:
            return (f"Noch zu wenig: {katzen} Katzenbilder. Für einen ersten "
                    f"Versuch sind 150 bis 200 sinnvoll, je Katze mindestens 60.")
        if nacht < 40:
            return (f"Nachtaufnahmen fehlen ({nacht}). Ohne sie bleibt das "
                    f"Modell nachts blind – etwa ein Drittel sollten es sein.")
        knapp = [n for n in (KLASSEN_ANZEIGE[0], KLASSEN_ANZEIGE[1])
                 if je_klasse.get(n, 0) < 60]
        if knapp:
            return f"Zu wenig Bilder für: {', '.join(knapp)} (je 60 anstreben)."
        return "Datenmenge reicht für einen ersten Trainingslauf."

    # ---- Ausgabe im YOLO-Format -----------------------------------------
    def exportieren(self, ziel_zip: Path, anteil_pruefung: float = 0.2) -> Dict:
        """
        Schreibt den Datensatz als ZIP im YOLO-Format.

        Bilder ohne Tier kommen als Gegenbeispiele mit: leere Label-Datei.
        Das ist kein Beiwerk – ohne sie meldet das Modell später Gras und
        Gartenmöbel als Katze, also genau die Fehler von vorher.
        """
        try:
            import cv2
        except ImportError:
            return {"fehler": "OpenCV fehlt"}

        fertig = [(k, v) for k, v in self._daten.items()
                  if v.get("klasse") is not None and v.get("klasse") != -2]
        if not fertig:
            return {"fehler": "Nichts beschriftet"}

        arbeit = self.ordner / "_export"
        shutil.rmtree(arbeit, ignore_errors=True)
        for teil in ("train", "val"):
            (arbeit / "images" / teil).mkdir(parents=True, exist_ok=True)
            (arbeit / "labels" / teil).mkdir(parents=True, exist_ok=True)

        random.Random(42).shuffle(fertig)
        grenze = max(1, int(len(fertig) * (1 - anteil_pruefung)))
        zahl = {"train": 0, "val": 0, "ohne_tier": 0}

        for i, (kennung, v) in enumerate(fertig):
            teil = "train" if i < grenze else "val"
            quelle = self.bilder_dir / v["bild"]
            if not quelle.exists():
                continue
            bild = cv2.imread(str(quelle))
            if bild is None:
                continue
            H, W = bild.shape[:2]
            shutil.copy2(quelle, arbeit / "images" / teil / v["bild"])

            # Ein Bild kann mehrere Tiere zeigen; YOLO erwartet dann
            # eine Zeile je Objekt.
            objekte = v.get("objekte")
            if objekte is None:
                # Ältere Einträge mit nur einem Objekt
                objekte = ([{"klasse": v["klasse"],
                             "rahmen": v.get("rahmen") or v["vorschlag"]}]
                           if v.get("klasse") is not None and v["klasse"] >= 0
                           else [])
            zeilen = []
            for o in objekte:
                x, y, w, h = o["rahmen"]
                # YOLO erwartet Mittelpunkt und Maße, auf die Bildgröße bezogen
                mx, my = (x + w / 2) / W, (y + h / 2) / H
                bw, bh = w / W, h / H
                if 0 < bw <= 1 and 0 < bh <= 1 and 0 <= mx <= 1 and 0 <= my <= 1:
                    zeilen.append(f"{o['klasse']} {mx:.6f} {my:.6f} "
                                  f"{bw:.6f} {bh:.6f}")
            if not zeilen:
                zahl["ohne_tier"] += 1

            (arbeit / "labels" / teil / f"{Path(v['bild']).stem}.txt").write_text(
                "\n".join(zeilen), encoding="utf-8")
            zahl[teil] += 1

        (arbeit / "data.yaml").write_text(
            "path: .\n"
            "train: images/train\n"
            "val: images/val\n"
            f"nc: {len(KLASSEN)}\n"
            f"names: {KLASSEN}\n", encoding="utf-8")
        (arbeit / "LIESMICH.txt").write_text(_ANLEITUNG, encoding="utf-8")

        ziel_zip = Path(ziel_zip)
        ziel_zip.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(ziel_zip, "w", zipfile.ZIP_DEFLATED) as z:
            for p in arbeit.rglob("*"):
                if p.is_file():
                    z.write(p, p.relative_to(arbeit))
        shutil.rmtree(arbeit, ignore_errors=True)

        return {"datei": str(ziel_zip), "training": zahl["train"],
                "pruefung": zahl["val"], "ohne_tier": zahl["ohne_tier"],
                "klassen": KLASSEN}


_ANLEITUNG = """\
Training des eigenen Erkennungsmodells
======================================

Dieser Datensatz liegt im YOLO-Format. Klassen:
  0 = weisse_katze
  1 = graue_katze
  2 = mensch

Bilder ohne Eintrag in der Label-Datei sind Gegenbeispiele (Gras, Moebel,
leere Terrasse). Sie gehoeren dazu: Ohne sie meldet das Modell spaeter
jeden Grasbusch als Katze.

Vorbereitung auf dem Rechner mit der Grafikkarte
------------------------------------------------
  python -m venv venv
  venv\\Scripts\\activate
  pip install ultralytics

Pruefen, ob die Grafikkarte genutzt wird:
  python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"

Steht dort False, die zur CUDA-Version passende torch-Fassung nachinstallieren,
siehe pytorch.org. Ohne Grafikkarte dauert das Training ein Vielfaches.

Training
--------
ZIP entpacken, dann im entpackten Ordner:

  yolo detect train data=data.yaml model=yolo11s.pt epochs=250 imgsz=960 batch=8 ^
       patience=60 degrees=8 scale=0.5 fliplr=0.5 mosaic=1.0 close_mosaic=25

(unter Windows setzt ^ die Zeile fort; alles in eine Zeile geht auch)

Zu den Werten:
  yolo11s    statt des kleinsten yolo11n: Bei wenigen hundert Bildern ist
             nicht die Modellgroesse der Engpass, sondern die Datenmenge,
             und s erkennt kleine Objekte deutlich besser. Auf der GPU
             kostet das kaum Zeit. Fuer den Container spaeter ist auch s
             noch schnell genug.
  imgsz=960  hoeher als die uebliche 640, weil die Tiere im Bild klein sind.
             Bei 640 verliert eine Katze auf der Terrasse zu viel Flaeche.
  epochs=250 mit patience=60: Bei wenigen Bildern braucht es mehr
             Durchlaeufe; der Lauf bricht von selbst ab, sobald es nicht
             mehr besser wird.
  batch=8    passt auf eine GTX 1080 Ti mit 11 GB bei imgsz=960. Reicht der
             Speicher nicht, auf 4 verringern.
  degrees/scale/fliplr/mosaic  verdrehen, skalieren und spiegeln die Bilder
             beim Training. Das ist bei diesem Datensatz wichtiger als
             sonst: Alle Aufnahmen zeigen dieselben zwei Kameras und
             dieselbe Terrasse, das Modell wuerde sich sonst Einzelheiten
             der Szene merken statt zu lernen, wie eine Katze aussieht.
             close_mosaic=25 schaltet das Zusammensetzen fuer die letzten
             25 Durchlaeufe ab, damit es am Ende auf echten Bildern uebt.

Zwei Grafikkarten nutzen:
  yolo detect train data=data.yaml model=yolo11n.pt epochs=120 imgsz=960 batch=16 device=0,1

Ergebnis beurteilen
-------------------
Nach dem Lauf steht in runs/detect/train/results.png der Verlauf, und die
Zahlen erscheinen am Ende auf der Konsole. Aussagekraeftig ist mAP50 je
Klasse: ueber 0,8 ist gut, unter 0,6 fehlen Daten – meist bei der Klasse
mit den wenigsten Bildern oder bei den Nachtaufnahmen.

Ein Blick lohnt auch auf runs/detect/train/val_batch0_pred.jpg: Dort
sieht man, was das Modell auf den Pruefbildern erkannt hat. Falsche
Rahmen sind dort schneller zu verstehen als in jeder Kennzahl.

Umwandeln fuer das Dashboard
----------------------------
  yolo export model=runs/detect/train/weights/best.pt format=onnx imgsz=960 opset=12

Wichtig: best.pt, nicht last.pt – das ist der Stand mit dem besten
Ergebnis auf den Pruefbildern, nicht der zuletzt gerechnete.

Die entstandene best.onnx in den Ordner data/models des Dashboards legen,
umbenannt nach eigenes.onnx, und in docker-compose.yml setzen:

  - CAT_METHOD=modell
  - CAT_MODELL=eigenes.onnx
  - CAT_MODELL_GROESSE=960

Danach Container neu bauen und starten. Die Filter fuer Gras, Moebel und
Menschen werden dann nicht mehr gebraucht.

Nachlegen
---------
Erkennt das Modell einen Fall nicht, dessen Clip im Dashboard behalten und
weitere Bilder beschriften. Ein zweiter Trainingslauf mit mehr Daten kostet
wieder etwa eine Stunde und bringt meist deutlich mehr als jede Nachjustage
von Hand.
"""


class Vorbeschrifter:
    """
    Lässt ein lokales Vision-Modell die Kandidaten vorbeschriften.

    Der Rahmen kommt weiterhin aus der Bewegungserkennung – der sitzt gut.
    Das Modell beantwortet nur, was darin zu sehen ist. Dadurch genügt ein
    einziger Durchlauf auf dem Rechner mit den Grafikkarten; danach läuft
    im Dauerbetrieb wieder das kleine Modell auf der CPU.

    Angesprochen wird die OpenAI-kompatible Schnittstelle von llama.cpp.
    """

    FRAGE = (
        "Oben siehst du denselben Bildausschnitt zu drei aufeinanderfolgenden "
        "Zeitpunkten, stark vergrößert; unten die ganze Szene mit rot "
        "markierter Stelle. Aufgenommen aus etwa vier Metern Höhe mit "
        "Weitwinkel.\n\n"
        "Die Kamera belichtet lang, deshalb ist ein laufendes Tier verwischt. "
        "Achte auf Körperform, Schwanz und Gangart über die drei Zeitpunkte "
        "hinweg, nicht auf scharfe Einzelheiten. Es handelt sich um eine "
        "Hausterrasse – ein verwischtes längliches Tier mit langem Schwanz "
        "ist dort weit eher eine Katze als ein Wildtier.\n\n"
        "Welche dieser Möglichkeiten trifft zu?\n"
        "  weiss  – eine überwiegend weiße Katze, meist mit dunklen Abzeichen "
        "am Kopf und einem dunklen Fleck auf dem Rücken\n"
        "  grau   – eine durchgehend graue oder dunkle Katze mit weißen Pfoten\n"
        "  mensch – ein Mensch\n"
        "  nichts – keines davon, etwa Gras, Laub, Gartenmöbel, Schatten, "
        "leerer Boden\n\n"
        "Bei Nachtaufnahmen ist das Bild schwarzweiß; die weiße Katze "
        "erscheint dann sehr hell, die graue mittelgrau.\n\n"
        "Antworte ausschließlich mit einem JSON-Objekt in genau dieser Form, "
        "ohne weiteren Text:\n"
        '{"klasse": "weiss|grau|mensch|nichts", "sicher": true oder false, '
        '"begruendung": "wenige Worte"}'
    )

    NAME_ZU_NUMMER = {"weiss": 0, "grau": 1, "mensch": 2, "nichts": -1}

    def __init__(self, adresse: str, modell: str, zeitlimit: int = 120,
                 kachel: int = 384):
        self.adresse = adresse.rstrip("/")
        self.modell = modell
        self.zeitlimit = zeitlimit
        # Kantenlänge je Zeitpunkt. Jeder Bildpunkt kostet beim Modell
        # Rechenzeit und Speicher, deshalb so klein wie vertretbar.
        self.kachel = kachel

    def _bild_aufbereiten(self, bild, rahmen: Tuple[int, int, int, int],
                          folge: Optional[List] = None):
        """
        Macht die Vorlage für das Modell.

        Mit `folge` – mehreren Bildern desselben Fundes – werden drei
        Zeitpunkte nebeneinander gezeigt, darunter das Gesamtbild mit
        Markierung. Grund: Die Kamera belichtet lang, ein laufendes Tier
        ist auf jedem Einzelbild verwischt, und ein verschmierter dunkler
        Körper sieht aus wie ein Marder. Erst Gangart und Körperform über
        die Zeit machen daraus erkennbar eine Katze.

        Ohne `folge` bleibt es beim vergrößerten Ausschnitt neben dem
        Gesamtbild: Der Ausschnitt allein ist oft mehrdeutig, das
        Gesamtbild allein zu klein.
        """
        import cv2
        import numpy as np

        H, W = bild.shape[:2]
        x, y, w, h = rahmen
        rand = max(30, int(max(w, h) * 0.4))
        x1, y1 = max(0, x - rand), max(0, y - rand)
        x2, y2 = min(W, x + w + rand), min(H, y + h + rand)
        teil = bild[y1:y2, x1:x2]
        if teil.size == 0:
            teil = bild.copy()

        seite = self.kachel
        gesamt = bild.copy()
        cv2.rectangle(gesamt, (x, y), (x + w, y + h), (0, 0, 255), 4)

        if folge:
            # Drei Zeitpunkte nebeneinander, darunter die Gesamtansicht
            auswahl = [folge[0],
                       folge[len(folge) // 2],
                       folge[-1]] if len(folge) >= 3 else list(folge)
            kacheln = []
            for f in auswahl:
                t = f[y1:y2, x1:x2]
                if t.size == 0:
                    t = f
                kacheln.append(cv2.resize(t, (seite, seite),
                                          interpolation=cv2.INTER_CUBIC))
            oben = np.hstack(kacheln)
            breite = oben.shape[1]
            # Die Gesamtansicht dient nur der Einordnung, wo auf der
            # Terrasse das ist – sie darf flacher sein als maßstäblich.
            unten = cv2.resize(gesamt, (breite, int(breite * H / W * 0.62)))
            return np.vstack([oben, unten])

        hoch = cv2.resize(teil, (seite, seite), interpolation=cv2.INTER_CUBIC)
        gesamt = cv2.resize(gesamt, (seite, int(seite * H / W)))
        unterschied = seite - gesamt.shape[0]
        if unterschied > 0:
            gesamt = cv2.copyMakeBorder(gesamt, unterschied // 2,
                                        unterschied - unterschied // 2, 0, 0,
                                        cv2.BORDER_CONSTANT, value=(20, 20, 20))
        else:
            gesamt = gesamt[:seite]
        return np.hstack([hoch, gesamt])

    def fragen(self, bild, rahmen: Tuple[int, int, int, int],
               folge: Optional[List] = None) -> Dict:
        """Gibt {'klasse': int|None, 'sicher': bool, 'roh': str} zurück."""
        try:
            import base64
            import cv2
            import urllib.request
        except ImportError as exc:
            return {"klasse": None, "sicher": False, "fehler": str(exc)}

        try:
            vorlage = self._bild_aufbereiten(bild, rahmen, folge)
            ok, puffer = cv2.imencode(".jpg", vorlage,
                                      [cv2.IMWRITE_JPEG_QUALITY, 90])
            if not ok:
                return {"klasse": None, "sicher": False, "fehler": "Bild"}
            b64 = base64.b64encode(puffer.tobytes()).decode("ascii")

            anfrage = {
                "model": self.modell,
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": self.FRAGE},
                        {"type": "image_url",
                         "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    ],
                }],
                "temperature": 0,
                "max_tokens": 150,
            }
            daten = json.dumps(anfrage).encode("utf-8")
            req = urllib.request.Request(
                f"{self.adresse}/v1/chat/completions", data=daten,
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=self.zeitlimit) as ant:
                antwort = json.loads(ant.read().decode("utf-8"))
            text = antwort["choices"][0]["message"]["content"].strip()

            # Das Modell hält sich nicht immer an die Form; der erste
            # JSON-Block im Text genügt, sonst das bloße Schlüsselwort.
            klasse, sicher = None, False
            treffer = re.search(r"\{.*?\}", text, re.S)
            if treffer:
                try:
                    j = json.loads(treffer.group(0))
                    klasse = self.NAME_ZU_NUMMER.get(
                        str(j.get("klasse", "")).strip().lower())
                    sicher = bool(j.get("sicher"))
                except json.JSONDecodeError:
                    pass
            if klasse is None:
                for name, nummer in self.NAME_ZU_NUMMER.items():
                    if re.search(rf"\b{name}\b", text, re.I):
                        klasse = nummer
                        break
            return {"klasse": klasse, "sicher": sicher, "roh": text[:200]}
        except Exception as exc:
            return {"klasse": None, "sicher": False, "fehler": str(exc)}
