"""
Benachrichtigung aufs Telefon, wenn eine Katze erkannt wurde.

Mehrere Wege, weil keiner für jeden passt: Threema kostet je Nachricht,
Telegram und ntfy sind kostenlos, WhatsApp läuft über ein selbst
betriebenes Gateway. Alle sind nur HTTP-Aufrufe, deshalb liegen sie hier
nebeneinander und werden über eine Einstellung gewählt.

Es dürfen auch mehrere zugleich sein ("waha+telegram"). Gedacht ist das
für Wege, die gelegentlich aussetzen: WhatsApp über ein ferngesteuertes
Browserfenster ist naturgemäß wackliger als eine richtige API, und dann
ist eine zweite Nachricht auf einem anderen Weg mehr wert als eine, die
gar nicht ankommt.

Wichtiger als der Kanal ist die Sperrzeit: Eine Katze, die über die
Terrasse läuft, löst drei bis fünf Clips aus, und beide Kameras sehen
sie. Ohne Sperre käme je Besuch ein halbes Dutzend Nachrichten.
"""

from __future__ import annotations

import json
import logging
import time
import urllib.parse
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional

log = logging.getLogger("blink.melden")


class Melder:
    """
    Verschickt Meldungen über den eingestellten Weg und hält die Sperrzeit ein.

    Die Sperre gilt je Katze, nicht je Kamera: Läuft dieselbe Katze an
    beiden Kameras vorbei, ist das ein Besuch und eine Nachricht. Taucht
    dagegen die zweite Katze auf, soll das gemeldet werden, auch wenn die
    erste gerade erst dran war.
    """

    #: Gleichbedeutende Schreibweisen, damit niemand raten muss.
    GLEICH = {"whatsapp": "waha", "telegramm": "telegram"}

    def __init__(self, weg: str = "", sperre_minuten: int = 10,
                 zustand: Optional[Path] = None, **kanal):
        self.weg = (weg or "").strip().lower()
        self.wege = self._wege_lesen(self.weg)
        self.sperre = max(0, sperre_minuten) * 60
        self.kanal = kanal
        self._zustand_datei = Path(zustand) if zustand else None
        self._zuletzt: Dict[str, float] = {}
        self._laden()

    @classmethod
    def _wege_lesen(cls, text: str) -> List[str]:
        """
        Zerlegt die Einstellung in einzelne Wege. Erlaubt ist alles, was
        sich als Trennzeichen anbietet – Komma, Plus, Semikolon, Leerraum –
        weil sonst sicher die eine Schreibweise gewählt wird, die nicht
        unterstützt ist.
        """
        roh = (text or "").replace("+", ",").replace(";", ",").replace(" ", ",")
        wege: List[str] = []
        for stueck in roh.split(","):
            name = stueck.strip().lower()
            if not name or name == "aus":
                continue
            name = cls.GLEICH.get(name, name)
            if name not in wege:        # Doppelte stillschweigend zusammenfassen
                wege.append(name)
        return wege

    @property
    def aktiv(self) -> bool:
        return bool(self.wege)

    # ---- Sperrzeit -------------------------------------------------------
    def _laden(self) -> None:
        if self._zustand_datei and self._zustand_datei.exists():
            try:
                self._zuletzt = json.loads(
                    self._zustand_datei.read_text(encoding="utf-8"))
            except Exception:
                self._zuletzt = {}

    def _sichern(self) -> None:
        if not self._zustand_datei:
            return
        try:
            from catdetect import sicher_schreiben
            sicher_schreiben(self._zustand_datei, json.dumps(self._zuletzt))
        except Exception as exc:
            log.debug("Sperrzeit nicht gesichert: %s", exc)

    def gesperrt(self, welche: List[str]) -> bool:
        """Wahr, wenn für alle genannten Katzen die Sperre noch läuft."""
        if not self.sperre:
            return False
        jetzt = time.time()
        for name in (welche or ["Katze"]):
            if jetzt - self._zuletzt.get(name, 0) >= self.sperre:
                return False        # mindestens eine ist wieder fällig
        return True

    def _vermerken(self, welche: List[str]) -> None:
        jetzt = time.time()
        for name in (welche or ["Katze"]):
            self._zuletzt[name] = jetzt
        self._sichern()

    # ---- Versand ---------------------------------------------------------
    def melden(self, text: str, welche: Optional[List[str]] = None,
               bild: Optional[Path] = None) -> Dict:
        if not self.aktiv:
            return {"gesendet": False, "grund": "kein Weg eingestellt"}
        welche = welche or []
        if self.gesperrt(welche):
            return {"gesendet": False, "grund": "Sperrzeit läuft noch"}

        # Jeder Weg für sich: Ein Ausfall darf die übrigen nicht aufhalten.
        ergebnis: Dict[str, str] = {}
        for weg in self.wege:
            try:
                self._einen_weg(weg, text, bild)
                ergebnis[weg] = "ok"
            except Exception as exc:
                ergebnis[weg] = str(exc)
                log.warning("Meldung über %s fehlgeschlagen: %s", weg, exc)

        erfolg = [w for w, stand in ergebnis.items() if stand == "ok"]
        fehler = [f"{w}: {stand}" for w, stand in ergebnis.items()
                  if stand != "ok"]

        if not erfolg:
            return {"gesendet": False, "grund": "; ".join(fehler),
                    "wege": ergebnis}

        # Die Sperre gilt für den Besuch, nicht für den einzelnen Weg:
        # Hat eine Nachricht ihr Ziel erreicht, ist die Katze gemeldet.
        self._vermerken(welche)
        antwort = {"gesendet": True, "weg": ", ".join(erfolg), "wege": ergebnis}
        if fehler:
            antwort["grund"] = "; ".join(fehler)   # Teilausfall sichtbar halten
        return antwort

    def _einen_weg(self, weg: str, text: str, bild: Optional[Path]) -> None:
        if weg == "telegram":
            self._telegram(text, bild)
        elif weg == "ntfy":
            self._ntfy(text, bild)
        elif weg == "waha":
            self._waha(text, bild)
        elif weg == "threema":
            self._threema(text)          # Bilder bräuchten Verschlüsselung
        else:
            raise ValueError(f"Weg '{weg}' unbekannt")

    # ---- Die einzelnen Wege ---------------------------------------------
    def _post(self, url: str, daten: bytes, kopf: Dict[str, str],
              zeitlimit: int = 20):
        req = urllib.request.Request(url, data=daten, headers=kopf)
        try:
            with urllib.request.urlopen(req, timeout=zeitlimit) as ant:
                return ant.read()
        except urllib.error.HTTPError as fehler:
            # Den Antworttext mitgeben: Die Dienste schreiben dort hinein,
            # was ihnen an der Anfrage nicht passt. Ohne ihn bleibt nur
            # eine nackte Zahl, mit der sich nichts anfangen lässt.
            try:
                text = fehler.read().decode("utf-8", "replace")[:400]
            except Exception:
                text = ""
            raise RuntimeError(
                f"HTTP {fehler.code}" + (f" – {text}" if text else "")) from None

    def _telegram(self, text: str, bild: Optional[Path]) -> None:
        token = self.kanal.get("telegram_token")
        chat = self.kanal.get("telegram_chat")
        if not token or not chat:
            raise ValueError("TELEGRAM_TOKEN und TELEGRAM_CHAT nötig")
        if bild and Path(bild).exists():
            # Bild als mehrteilige Form senden, Text als Bildunterschrift
            grenze = "----blink" + str(int(time.time()))
            teile = []
            for name, wert in (("chat_id", str(chat)), ("caption", text)):
                teile.append(f"--{grenze}\r\nContent-Disposition: form-data; "
                             f'name="{name}"\r\n\r\n{wert}\r\n'.encode("utf-8"))
            teile.append(f"--{grenze}\r\nContent-Disposition: form-data; "
                         f'name="photo"; filename="katze.jpg"\r\n'
                         f"Content-Type: image/jpeg\r\n\r\n".encode("utf-8"))
            teile.append(Path(bild).read_bytes())
            teile.append(f"\r\n--{grenze}--\r\n".encode("utf-8"))
            self._post(f"https://api.telegram.org/bot{token}/sendPhoto",
                       b"".join(teile),
                       {"Content-Type": f"multipart/form-data; boundary={grenze}"})
        else:
            self._post(f"https://api.telegram.org/bot{token}/sendMessage",
                       json.dumps({"chat_id": chat, "text": text}).encode("utf-8"),
                       {"Content-Type": "application/json"})

    def _ntfy(self, text: str, bild: Optional[Path]) -> None:
        url = (self.kanal.get("ntfy_url") or "https://ntfy.sh").rstrip("/")
        thema = self.kanal.get("ntfy_thema")
        if not thema:
            raise ValueError("NTFY_THEMA nötig")
        kopf = {
            "Title": "Katze auf der Terrasse",
            "Tags": "cat",
            "Content-Type": "text/plain; charset=utf-8",
        }
        marke = self.kanal.get("ntfy_token")
        if marke:
            kopf["Authorization"] = f"Bearer {marke}"
        if bild and Path(bild).exists():
            # Bild als Anhang, Text in die Kopfzeile
            kopf["Filename"] = "katze.jpg"
            kopf["Message"] = text
            kopf["Content-Type"] = "image/jpeg"
            self._post(f"{url}/{thema}", Path(bild).read_bytes(), kopf)
        else:
            self._post(f"{url}/{thema}", text.encode("utf-8"), kopf)

    def _waha(self, text: str, bild: Optional[Path]) -> None:
        url = (self.kanal.get("waha_url") or "").rstrip("/")
        chat = self.kanal.get("waha_chat")
        sitzung = self.kanal.get("waha_session") or "default"
        if not url or not chat:
            raise ValueError("WAHA_URL und WAHA_CHAT nötig")
        kopf = {"Content-Type": "application/json"}
        schluessel = self.kanal.get("waha_key")
        if schluessel:
            kopf["X-Api-Key"] = schluessel
        if bild and Path(bild).exists():
            import base64
            daten = base64.b64encode(Path(bild).read_bytes()).decode("ascii")
            koerper = {
                "session": sitzung, "chatId": chat, "caption": text,
                "file": {"mimetype": "image/jpeg", "filename": "katze.jpg",
                         "data": daten},
            }
            self._post(f"{url}/api/sendImage",
                       json.dumps(koerper).encode("utf-8"), kopf)
        else:
            self._post(f"{url}/api/sendText",
                       json.dumps({"session": sitzung, "chatId": chat,
                                   "text": text}).encode("utf-8"), kopf)

    def _threema(self, text: str) -> None:
        """
        Threema Gateway. Jede Nachricht kostet Guthaben – für häufige
        Katzenmeldungen also eher nicht geeignet, hier der Vollständigkeit
        halber. Bilder bräuchten Verschlüsselung und bleiben außen vor.
        """
        absender = self.kanal.get("threema_from")
        empfaenger = self.kanal.get("threema_to")
        geheimnis = self.kanal.get("threema_secret")
        if not (absender and empfaenger and geheimnis):
            raise ValueError("THREEMA_FROM, THREEMA_TO und THREEMA_SECRET nötig")
        daten = urllib.parse.urlencode({
            "from": absender, "to": empfaenger,
            "text": text, "secret": geheimnis,
        }).encode("utf-8")
        self._post("https://msgapi.threema.ch/send_simple", daten,
                   {"Content-Type": "application/x-www-form-urlencoded"})
