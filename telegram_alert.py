"""Cardiva Telegram alerts.
  python telegram_alert.py id     -> shows your chat id (send any message to your bot first)
  python telegram_alert.py test   -> sends a test message and location

Put your settings in telegram_config.json (next to this file). Never hard-code the token here.
"""
import json, os, sys, threading, time, urllib.error, urllib.parse, urllib.request
from pathlib import Path

CFG_FILE = Path(__file__).parent / "telegram_config.json"
DEFAULTS = {"token": "", "chat_id": "", "patient_name": "Patient", "age": 19, "sex": 1,
            "fallback_lat": None, "fallback_lon": None}
HOLD_S = 10          # a problem must last this long (falls alert at once)
REPEAT_S = 120       # wait this long before the next message


def config():
    try:
        c = {**DEFAULTS, **json.loads(CFG_FILE.read_text(encoding="utf-8-sig"))}
    except FileNotFoundError:
        c = dict(DEFAULTS)
    c["token"] = os.getenv("TELEGRAM_TOKEN", c["token"])        # on Render: set as environment variables
    c["chat_id"] = os.getenv("TELEGRAM_CHAT_ID", c["chat_id"])
    return c


def api(method, **params):
    url = "https://api.telegram.org/bot%s/%s" % (config()["token"], method)
    with urllib.request.urlopen(url, urllib.parse.urlencode(params).encode(), timeout=10) as r:
        return json.load(r)


def problems(v):
    out = {}
    hr = v.get("hr", v.get("ppg_pulse_rate_bpm"))
    spo2, temp = v.get("spo2"), v.get("temp")
    if spo2 is not None and spo2 < 92: out["spo2"] = "أكسجين منخفض"
    if hr is not None and hr > 120: out["hr_high"] = "نبض سريع"
    if hr is not None and hr < 40: out["hr_low"] = "نبض بطيء"
    if temp is not None and temp >= 38: out["temp"] = "حرارة عالية"
    if v.get("fall") == 1: out["fall"] = "وقوع"
    return out


def message(v, reasons, name):
    def show(x, unit):
        return "--" if x is None else "%g %s" % (round(x, 1), unit)
    return "\n".join([
        "🚨 %s في خطر!" % name,
        "السبب: " + "، ".join(reasons),
        "النبض: " + show(v.get("hr", v.get("ppg_pulse_rate_bpm")), "bpm"),
        "الأكسجين: " + show(v.get("spo2"), "%"),
        "الحرارة (تقديرية): " + show(v.get("temp"), "°C"),
        time.strftime("%Y-%m-%d %H:%M:%S"),
    ])


def send_alert(v, reasons, gps):
    c = config()
    lat, lon, note = gps if gps else (c["fallback_lat"], c["fallback_lon"], "موقع ثابت متسجل")
    text = message(v, reasons, c["patient_name"])
    text += "\nالموقع: " + (note if lat is not None else "غير متاح")
    api("sendMessage", chat_id=c["chat_id"], text=text)
    if lat is not None:
        api("sendLocation", chat_id=c["chat_id"], latitude=lat, longitude=lon)


def start(server):
    """Watch the readings inside server.py and alert from a background thread."""
    c = config()
    if not (c["token"] and c["chat_id"]):
        print("Telegram alerts OFF: fill token and chat_id in telegram_config.json")
        return

    def watch():
        since, last_sent, sent_keys, gps = {}, 0, set(), None
        while True:
            time.sleep(1)
            try:
                with server.LOCK:
                    v = dict(server.LIVE["latest_vals"])
                    fresh = bool(server.WIN) and time.time() - server.WIN[-1][0] <= 3
                if not fresh:
                    since.clear()
                    continue
                if "lat" in v and "lon" in v:
                    gps = (v["lat"], v["lon"], "موقع الـ GPS")
                found = problems(v)
                if c["age"] is not None and c["sex"] is not None:
                    if server.live(age=c["age"], sex=c["sex"]).get("alert_level") == "alert":
                        found["model"] = "الموديل شايف خطر PE"
                now = time.time()
                since = {k: since.get(k, now) for k in found}
                ready = {k for k in found if k == "fall" or now - since[k] >= HOLD_S}
                if ready and (now - last_sent >= REPEAT_S or ready - sent_keys):
                    laptop = server.LIVE.get("browser_loc")
                    where = gps or (laptop and (*laptop, "موقع اللابتوب (تقريبي)"))
                    send_alert(v, [found[k] for k in ready], where)
                    last_sent, sent_keys = now, ready
                    print("Telegram alert sent")
            except Exception as e:
                print("Telegram error:", e)

    threading.Thread(target=watch, daemon=True).start()
    print("Telegram alerts ON")


def _need_token():
    if not config()["token"]:
        print("التوكن فاضي. حطه في telegram_config.json الأول.")
        sys.exit(1)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    try:
        if cmd == "id":
            _need_token()
            found = False
            for u in api("getUpdates")["result"]:
                chat = u.get("message", {}).get("chat")
                if chat:
                    print("chat_id =", chat["id"])
                    found = True
            if not found:
                print("مفيش رسايل. افتح البوت في تليجرام، دوس Start، وابعتله 'hi' وبعدين شغّل الأمر تاني.")
        elif cmd == "test":
            _need_token()
            if not config()["chat_id"]:
                print("chat_id فاضي. شغّل 'python telegram_alert.py id' الأول وحط الرقم في telegram_config.json.")
                sys.exit(1)
            send_alert({"hr": 130, "spo2": 89, "temp": 37.0}, ["رسالة تجربة"], None)
            print("sent")
        else:
            print(__doc__)
    except urllib.error.HTTPError as e:
        hints = {401: "التوكن غلط أو اتعمله revoke.", 404: "التوكن غلط (شكله ناقص أو فيه مسافات).",
                 409: "فيه webhook على البوت. افتح api.telegram.org/bot<TOKEN>/deleteWebhook.",
                 400: "غالبًا chat_id غلط، أو لسه مدوستش Start على البوت."}
        print("Telegram HTTP error %s: %s" % (e.code, hints.get(e.code, e.reason)))
    except urllib.error.URLError as e:
        print("مشكلة اتصال بالنت/الفايروول/VPN:", e.reason)
