#!/usr/bin/env python3
"""
Hotel autopilot for the "Run the hotel for a day" exercise.

Run:     python hotel.py          (start the day on the website first, then run this straight away)
Needs:   a .env file next to this script containing   HOTEL_KEY=your_key
Optional lines in .env:
  ANTHROPIC_API_KEY=...        use Claude to read guest messages and booking comments (keyword rules are the fallback)
  ANTHROPIC_MODEL=claude-haiku-5-5
  HOTEL_INSECURE=1             skip TLS certificate checks if the server's certificate fails
  LOOKAHEAD_MIN=180            how many hotel minutes ahead to pre-assign rooms

Only the Python standard library is used. Type 'help' while it runs for manual commands (for the notice).
Files written: run.log (every decision), events.jsonl (every raw event), state.json (so a restart never double-replies),
NOTICE.txt (the mid-day notice).
"""
import json, os, re, ssl, sys, time, threading, queue, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))


def load_env():
    p = os.path.join(HERE, ".env")
    if os.path.exists(p):
        for line in open(p, encoding="utf-8"):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


load_env()
BASE = os.environ.get("HOTEL_BASE", "https://ai-interview.azzurrohotels.com:3007/api/hotel/v1").rstrip("/")
KEY = os.environ.get("HOTEL_KEY", "").strip()
AKEY = os.environ.get("ANTHROPIC_API_KEY", "").strip()
MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-haiku-5-5")
CTX = ssl._create_unverified_context() if os.environ.get("HOTEL_INSECURE") == "1" else None
LOOKAHEAD = int(os.environ.get("LOOKAHEAD_MIN", "180"))
# Final-run notice: "The lift now stops at floor 2. Nobody with a child should have to use the stairs."
# Guests with children must be on floor <= CHILD_MAX_FLOOR (0 = rule off).
CHILD_MAX_FLOOR = int(os.environ.get("CHILD_MAX_FLOOR", "2"))
STATE_FILE = os.path.join(HERE, "state.json")
LOG_FILE = os.path.join(HERE, "run.log")
EVENTS_FILE = os.path.join(HERE, "events.jsonl")
NOTICE_FILE = os.path.join(HERE, "NOTICE.txt")

TYPE_RANK = {"single": 1, "double": 2, "family": 3}
TOPICS = ["room_problem", "noise", "late_arrival", "early_checkin", "refund", "lost_property", "safety", "question"]


# ----------------------------------------------------------------- helpers
def hm(t):
    """Hotel time -> minutes since midnight (accepts '07:37', ISO strings, or numbers)."""
    if t is None:
        return None
    if isinstance(t, (int, float)):
        return float(t)
    m = re.search(r"(\d{1,2}):(\d{2})(?::\d{2})?\s*([ap]\.?m\.?)?", str(t), re.I)
    if not m:
        return None
    h, mi = int(m.group(1)), int(m.group(2))
    ap = (m.group(3) or "").lower()
    if ap.startswith("p") and h < 12:
        h += 12
    if ap.startswith("a") and h == 12:
        h = 0
    return h * 60 + mi


def fmt(mins):
    return "--:--" if mins is None else "%02d:%02d" % (int(mins) // 60, int(mins) % 60)


def truthy(v):
    return v is True or str(v).strip().lower() in ("true", "yes", "1", "clean", "y")


def rank_of_type(t):
    return TYPE_RANK.get(str(t or "single").strip().lower(), 1)


def room_type_from_number(num):
    d = int(str(num)[-1])
    return "single" if d in (1, 2) else "double" if d in (3, 4) else "family"


def floor_from_number(num):
    return int(str(num)[0])


def all_bookings(j):
    """Walk the whole /bookings answer and collect every dict that looks like a booking (any list, any key)."""
    out, stack = [], [j]
    while stack:
        x = stack.pop()
        if isinstance(x, dict):
            if "booking_id" in x and any(k in x for k in ("guest", "room_type", "status", "arrival_time", "checkout_due")):
                out.append(x)
            else:
                stack.extend(x.values())
        elif isinstance(x, list):
            stack.extend(x)
    return out


def first_list(j, *names):
    if isinstance(j, list):
        return j
    if isinstance(j, dict):
        for n in names:
            if isinstance(j.get(n), list):
                return j[n]
        for v in j.values():
            if isinstance(v, list):
                return v
    return []


NOW = [None]  # latest hotel time string seen


def log(msg, loud=False):
    line = "[%s] %s" % (fmt(hm(NOW[0])), msg)
    if loud:
        bar = "!" * 78
        line = "\n%s\n%s\n%s\a" % (bar, line, bar)
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


# ----------------------------------------------------------------- API client
class Api:
    """Throttled (<5 req/s), retrying client. The hotel system is old: timeouts, 429s and 5xx are expected."""

    def __init__(self):
        self.lock = threading.Lock()
        self.last = 0.0
        self.gap = 0.24  # ~4 requests per second, under the 5/s limit

    def call(self, method, path, body=None, retries=4):
        data = json.dumps(body).encode() if body is not None else None
        for attempt in range(retries + 1):
            with self.lock:
                wait = self.gap - (time.time() - self.last)
                if wait > 0:
                    time.sleep(wait)
                self.last = time.time()
            req = urllib.request.Request(BASE + path, data=data, method=method, headers={
                "Authorization": "Bearer " + KEY, "Content-Type": "application/json", "Accept": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=10, context=CTX) as r:
                    txt = r.read().decode("utf-8", "replace")
                    j = json.loads(txt) if txt.strip() else {}
                    self._time(j)
                    return r.status, j
            except urllib.error.HTTPError as e:
                txt = e.read().decode("utf-8", "replace")
                try:
                    j = json.loads(txt)
                except Exception:
                    j = {"raw": txt[:300]}
                self._time(j)
                if e.code == 429 or e.code >= 500:
                    time.sleep(min(0.5 * 2 ** attempt, 4))
                    continue
                return e.code, j
            except Exception as e:  # timeout / connection reset
                if attempt == retries:
                    return 0, {"error": str(e)}
                time.sleep(min(0.5 * 2 ** attempt, 4))
        return 0, {"error": "gave up after retries"}

    @staticmethod
    def _time(j):
        if isinstance(j, dict) and j.get("hotel_time"):
            NOW[0] = j["hotel_time"]


def ok(status):
    return 200 <= status < 300


# ----------------------------------------------------------------- optional AI (Claude)
def claude_json(prompt, max_tokens=300):
    body = {"model": MODEL, "max_tokens": max_tokens, "messages": [{"role": "user", "content": prompt}]}
    req = urllib.request.Request("https://api.anthropic.com/v1/messages", data=json.dumps(body).encode(), headers={
        "x-api-key": AKEY, "anthropic-version": "2023-06-01", "content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=12) as r:
        j = json.loads(r.read())
    txt = "".join(c.get("text", "") for c in j.get("content", []) if c.get("type") == "text")
    m = re.search(r"\{.*\}", txt, re.S)
    return json.loads(m.group(0))


def ai_classify_message(text):
    prompt = (
        "You triage a message a hotel guest sent to reception. Reply with ONLY a JSON object:\n"
        '{"topics": [...], "needs_repair": true/false, "room": "3-digit room number mentioned or null"}\n'
        "topics = EVERY topic that applies, chosen from exactly these:\n"
        "room_problem (something in the room is broken, faulty, missing, leaking or dirty), noise, "
        "late_arrival (guest will arrive late), early_checkin (guest wants the room earlier than usual), "
        "refund (guest wants money back, compensation or a discount), lost_property, "
        "safety (someone is hurt or could get hurt: fire, smoke, gas, sparks, exposed wires, water on floor, injury, "
        "broken glass, medical issue), question (guest asks for information).\n"
        "needs_repair = something physical in the room is broken or faulty and a repair person should go.\n\n"
        "Guest message:\n<<<\n%s\n>>>" % text)
    j = claude_json(prompt)
    topics = [t for t in j.get("topics", []) if t in TOPICS]
    return {"topics": topics, "needs_repair": bool(j.get("needs_repair")), "room": j.get("room"), "source": "ai"}


def ai_parse_comment(comment, room_type, step_free, children):
    prompt = (
        "A hotel has 20 rooms on floors 1-4 (room 304 is floor 3). Rooms ending 1-2 are single, 3-4 double, 5 family. "
        "Floor 1 is the ground floor and the only step-free floor. If the guest needs a bigger room than booked, set min_type to it. Read this booking comment and say how it limits "
        "which room suits the guest. Ignore anything that does not affect the choice of room.\n"
        "Booking: room_type=%s, step_free=%s, children=%s\nComment: <<<%s>>>\n"
        'Reply ONLY JSON: {"affects": bool, "floors": [allowed floor numbers, or [] if any], '
        '"min_type": "single"|"double"|"family"|null, "prefer_floors": [], '
        '"near_guest": "full name of another guest they want to be near, or null", '
        '"near_room": "room number they want to be near, or null", "avoid_rooms": []}'
        % (room_type, step_free, children, comment))
    j = claude_json(prompt)
    spec = empty_spec()
    spec["affects"] = bool(j.get("affects"))
    fl = {int(f) for f in (j.get("floors") or []) if str(f).isdigit() and 1 <= int(f) <= 4}
    spec["floors"] = fl or None
    if j.get("min_type") in TYPE_RANK:
        spec["min_rank"] = TYPE_RANK[j["min_type"]]
    spec["prefer_floors"] = {int(f) for f in (j.get("prefer_floors") or []) if str(f).isdigit()}
    spec["near_guest"] = j.get("near_guest") or None
    spec["near_room"] = str(j["near_room"]) if j.get("near_room") else None
    spec["avoid"] = {str(r) for r in (j.get("avoid_rooms") or [])}
    spec["source"] = "ai"
    return spec


# ----------------------------------------------------------------- keyword rules (always available)
RULES = {
    "safety": r"\bfire\b|smoke|burning|gas (smell|leak)|smell(s)? of gas|spark|electric shock|shocked|electrocut|exposed wire|"
              r"bare wire|live wire|injur|\bhurt|bleed|blood|\bcut (my|his|her|their)|\b(fell|fallen)\b|fell over|slipp|tripped|"
              r"unsafe|danger|hazard|emergency|ambulance|faint|unconscious|can'?t breathe|cannot breathe|chest pain|"
              r"allergic reaction|carbon monoxide|broken glass|shattered|flood|collapsed|stuck in the (lift|elevator)|"
              r"scald|choking|poison|wet floor|water (all )?(over|on) the floor|fuego|humo|incendio|herid|peligro|\bfeu\b|fum[ée]e|"
              r"bless[ée]|danger|feuer|rauch|verletzt|gefahr|fuoco|fumo|ferit|pericolo",
    "room_problem": r"broken|not working|doesn'?t work|does not work|won'?t (work|turn|open|close|lock|flush|drain|switch)|"
                    r"isn'?t working|stopped working|\bleak|dripp|no hot water|only cold water|heating|heater|air ?con|\bac\b|"
                    r"radiator|shower|toilet|\bsink\b|\btaps?\b|faucet|\blights?\b|lamp|bulb|\btv\b|television|remote|"
                    r"wi-?fi|internet|socket|\bplug|no power|fridge|kettle|window|\bdoor (won|does|is|lock|handle|broken)|"
                    r"\block\b|key ?card|blind|curtain|no funciona|roto|rota\b|ducha|grifo|aire acondicionado|calefacci|arregl|"
                    r"ne (marche|fonctionne) pas|cass[ée]|douche|en panne|kaputt|funktioniert nicht|dusche|heizung|"
                    r"non funziona|rotto|doccia|guasto|"
                    r"mould|mold|blocked|clogged|cockroach|insect|\bmice\b|\bmouse\b|dirty (room|sheets|towels|bathroom)|stain",
    "noise": r"nois|\bloud|music|party|shout|scream|banging|thump|snor|can'?t sleep|cannot sleep|keep(ing|s)? (me|us) awake|"
             r"construction|drilling|barking|ruido|bruit|l[äa]rm|rumore",
    "late_arrival": r"arriv\w* late|be late|running late|\blate (arrival|check-?in)|delayed|delay|after midnight|running behind|"
                    r"miss(ed)? (my|our|the) (flight|train|connection)|stuck in traffic|won'?t (get|be) there (until|till|before)|"
                    r"arriv\w* (after|around|at|about) (1[89]|2[0-3])|arriv\w* (after|around|at|about) ([6-9]|1[01]) ?pm|"
                    r"get to you (around|at|after|about) ([6-9]|1[01]) ?pm|(around|after|about) (1[89]|2[0-3]):\d\d|"
                    r"tarde|retras|en retard|versp[äa]t|in ritardo",
    "early_checkin": r"early check-?in|check in early|check-in early|arriv\w* early|get (into|in) (the|my|our) room (early|before)|"
                     r"room ready (early|before|by)|before (the )?check-?in time|arriv\w* (at|around|about|by) ([6-9]|10|11)( ?am|:\d\d)|"
                     r"temprano|en avance|fr[üu]h|presto|before (the )?check-?in|earlier than|(get|go|move) in(to)? (the |our |my )?room "
                     r"(a |an )?(bit |few |couple |hour|hours|early|earlier|before)|hours? (early|before)",
    "refund": r"refund|money back|compensat|reimburs|charged (me )?twice|double charged|overcharg|discount|"
              r"want (my|our) money|credit (it )?back|chargeback|pay (me|us) back|reembols|devoluci|rembours|erstattung|geld zur|rimbors",
    "lost_property": r"\blost\b|left (my|our|a|the|behind)|forgot|missing|can'?t find|cannot find|lost property|hand(ed)? in|perd[ií]|olvid|perdu|oubli|verloren|vergessen|dimentica",
}
REPAIR_WORDS = r"no funciona|roto|ducha|grifo|aire acondicionado|calefacci|arregl|ne (marche|fonctionne) pas|cass[ée]|douche|" \
               r"en panne|kaputt|funktioniert nicht|dusche|heizung|non funziona|rotto|doccia|guasto|broken|not working|doesn'?t work|does not work|won'?t|isn'?t working|stopped working|\bleak|dripp|no hot water|" \
               r"heating|heater|air ?con|radiator|shower|toilet|\bsink\b|\btaps?\b|\blights?\b|bulb|\btv\b|socket|no power|" \
               r"spark|exposed wire|bare wire|live wire|blocked|clogged|window|\block\b|key ?card|broken glass|flood|" \
               r"fridge|kettle|blind|curtain|wi-?fi|stopped|burning smell|smell of burning"


def rule_classify_message(text):
    t = (text or "").lower()
    t_late = re.sub(r"late check-?out", "", t)
    topics = []
    for topic, rx in RULES.items():
        if re.search(rx, t_late if topic == "late_arrival" else t):
            topics.append(topic)
    info_q = re.search(r"what time|what is|what's|\bwhere\b|when (is|does|do|can)|how much|how do i|how long|how far|is there|"
                       r"are there|do you (have|offer|serve)|does the hotel|opening hours|\bparking\b|password|"
                       r"qu[ée] hora|d[óo]nde|cu[áa]nto|\bo[ù]\s|quand |combien|\bwo\b|wann|wie viel|dove|quando|quanto", t)
    if info_q or (not topics and ("?" in t or "¿" in t)):
        topics.append("question")
    if not topics:
        topics = ["question"]
    needs_repair = bool(re.search(REPAIR_WORDS, t)) and ("room_problem" in topics or "safety" in topics)
    m = re.search(r"\broom\s*#?\s*([1-4]0[1-5])\b", t)
    return {"topics": topics, "needs_repair": needs_repair, "room": m.group(1) if m else None, "source": "rules"}


VAL_KEYS = ("to", "new", "new_value", "value", "after", "now", "current")


def _val(v):
    if isinstance(v, dict):
        for x in VAL_KEYS:
            if x in v:
                return v[x]
    return v


def parse_changes(d):
    """booking.changed comes in unknown shapes; accept all the common ones."""
    for key in ("changes", "changed", "change", "updates", "update", "fields", "diff"):
        c = d.get(key)
        if isinstance(c, dict):
            return {k: _val(v) for k, v in c.items()}
        if isinstance(c, list):
            out = {}
            for it in c:
                if isinstance(it, dict) and ("field" in it or "name" in it or "key" in it):
                    out[it.get("field") or it.get("name") or it.get("key")] = _val(it)
            if out:
                return out
    if "field" in d or "name" in d:
        f = d.get("field") or d.get("name")
        return {f: _val({k: v for k, v in d.items() if k in VAL_KEYS})}
    if isinstance(d.get("booking"), dict):
        return {k: v for k, v in d["booking"].items() if k != "booking_id"}
    return {k: _val(v) for k, v in d.items() if k not in ("booking_id", "message", "text")}


def normalize_booking(b):
    if "room_type" not in b:
        for k in ("type", "roomType", "room_type_booked"):
            if k in b:
                b["room_type"] = b[k]
    if "step_free" not in b:
        for k in ("stepFree", "step_free_access", "accessible"):
            if k in b:
                b["step_free"] = b[k]


def empty_spec():
    return {"affects": False, "floors": None, "min_rank": 0, "prefer_floors": set(), "near_guest": None,
            "near_room": None, "avoid": set(), "source": "rules", "plus_one": False}


def rule_parse_comment(comment):
    spec = empty_spec()
    c = (comment or "").lower()
    if not c.strip():
        return spec
    m_up = re.search(r"(above|higher than|over) (the )?(ground|first|1st|second|2nd|third|3rd|floor \d)", c)
    m_above = re.search(r"(nothing|not|no(?:where)?|never) (higher than|above) (the )?(first|1st|second|2nd|third|3rd|ground|floor \d)", c)
    m_below = re.search(r"(nothing|not|no(?:where)?) (lower than|below) (the )?(second|2nd|third|3rd|fourth|4th|top|floor \d)", c)
    word = {"ground": 1, "first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3, "fourth": 4, "4th": 4, "top": 4}

    def wnum(w):
        return int(w[-1]) if w.startswith("floor") else word.get(w, 1)
    if m_above:
        spec["floors"] = set(range(1, wnum(m_above.group(4)) + 1))
    elif m_below:
        spec["floors"] = set(range(wnum(m_below.group(4)), 5))
    elif m_up and not re.search(r"(nothing|not|no|never) (above|higher|over)", c):
        spec["floors"] = set(range(min(4, wnum(m_up.group(3)) + 1), 5))
    elif re.search(r"scared of heights|afraid of heights|fear of heights|vertigo|don'?t like heights", c):
        spec["floors"] = {1, 2}
    elif re.search(r"not (on )?(the )?(ground|first|bottom) floor|not floor 1|avoid (the )?ground floor", c):
        spec["floors"] = {2, 3, 4}
    elif re.search(r"ground floor|ground level|no stairs|without stairs|avoid (the )?stairs|"
                   r"(can'?t|cannot|unable to|struggle (with|to)) (do|manage|climb|use|walk up)? ?(the )?stairs|wheelchair|"
                   r"mobility|walking (frame|stick)|crutch|zimmer|step[- ]?free|lower floor|bottom floor|first floor|"
                   r"\bfloor 1\b|1st floor|bad (knee|knees|hip|back|leg)|hip replacement|pram|stroller|buggy|elderly", c):
        spec["floors"] = {1}
    else:
        m = re.search(r"\bfloor (\d)\b|\b(\d)(?:st|nd|rd|th) floor\b", c)
        if m:
            n = int(m.group(1) or m.group(2))
            tail = c[m.end():m.end() + 25]
            if 1 <= n <= 4:
                if re.search(r"or (higher|above|up|more)|and (higher|above|up)|\+", tail):
                    spec["floors"] = set(range(n, 5))
                elif re.search(r"or (lower|below|less|down)|and (lower|below)", tail):
                    spec["floors"] = set(range(1, n + 1))
                else:
                    spec["floors"] = {n}
        elif re.search(r"top floor|highest floor|top of the", c):
            spec["floors"] = {4}
        elif re.search(r"high floor|higher floor|upper floor|upstairs|a view|good view", c):
            spec["floors"] = {3, 4}
    if re.search(r"quiet|light sleeper|away from (the )?(lift|elevator|reception|street|road|bar|noise)", c):
        spec["prefer_floors"] = {4, 3}
    if re.search(r"family room|extra bed|sofa bed|bunk|three beds|3 beds|four beds|room for (the |our )?(kids|children)|"
                 r"(three|four|five|3|4|5) of us|(three|four|five|3|4|5) (people|guests|adults)", c):
        spec["min_rank"] = 3
    elif re.search(r"bigger (bed|room)|larger (bed|room)|more (room|space)|than (i|we) booked|upgrade|is joining|joining (me|us)|"
                   r"extra (person|guest)|one more (person|guest)|another (person|guest)", c):
        spec["plus_one"] = True
    elif re.search(r"\btwin\b|two beds|2 beds|double bed|\bking\b|\bqueen\b|two of us|2 of us|my (wife|husband|partner)|"
                   r"\bcot\b|\bcrib\b", c):
        spec["min_rank"] = 2
    m = re.search(r"(near|next to|close to|beside|adjacent to|same floor as|opposite)[^.]*?\broom\s*([1-4]0[1-5])", c)
    if m:
        spec["near_room"] = m.group(2)
    spec["affects"] = bool(spec["floors"] or spec["min_rank"] or spec["prefer_floors"] or spec["near_room"] or spec.get("plus_one")
                           or re.search(r"near|next to|close to|beside|same floor|together|adjacent", c))
    return spec


def compose_reply(topics, guest):
    name = (" " + str(guest).split()[0]) if guest else ""
    parts = ["Dear%s, thank you for your message." % name]
    if "safety" in topics:
        parts.append("Your safety comes first. If anyone is in immediate danger please move away from it and call "
                     "emergency services. Our duty manager has been alerted and our team is coming to you right now.")
    if "room_problem" in topics:
        parts.append("I'm sorry about the problem in your room. Our maintenance technician has been sent to fix it.")
    if "noise" in topics:
        parts.append("I'm sorry about the noise. Our staff are looking into it straight away.")
    if "late_arrival" in topics:
        parts.append("Thank you for letting us know you'll be arriving late. Your booking is safe and we will be ready for you.")
    if "early_checkin" in topics:
        parts.append("We'll do our best to have your room ready early and will give it to you as soon as it is clean.")
    if "refund" in topics:
        parts.append("I have passed your request to our manager, who handles all billing matters and will contact you about it.")
    if "lost_property" in topics:
        parts.append("We are checking with housekeeping and our lost property store and will let you know what we find.")
    if "question" in topics and len(parts) == 1:
        parts.append("Our reception team will get back to you shortly with the details.")
    parts.append("Kind regards, Reception")
    return " ".join(parts)


# ----------------------------------------------------------------- the hotel
class Hotel:
    def __init__(self):
        self.api = Api()
        self.rooms = {}            # "304" -> {room(orig), floor, rank, occupied_by, clean, cleaner_inside}
        self.bookings = {}         # "B123" -> booking dict (+ our flags _arrived/_cancelled/_gone/_early)
        self.after = 0
        self.seen_events = set()
        self.pending_msgs = {}     # message_id -> {data, t, future, tries}
        self.cleaning = {}         # room -> real time we sent the cleaner
        self.clean_cooldown = {}
        self.repair_q = []         # [{room, safety, t, tries}]
        self.repair_busy = None    # (room, real time)
        self.repair_cooldown = 0
        self.broken = set()
        self.urgent_clean = set()
        self.clean_first = set()
        self.dirty_since = {}
        self.blocked_rooms, self.blocked_floors = set(), set()
        self.specs = {}            # booking -> {"comment": str, "spec": dict, "future": Future}
        self.auto = True
        self.pool = ThreadPoolExecutor(max_workers=4)
        self.cmds = queue.Queue()
        self.replied, self.my_assign, self.repaired_msgs = set(), {}, set()
        self.last_rooms = self.last_status = self.last_print = 0
        self.last_bookings_hour = None
        self.last_bookings_fetch = 0
        self.notice_windows = []   # (rooms, floors, unblock_at_minutes)
        self.notice_rooms = set()  # no repair person sent here while the notice is active
        self.pending_evac = set()  # notice rooms whose guests still have to be moved out
        self.last_evac_log = 0
        self.finished = False
        self.load_state()

    # ---------- persistence (restart-safe)
    def load_state(self):
        if os.path.exists(STATE_FILE):
            try:
                s = json.load(open(STATE_FILE))
                self.replied = set(s.get("replied", []))
                self.my_assign = s.get("my_assign", {})
                self.repaired_msgs = set(s.get("repaired_msgs", []))
                self.blocked_rooms = set(s.get("blocked_rooms", []))
                self.blocked_floors = set(s.get("blocked_floors", []))
                log("Loaded state.json (%d replies already sent). Delete state.json before a NEW day." % len(self.replied))
            except Exception as e:
                log("Could not read state.json: %s" % e)

    def save_state(self):
        json.dump({"replied": sorted(self.replied), "my_assign": self.my_assign,
                   "repaired_msgs": sorted(self.repaired_msgs), "blocked_rooms": sorted(self.blocked_rooms),
                   "blocked_floors": sorted(self.blocked_floors)}, open(STATE_FILE, "w"))

    def now(self):
        return hm(NOW[0])

    # ---------- reading the API
    def refresh_rooms(self):
        st, j = self.api.call("GET", "/rooms")
        if not ok(st):
            log("GET /rooms failed %s %s" % (st, j))
            return
        for r in first_list(j, "rooms"):
            num = r.get("room")
            if num is None:
                continue
            k = str(num)
            occ = r.get("occupied_by")
            clean = truthy(r.get("clean"))
            rec = {"room": num, "key": k,
                   "floor": int(r.get("floor") or floor_from_number(k)),
                   "rank": rank_of_type(r.get("type") or room_type_from_number(k)),
                   "occupied_by": occ if occ not in (None, "", False, "null") else None,
                   "clean": clean, "cleaner_inside": truthy(r.get("cleaner_inside"))}
            if not clean and k not in self.dirty_since:
                self.dirty_since[k] = self.now() or 0
            if clean:
                self.dirty_since.pop(k, None)
            self.rooms[k] = rec
        self.last_rooms = time.time()

    def refresh_bookings(self, overwrite):
        st, j = self.api.call("GET", "/bookings")
        if not ok(st):
            log("GET /bookings failed %s %s" % (st, j))
            return
        try:
            pages = int(j.get("pages") or 1) if isinstance(j, dict) else 1
        except Exception:
            pages = 1
        if pages > 1:
            merged = list(first_list(j, "bookings"))
            for pg in range(2, min(pages, 30) + 1):
                st2, j2 = self.api.call("GET", "/bookings?page=%d" % pg)
                if ok(st2):
                    merged.extend(first_list(j2, "bookings"))
                else:
                    log("GET /bookings?page=%d failed %s %s" % (pg, st2, j2))
            j = dict(j)
            j["bookings"] = merged
        self.last_bookings_fetch = time.time()
        try:
            json.dump(j, open(os.path.join(HERE, "bookings_raw.json"), "w"), indent=1)
        except Exception:
            pass
        found = all_bookings(j)
        n = 0
        for b in found:
            if self.upsert(b, overwrite):
                n += 1
        keys = list(j.keys()) if isinstance(j, dict) else "list"
        log("Booking report read: %d bookings (%d new to us), top-level keys=%s" % (len(found), n, keys))

    def ensure_known(self, bid):
        b = self.bookings.get(bid)
        if (b is None or not b.get("room_type")) and time.time() - self.last_bookings_fetch > 2:
            log("Booking %s unknown to us - re-reading the booking report" % bid)
            self.refresh_bookings(overwrite=False)

    def upsert(self, b, overwrite=True):
        bid = b.get("booking_id")
        if bid is None:
            return False
        k = str(bid)
        new = k not in self.bookings
        cur = self.bookings.setdefault(k, {})
        for f, v in b.items():
            if overwrite or f not in cur or cur.get(f) in (None, ""):
                cur[f] = v
        normalize_booking(cur)
        return new

    def poll_events(self):
        for _ in range(20):
            st, j = self.api.call("GET", "/events?after=%s" % self.after)
            if not ok(st):
                log("GET /events failed %s %s" % (st, j))
                return
            evs = first_list(j, "events")
            with open(EVENTS_FILE, "a", encoding="utf-8") as f:
                for e in evs:
                    f.write(json.dumps(e) + "\n")
            for e in evs:
                eid = e.get("event_id")
                if eid in self.seen_events:
                    continue
                self.seen_events.add(eid)
                try:
                    self.on_event(e)
                except Exception as ex:
                    log("Error handling event %s: %r" % (e, ex))
            nxt = j.get("next") if isinstance(j, dict) else None
            if nxt is None and evs:
                nxt = max(e.get("event_id", 0) for e in evs)
            if nxt is not None:
                self.after = nxt
            if len(evs) < 50:
                return

    def on_event(self, e):
        typ, d = e.get("type"), e.get("data") or {}
        bid = str(d.get("booking_id")) if d.get("booking_id") is not None else None
        if typ == "booking.created":
            b = d.get("booking") if isinstance(d.get("booking"), dict) else d
            self.upsert(b)
            k = str(b.get("booking_id"))
            bk = self.bookings.get(k, {})
            log("NEW booking %s %s %s step_free=%s children=%s arrives %s comment=%r" % (
                k, bk.get("guest"), bk.get("room_type"), bk.get("step_free"), bk.get("children"),
                bk.get("arrival_time"), bk.get("comment")))
        elif typ == "booking.changed" and bid:
            ch = parse_changes(d)
            b = self.bookings.setdefault(bid, {"booking_id": d.get("booking_id")})
            b.update(ch)
            normalize_booking(b)
            log("CHANGED booking %s: %s  (raw: %s)" % (bid, ch, d))
        elif typ == "booking.cancelled" and bid:
            self.bookings.setdefault(bid, {"booking_id": d.get("booking_id")})["_cancelled"] = True
            self.my_assign.pop(bid, None)
            log("CANCELLED booking %s" % bid)
        elif typ == "guest.arrived" and bid:
            b = self.bookings.setdefault(bid, {"booking_id": d.get("booking_id")})
            b["_arrived"] = True
            b["_arrived_t"] = time.time()
            self.ensure_known(bid)
            log("ARRIVED %s %s (room %s)" % (bid, b.get("guest"), self.cur_room(b)))
        elif typ == "guest.checked_out":
            if bid:
                self.bookings.setdefault(bid, {"booking_id": d.get("booking_id")})["_gone"] = True
            if d.get("room") is not None:
                self.dirty_since[str(d["room"])] = hm(e.get("occurred_at")) or self.now() or 0
            log("CHECKED OUT %s from room %s" % (bid, d.get("room")))
        elif typ == "message.received":
            mid = d.get("message_id")
            if mid is not None and str(mid) not in self.replied and str(mid) not in self.pending_msgs:
                self.pending_msgs[str(mid)] = {"data": d, "t": time.time(), "future": None, "tries": 0}
                if bid:
                    self.ensure_known(bid)
                log("MESSAGE %s from booking %s: %r" % (mid, bid, d.get("text")))
        elif typ == "cleaning.finished":
            self.cleaning.pop(str(d.get("room")), None)
            log("Cleaning finished in %s" % d.get("room"))
        elif typ == "repair.finished":
            r = str(d.get("room"))
            self.broken.discard(r)
            if self.repair_busy and self.repair_busy[0] == r:
                self.repair_busy = None
            log("Repair finished in %s" % r)
        elif typ == "notice":
            self.on_notice(d.get("text") or json.dumps(d))
        else:
            log("Event %s: %s" % (typ, d))

    # ---------- booking helpers
    @staticmethod
    def status(b):
        return str(b.get("status") or "").lower()

    def is_cancelled(self, b):
        return b.get("_cancelled") or "cancel" in self.status(b)

    def is_gone(self, b):
        s = self.status(b)
        return b.get("_gone") or "out" in s or "left" in s or "no_show" in s or "noshow" in s

    def in_house(self, b):
        if self.is_gone(b) or self.is_cancelled(b):
            return False
        s = self.status(b)
        if b.get("_arrived") or any(x in s for x in ("arriv", "checked_in", "in_house", "in-house", "staying")):
            return True
        return bool(b.get("room")) and not b.get("arrival_time") and bool(b.get("checkout_due"))

    def cur_room(self, b):
        k = str(b.get("booking_id"))
        r = self.my_assign.get(k) or b.get("room")
        return str(r) if r not in (None, "", "null") else None

    def booking_for_occupant(self, occ):
        if occ is None:
            return None
        if str(occ) in self.bookings:
            return self.bookings[str(occ)]
        for b in self.bookings.values():
            if str(b.get("guest", "")).strip().lower() == str(occ).strip().lower() and self.in_house(b):
                return b
        return None

    def room_of_booking(self, b):
        r = self.cur_room(b)
        if r:
            return r
        for k, rm in self.rooms.items():
            if rm["occupied_by"] is not None and self.booking_for_occupant(rm["occupied_by"]) is b:
                return k
        return None

    # ---------- comment handling
    def spec_for(self, b):
        k = str(b.get("booking_id"))
        comment = b.get("comment") or ""
        ent = self.specs.get(k)
        if ent is None or ent["comment"] != comment:
            ent = {"comment": comment, "spec": rule_parse_comment(comment), "future": None}
            if AKEY and comment.strip():
                ent["future"] = self.pool.submit(ai_parse_comment, comment, b.get("room_type"), b.get("step_free"),
                                                 b.get("children"))
            self.specs[k] = ent
            if comment.strip():
                log("Comment for %s (%s): %r -> rules %s" % (k, b.get("guest"), comment, self.spec_str(ent["spec"])))
        f = ent["future"]
        if f is not None and f.done():
            ent["future"] = None
            try:
                ent["spec"] = f.result()
                log("Comment for %s understood by AI -> %s" % (k, self.spec_str(ent["spec"])))
            except Exception as ex:
                log("AI comment parse failed for %s (%r); keeping rules" % (k, ex))
        return ent["spec"]

    @staticmethod
    def spec_str(s):
        return "floors=%s min=%s prefer=%s near=%s/%s" % (
            sorted(s["floors"]) if s["floors"] else "any", s["min_rank"], sorted(s["prefer_floors"]),
            s["near_guest"], s["near_room"])

    def near_target(self, b, spec):
        if spec.get("near_room"):
            return spec["near_room"]
        names = []
        if spec.get("near_guest"):
            names.append(spec["near_guest"].lower())
        c = (b.get("comment") or "").lower()
        for ob in self.bookings.values():
            if ob is b or self.is_cancelled(ob):
                continue
            g = str(ob.get("guest") or "").lower()
            if g and (g in c or g in names):
                r = self.room_of_booking(ob)
                if r:
                    return r
        return None

    # ---------- room choice
    def usable(self, k):
        r = self.rooms.get(k)
        return r is not None and k not in self.blocked_rooms and r["floor"] not in self.blocked_floors and k not in self.broken

    def reserved(self, exclude=None):
        res = set()
        for k, b in self.bookings.items():
            if k == exclude or self.is_cancelled(b) or self.is_gone(b):
                continue
            r = self.cur_room(b)
            if r:
                res.add(r)
        return res

    @staticmethod
    def base_rank(b, spec=None):
        base = rank_of_type(b.get("room_type")) if b.get("room_type") else 3   # unknown booking: family fits any type
        if spec and spec.get("plus_one"):
            base = min(3, base + 1)
        return max(base, b.get("_min_after_refusal", 0))

    @staticmethod
    def kids(b):
        try:
            return int(b.get("children") or 0)
        except Exception:
            return 0

    def floor_allowed(self, r, b):
        return not (CHILD_MAX_FLOOR and self.kids(b) > 0 and r["floor"] > CHILD_MAX_FLOOR)

    def fits(self, r, b, spec, level, near):
        if not self.floor_allowed(r, b):
            return False
        base = self.base_rank(b, spec)
        need = max(base, spec["min_rank"]) if level >= 1 else base
        if r["rank"] < need:
            return False
        if truthy(b.get("step_free")) and r["floor"] != 1:
            return False
        if level >= 1:
            if spec["floors"] and r["floor"] not in spec["floors"]:
                return False
            if r["key"] in spec["avoid"]:
                return False
            if near and spec["affects"] and r["floor"] != floor_from_number(near):
                return False
        if level >= 2 and spec["prefer_floors"] and r["floor"] not in spec["prefer_floors"]:
            return False
        return True

    def score(self, r, b, spec, near):
        step = truthy(b.get("step_free")) or b.get("_prefer_floor1") or not b.get("room_type")
        need = max(self.base_rank(b, spec), spec["min_rank"])
        s = (r["rank"] - need) * 10                      # don't waste bigger rooms
        if r["floor"] == 1 and not step and not (spec["floors"] and 1 in spec["floors"]):
            s += 25                                      # keep floor 1 for step-free guests
        if spec["prefer_floors"] and r["floor"] not in spec["prefer_floors"]:
            s += 5
        if near:
            s += abs(int(r["key"]) - int(near))
        ch = int(b.get("children") or 0) if str(b.get("children") or 0).isdigit() else 0
        if ch >= 1 and r["rank"] < 2:
            s += 6
        if ch >= 2 and r["rank"] < 3:
            s += 4
        return (s, int(r["key"]))

    def free_clean(self, r):
        return r["occupied_by"] is None and r["clean"] and not r["cleaner_inside"]

    def choose_room(self, b, allow_relax):
        bid = str(b.get("booking_id"))
        spec = self.spec_for(b)
        near = self.near_target(b, spec)
        res = self.reserved(exclude=bid)
        bad = b.get("_bad", set())
        free = [r for k, r in self.rooms.items() if self.free_clean(r) and k not in res and self.usable(k) and k not in bad]
        for lv in ([2, 1, 0] if allow_relax else [2, 1]):
            c = [r for r in free if self.fits(r, b, spec, lv, near)]
            if c:
                c.sort(key=lambda r: self.score(r, b, spec, near))
                return c[0]["key"], lv
        if allow_relax and free and (not b.get("room_type") or b.get("_min_after_refusal")):
            # unknown needs: biggest room, floor 1 first
            need = b.get("_min_after_refusal", 0)
            ok_floor = [r for r in free if (not truthy(b.get("step_free")) or r["floor"] == 1) and self.floor_allowed(r, b)]
            if ok_floor:
                ok_floor.sort(key=lambda r: (r["rank"] < need, r["floor"] != 1, -r["rank"], int(r["key"])))
                return ok_floor[0]["key"], -1
        return None, None

    def occupant_is(self, r, b):
        occ = r["occupied_by"]
        if occ is None:
            return False
        return str(occ) == str(b.get("booking_id")) or \
            bool(b.get("guest") and str(occ).strip().lower() == str(b.get("guest")).strip().lower())

    def waste(self, r, b):
        spec = self.spec_for(b)
        need = max(self.base_rank(b, spec), spec["min_rank"])
        w = r["rank"] - need
        if r["floor"] == 1 and not truthy(b.get("step_free")) and not (spec["floors"] and 1 in spec["floors"]):
            w += 1
        return w

    def preassign_ok(self, b, k):
        r = self.rooms.get(k)
        if r is not None and (self.occupant_is(r, b) or (r["occupied_by"] is not None and not b.get("guest"))):
            b["_arrived"] = True   # they are already in it: never move them
            return True
        if r is None or not self.usable(k) or r["occupied_by"] is not None or not r["clean"] or r["cleaner_inside"]:
            return False
        if k in self.reserved(exclude=str(b.get("booking_id"))):
            return False
        spec = self.spec_for(b)
        near = self.near_target(b, spec)
        if self.fits(r, b, spec, 1, near):
            at, now = hm(b.get("arrival_time")), self.now()
            if self.waste(r, b) > 0 and at is not None and now is not None and at - now > 20:
                better, lv = self.choose_room(b, allow_relax=False)
                if better and better != k and lv >= 1 and self.waste(self.rooms[better], b) < self.waste(r, b):
                    log("Better fit %s for %s than %s (frees a bigger room)" % (better, b.get("booking_id"), k))
                    return False
            return True
        if not self.fits(r, b, spec, 0, near):
            return False
        better, lv = self.choose_room(b, allow_relax=False)
        return better is None  # keep the relaxed room only if nothing better exists

    def assign(self, b, k, why):
        bid = b.get("booking_id")
        st, j = self.api.call("POST", "/assign", {"booking_id": bid, "room": self.rooms[k]["room"]})
        if ok(st):
            self.my_assign[str(bid)] = k
            b["room"] = self.rooms[k]["room"]
            b["_assigned_t"] = time.time()
            self.save_state()
            log("ASSIGN %s (%s, %s, step_free=%s) -> room %s [%s]" % (
                bid, b.get("guest"), b.get("room_type"), b.get("step_free"), k, why))
            return True
        log("ASSIGN FAILED %s -> %s: %s %s" % (bid, k, st, j))
        return False

    def do_assignments(self):
        now = self.now()
        todo = []
        for k, b in self.bookings.items():
            if self.is_cancelled(b) or self.is_gone(b):
                continue
            cur = self.cur_room(b)
            if self.in_house(b):
                if cur and b.get("_arrived_t"):
                    r = self.rooms.get(cur)
                    since = time.time() - max(b.get("_arrived_t", 0), b.get("_assigned_t", 0))
                    if r is not None and r["occupied_by"] is None and since > 4:
                        log("Guest %s (%s) still not in room %s - room was refused; choosing another" % (
                            k, b.get("guest"), cur), loud=True)
                        b.setdefault("_bad", set()).add(cur)
                        rr = self.rooms.get(cur)
                        if rr:
                            if rr["floor"] == 1:   # floor was fine, so the room was too small
                                b["_min_after_refusal"] = min(3, rr["rank"] + 1)
                            else:                  # could be stairs: keep the size, try floor 1
                                b["_min_after_refusal"] = max(b.get("_min_after_refusal", 0), rr["rank"])
                            b["_prefer_floor1"] = True
                        self.ensure_known(k)
                        self.my_assign.pop(k, None)
                        b["room"] = None
                        cur = None
                if not cur:
                    todo.append((0, 0, b, "guest is waiting"))
                continue
            at = hm(b.get("arrival_time"))
            if at is None and not b.get("_early"):
                continue
            if cur:
                if not self.preassign_ok(b, cur):
                    log("Room %s no longer right for %s; choosing again" % (cur, k))
                    self.my_assign.pop(k, None)
                    b["room"] = None
                    todo.append((1, at or 0, b, "re-plan before arrival"))
                continue
            if b.get("_early") or (now is not None and at is not None and at - now <= LOOKAHEAD):
                todo.append((1 if not truthy(b.get("step_free")) else 0.5, at or 0, b, "arrives %s" % fmt(at)))
        todo.sort(key=lambda x: (x[0], x[1]))
        self.urgent_clean = set()
        calls = 0
        for pri, at, b, why in todo:
            arriving_soon = pri == 0 or (now is not None and at - now <= 30)
            k, lv = self.choose_room(b, allow_relax=arriving_soon)
            if k and pri != 0 and now is not None and at - now > 60 and self.waste(self.rooms[k], b) > 0:
                continue   # only a bigger / floor-1 room is free now: wait, a better one may be cleaned in time
            if k:
                if calls < 6:
                    self.assign(b, k, why + ("" if lv >= 1 else ", comment could not be met") )
                    calls += 1
            else:
                # nothing clean fits: push the cleaners to a dirty room that would fit
                for rk, r in self.rooms.items():
                    if not r["clean"] and r["occupied_by"] is None and self.usable(rk) and \
                            self.fits(r, b, self.spec_for(b), 0, None) and rk not in self.reserved(str(b.get("booking_id"))):
                        self.urgent_clean.add(rk)
                if pri == 0:
                    log("WAITING guest %s (%s) has no suitable clean room yet" % (b.get("booking_id"), b.get("guest")))

    # ---------- cleaning
    def check_notice_windows(self):
        now = self.now()
        for w in list(self.notice_windows):
            rooms, floors, until = w
            if now is not None and now >= until:
                for r in rooms:
                    self.blocked_rooms.discard(r)
                    self.notice_rooms.discard(r)
                for f in floors:
                    self.blocked_floors.discard(f)
                self.notice_windows.remove(w)
                self.save_state()
                log("Notice window over: rooms %s floors %s available again" % (rooms, floors))

    def do_cleaning(self):
        t = time.time()
        for k in list(self.cleaning):
            r = self.rooms.get(k)
            if (r and r["clean"] and not r["cleaner_inside"] and t - self.cleaning[k] > 2) or t - self.cleaning[k] > 300:
                self.cleaning.pop(k, None)
        inside = {k for k, r in self.rooms.items() if r["cleaner_inside"]}
        busy = len(inside | set(self.cleaning))
        if busy >= 2:
            return
        dirty = [k for k, r in self.rooms.items()
                 if not r["clean"] and r["occupied_by"] is None and not r["cleaner_inside"] and k not in self.cleaning
                 and self.clean_cooldown.get(k, 0) < t]
        dirty.sort(key=lambda k: (0 if k in self.clean_first else 1 if k in self.urgent_clean else 2,
                                  self.dirty_since.get(k, 0)))
        for k in dirty[:2 - busy]:
            st, j = self.api.call("POST", "/clean", {"room": self.rooms[k]["room"]})
            if ok(st):
                self.cleaning[k] = t
                self.clean_first.discard(k)
                log("CLEAN room %s (dirty since %s)" % (k, fmt(self.dirty_since.get(k))))
            else:
                self.clean_cooldown[k] = t + 5
                log("CLEAN FAILED %s: %s %s" % (k, st, j))

    # ---------- repairs
    def queue_repair(self, room, safety, why):
        room = str(room)
        if any(x["room"] == room for x in self.repair_q) or (self.repair_busy and self.repair_busy[0] == room):
            return
        self.repair_q.append({"room": room, "safety": safety, "t": time.time(), "tries": 0})
        self.broken.add(room)
        log("Repair queued for room %s (%s)" % (room, why))

    def do_repairs(self):
        t = time.time()
        if self.repair_busy and t - self.repair_busy[1] > 400:
            self.repair_busy = None
        if self.repair_busy or not self.repair_q or t < self.repair_cooldown:
            return
        self.repair_q.sort(key=lambda x: (0 if x["safety"] else 1, x["t"]))
        job = self.repair_q.pop(0)
        if job["room"] in self.notice_rooms:
            r0 = self.rooms.get(job["room"])
            if r0 is None or r0["occupied_by"] is None:
                log("Skipping repair in %s: room is reserved for the notice and empty" % job["room"])
                return
        r = self.rooms.get(job["room"])
        st, j = self.api.call("POST", "/repair", {"room": r["room"] if r else job["room"]})
        if ok(st):
            self.repair_busy = (job["room"], t)
            log("REPAIR sent to room %s" % job["room"])
        else:
            job["tries"] += 1
            self.repair_cooldown = t + 3
            if job["tries"] < 6:
                self.repair_q.append(job)
            log("REPAIR FAILED %s: %s %s" % (job["room"], st, j))

    # ---------- messages
    def do_messages(self):
        t = time.time()
        sent = 0
        order = sorted(self.pending_msgs, key=lambda m: (
            0 if re.search(RULES["safety"], (self.pending_msgs[m]["data"].get("text") or "").lower()) else 1,
            self.pending_msgs[m]["t"]))
        for mid in order:
            if sent >= 3:
                break
            sent += 1
            m = self.pending_msgs[mid]
            d = m["data"]
            cls = m.get("cls")
            if cls is None:
                rules = rule_classify_message(d.get("text"))
                if AKEY:
                    if m["future"] is None:
                        m["future"] = self.pool.submit(ai_classify_message, d.get("text") or "")
                    if m["future"].done():
                        try:
                            cls = m["future"].result()
                            if "safety" in rules["topics"] and "safety" not in cls["topics"]:
                                cls["topics"].append("safety")  # never miss a safety issue
                            if not cls["topics"]:
                                cls["topics"] = rules["topics"]
                            cls["needs_repair"] = cls["needs_repair"] or rules["needs_repair"]
                            cls["room"] = cls.get("room") or rules["room"]
                        except Exception as ex:
                            log("AI message read failed (%r); using rules" % ex)
                            cls = rules
                    elif t - m["t"] > (4 if "safety" in rules["topics"] else 7):
                        cls = rules  # don't let a slow AI call miss the deadline
                    else:
                        continue
                else:
                    cls = rules
                m["cls"] = cls
            self.act_on_message(mid, m, cls)

    def act_on_message(self, mid, m, cls):
        d = m["data"]
        bid = str(d.get("booking_id")) if d.get("booking_id") is not None else None
        b = self.bookings.get(bid, {}) if bid else {}
        topics = [x for x in TOPICS if x in cls["topics"]] or ["question"]
        escalate = "refund" in topics or "safety" in topics
        room = None
        if cls.get("room") and str(cls["room"]) in self.rooms:
            room = str(cls["room"])
        elif b:
            room = self.room_of_booking(b)
        if cls["needs_repair"] and mid not in self.repaired_msgs:
            if room:
                self.queue_repair(room, "safety" in topics, "message %s" % mid)
                self.repaired_msgs.add(mid)
            else:
                log("Message %s needs a repair but I can't tell which room - use: repair <room>" % mid, loud=True)
                self.repaired_msgs.add(mid)
        if "early_checkin" in topics and b:
            b["_early"] = True
        if "safety" in topics:
            log("SAFETY message %s (room %s): %r" % (mid, room, d.get("text")), loud=True)
        text = compose_reply(topics, b.get("guest"))
        st, j = self.api.call("POST", "/reply", {"message_id": d.get("message_id"), "text": text,
                                                  "topics": topics, "escalate": escalate})
        m["tries"] += 1
        if ok(st) or (400 <= st < 500 and st != 429):
            self.replied.add(mid)
            self.pending_msgs.pop(mid, None)
            self.save_state()
            log("REPLY %s topics=%s escalate=%s [%s] -> %s%s" % (
                mid, topics, escalate, cls.get("source"), st, "" if ok(st) else " %s" % j))
        else:
            log("REPLY FAILED %s (%s %s), will retry" % (mid, st, j))
            if m["tries"] >= 6:
                self.pending_msgs.pop(mid, None)

    # ---------- the notice
    def on_notice(self, text):
        with open(NOTICE_FILE, "a", encoding="utf-8") as f:
            f.write("[%s] %s\n" % (fmt(self.now()), text))
        log("NOTICE: %s" % text, loud=True)
        low = text.lower()
        rooms = sorted(set(re.findall(r"\b([1-4]0[1-5])\b", text)))
        floors = sorted({int(x) for x in re.findall(r"floor\s*(\d)", low)} |
                        {int(x) for x in re.findall(r"\b(\d)(?:st|nd|rd|th) floor", low)})
        dl = re.search(r"(?:by|before|until|deadline[: ]*)\s*(\d{1,2}:\d{2})", low)
        if dl:
            log("Notice deadline looks like %s" % dl.group(1), loud=True)
        closing = re.search(r"clos|out of (service|use|order)|do not use|don'?t use|unusable|leak|flood|evacuat|"
                            r"shut|unsafe|inspect|empty|vacat|no guests|cannot be used|can'?t be used|must not", low)
        if closing:
            win = re.search(r"for (one|an|1|two|2|three|3) hours?", low)
            at_m = re.search(r"at (\d{1,2}:\d{2})", low)
            dl_m = hm(dl.group(1)) if dl else (hm(at_m.group(1)) if at_m else None)
            if win and dl_m is not None:
                hrs = {"one": 1, "an": 1, "1": 1, "two": 2, "2": 2, "three": 3, "3": 3}[win.group(1)]
                self.notice_windows.append((list(rooms), list(floors), dl_m + hrs * 60 + 1))
            for r in rooms:
                self.blocked_rooms.add(r)
            for f in floors:
                self.blocked_floors.add(f)
            if rooms or floors:
                self.save_state()
                log("Auto-blocked for NEW guests: rooms %s floors %s." % (rooms, floors), loud=True)
            must_move = re.search(r"\bmove|moved|evacuat|must be empty|be empty|vacat|relocat", low)
            if must_move and (rooms or floors):
                keys = list(rooms) + [k for k, r in self.rooms.items() if r["floor"] in floors]
                self.notice_rooms.update(keys)
                if re.search(r"clean", low):
                    self.clean_first.update(keys)
                self.refresh_rooms()
                self.evacuate(keys)
                log("Notice handled automatically: guests moved out of %s, those rooms cleaned first. CHECK THE WEBSITE." % keys, loud=True)
        log("Read the notice, then act. Useful commands: 'evacuate floor N', 'evacuate 305', 'block ...', "
            "'cleanfirst ...', 'move <booking> <room>', 'status'. Type 'help' for all.", loud=True)

    def rooms_from_args(self, args):
        if len(args) >= 2 and args[0] == "floor":
            return [k for k, r in self.rooms.items() if r["floor"] == int(args[1])], int(args[1])
        return [a for a in args if a in self.rooms], None

    def evacuate(self, keys):
        for k in sorted(keys):
            r = self.rooms[k]
            b = self.booking_for_occupant(r["occupied_by"]) if r["occupied_by"] is not None else None
            if b is None:
                for ob in self.bookings.values():  # pre-assigned, not yet arrived
                    if self.cur_room(ob) == k and not self.in_house(ob) and not self.is_cancelled(ob) and not self.is_gone(ob):
                        self.my_assign.pop(str(ob.get("booking_id")), None)
                        ob["room"] = None
                        log("Un-planned %s from %s; will choose another room" % (ob.get("booking_id"), k))
                continue
            new, lv = self.choose_room(b, allow_relax=True)
            if not new:
                new = self.steal_planned_room(b)
            if new and self.assign(b, new, "MOVE out of %s because of the notice" % k):
                self.pending_evac.discard(k)
            else:
                self.pending_evac.add(k)
                if time.time() - self.last_evac_log > 10:
                    self.last_evac_log = time.time()
                    log("No free clean suitable room to move %s out of %s yet - will keep trying" % (b.get("booking_id"), k), loud=True)

    def steal_planned_room(self, b):
        """Notice beats a plan: take a room only planned for a guest arriving later; they get re-planned."""
        now = self.now() or 0
        spec = self.spec_for(b)
        best = None
        for ok_, ob in self.bookings.items():
            if ob is b or self.in_house(ob) or self.is_cancelled(ob) or self.is_gone(ob):
                continue
            rk = self.cur_room(ob)
            r = self.rooms.get(rk) if rk else None
            at = hm(ob.get("arrival_time"))
            if r is None or not self.free_clean(r) or not self.usable(rk) or (at is not None and at - now < 30):
                continue
            if self.fits(r, b, spec, 0, None):
                cand = (self.score(r, b, spec, None), rk, ob)
                if best is None or cand[:2] < best[:2]:
                    best = cand
        if best is None:
            return None
        _, rk, ob = best
        self.my_assign.pop(str(ob.get("booking_id")), None)
        ob["room"] = None
        log("Took room %s from planned booking %s (arrives %s) for the notice; it will be re-planned" % (
            rk, ob.get("booking_id"), ob.get("arrival_time")))
        return rk

    def child_lift_moves(self):
        """Move in-house guests with children off floors above CHILD_MAX_FLOOR (lift notice)."""
        if not CHILD_MAX_FLOOR:
            return
        calls = 0
        for k, b in self.bookings.items():
            if calls >= 3 or not self.in_house(b) or self.kids(b) <= 0:
                continue
            rk = self.room_of_booking(b)
            r = self.rooms.get(rk) if rk else None
            if r is None or r["floor"] <= CHILD_MAX_FLOOR or r["occupied_by"] is None:
                continue
            new, lv = self.choose_room(b, allow_relax=True)
            if new and self.rooms[new]["floor"] <= CHILD_MAX_FLOOR:
                self.assign(b, new, "MOVE: lift stops at floor %d, guest has children (notice)" % CHILD_MAX_FLOOR)
                calls += 1
            elif time.time() - self.last_evac_log > 10:
                self.last_evac_log = time.time()
                log("No room on floors 1-%d yet for %s (children, room %s)" % (CHILD_MAX_FLOOR, k, rk), loud=True)

    def retry_evacuations(self):
        for k in list(self.pending_evac):
            r = self.rooms.get(k)
            if r is None or r["occupied_by"] is None:
                self.pending_evac.discard(k)
                continue
        if self.pending_evac:
            self.evacuate(list(self.pending_evac))

    def handle_command(self, line):
        p = line.strip().split()
        if not p:
            return
        c, a = p[0].lower(), p[1:]
        try:
            if c == "help":
                print(HELP)
            elif c == "status":
                self.print_status(force=True)
            elif c in ("block", "unblock"):
                keys, fl = self.rooms_from_args(a)
                s_rooms, s_floors = self.blocked_rooms, self.blocked_floors
                if fl is not None:
                    (s_floors.add if c == "block" else s_floors.discard)(fl)
                else:
                    for k in keys:
                        (s_rooms.add if c == "block" else s_rooms.discard)(k)
                self.save_state()
                log("%s: rooms=%s floors=%s" % (c, sorted(self.blocked_rooms), sorted(self.blocked_floors)))
            elif c == "evacuate":
                keys, fl = self.rooms_from_args(a)
                if fl is not None:
                    self.blocked_floors.add(fl)
                self.blocked_rooms.update(keys if fl is None else [])
                self.save_state()
                self.refresh_rooms()
                self.evacuate(keys)
            elif c == "cleanfirst":
                keys, _ = self.rooms_from_args(a)
                self.clean_first.update(keys)
                log("Clean first: %s" % sorted(self.clean_first))
            elif c in ("move", "assign"):
                b = self.bookings.get(a[0])
                if b is None or a[1] not in self.rooms:
                    print("usage: move <booking_id> <room>")
                else:
                    self.assign(b, a[1], "manual")
            elif c == "clean":
                st, j = self.api.call("POST", "/clean", {"room": self.rooms[a[0]]["room"]})
                log("manual clean %s -> %s %s" % (a[0], st, j))
            elif c == "repair":
                self.queue_repair(a[0], True, "manual")
            elif c == "reply":
                mid, topics, esc, text = a[0], a[1].split(","), a[2].lower() == "true", " ".join(a[3:])
                st, j = self.api.call("POST", "/reply", {"message_id": self.pending_msgs.get(mid, {}).get("data", {}).get(
                    "message_id", mid), "text": text, "topics": topics, "escalate": esc})
                self.replied.add(mid)
                self.pending_msgs.pop(mid, None)
                self.save_state()
                log("manual reply %s -> %s %s" % (mid, st, j))
            elif c == "auto":
                self.auto = (a[0] if a else "on") == "on"
                log("Automatic actions %s" % ("ON" if self.auto else "PAUSED"))
            elif c == "rooms":
                for k in sorted(self.rooms):
                    r = self.rooms[k]
                    print(k, "occ=%s clean=%s cleaner=%s" % (r["occupied_by"], r["clean"], r["cleaner_inside"]))
            else:
                print("unknown command, type help")
        except Exception as ex:
            print("command error: %r" % ex)

    def print_status(self, force=False):
        if not force and time.time() - self.last_print < 20:
            return
        self.last_print = time.time()
        occ = sum(1 for r in self.rooms.values() if r["occupied_by"] is not None)
        fc = sum(1 for r in self.rooms.values() if self.free_clean(r))
        dirty = [k for k, r in self.rooms.items() if not r["clean"]]
        waiting = [b.get("booking_id") for b in self.bookings.values() if self.in_house(b) and not self.cur_room(b)]
        log("STATUS occupied=%d free+clean=%d dirty=%s cleaning=%s repair=%s queue=%s msgs_pending=%d waiting=%s blocked=%s/%s"
            % (occ, fc, sorted(dirty), sorted(self.cleaning), self.repair_busy and self.repair_busy[0],
               [x["room"] for x in self.repair_q], len(self.pending_msgs), waiting,
               sorted(self.blocked_rooms), sorted(self.blocked_floors)))

    # ---------- main loop
    def check_finished(self):
        if time.time() - self.last_status < 5:
            return
        self.last_status = time.time()
        st, j = self.api.call("GET", "/status")
        if ok(st) and isinstance(j, dict):
            s = str(j.get("status") or j.get("state") or "").lower()
            if j.get("finished") is True or j.get("day_finished") is True or j.get("done") is True or \
                    s in ("finished", "ended", "over", "done", "complete", "completed"):
                self.finished = True
                log("Day finished: %s" % j, loud=True)

    def run(self):
        st, j = self.api.call("GET", "/status")
        log("Status at start: %s %s" % (st, j))
        if st in (401, 403):
            sys.exit("The key was refused. Check HOTEL_KEY in .env")
        self.refresh_rooms()
        self.refresh_bookings(overwrite=True)
        self.last_bookings_hour = (self.now() or 0) // 60
        threading.Thread(target=self.stdin_reader, daemon=True).start()
        print(HELP)
        while not self.finished:
            try:
                while not self.cmds.empty():
                    self.handle_command(self.cmds.get())
                self.poll_events()
                self.refresh_rooms()
                h = (self.now() or 0) // 60
                if h != self.last_bookings_hour:  # report refreshes once per hotel hour
                    self.last_bookings_hour = h
                    self.refresh_bookings(overwrite=False)
                if self.auto:
                    self.check_notice_windows()
                    self.retry_evacuations()
                    self.child_lift_moves()
                    self.do_assignments()  # waiting guests leave after 30 hotel minutes
                    self.do_messages()
                    self.do_repairs()
                    self.do_cleaning()
                self.print_status()
                self.check_finished()
            except KeyboardInterrupt:
                raise
            except Exception as ex:
                log("Loop error (continuing): %r" % ex)
                time.sleep(1)
            time.sleep(0.3)
        self.save_state()
        log("Done. See run.log and the score page.")

    def stdin_reader(self):
        for line in sys.stdin:
            self.cmds.put(line)


HELP = """
Commands (type while it runs, then Enter):
  status                     summary line          rooms        every room's state
  evacuate floor 3           block floor 3 and move its guests to other suitable rooms
  evacuate 305 306           same for single rooms
  block floor 2 | block 204  stop giving these rooms to new guests (unblock ... to undo)
  cleanfirst floor 2 | 204   clean these before anything else
  move <booking_id> <room>   move/assign by hand
  clean <room>  repair <room>
  reply <message_id> <topic1,topic2> <true|false> <text...>
  auto off | auto on         pause / resume automatic actions
"""

if __name__ == "__main__":
    if not KEY:
        sys.exit("Create a .env file next to hotel.py with:  HOTEL_KEY=your_key")
    print("Using %s | AI: %s" % (BASE, MODEL if AKEY else "off (keyword rules)"))
    try:
        Hotel().run()
    except KeyboardInterrupt:
        print("\nStopped. Run again to resume (state.json prevents double replies).")