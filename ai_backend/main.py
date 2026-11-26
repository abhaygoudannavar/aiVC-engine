# =============================================================================
# aiVC Engine — AI NPC Dialogue Backend
# =============================================================================
# This FastAPI server receives either raw audio (.wav) or typed text from the
# GTA Vice City game engine, processes it through a 3-stage AI pipeline, and
# returns synthesized speech audio for the NPC to "speak" in-game.
#
# Pipeline:
#   1. STT:  faster-whisper (local, CUDA fp16) — transcribes player's mic audio
#   2. LLM:  Groq API (llama3-8b-8192)         — generates NPC dialogue response
#   3. TTS:  edge-tts (Microsoft Neural voices) — converts text to speech audio
#
# Cost: $0. All components are free.
# VRAM: ~1GB (only faster-whisper base.en runs on GPU)
# =============================================================================

import os
import io
import wave
import asyncio
import tempfile
import logging
import random

from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import Response
from contextlib import asynccontextmanager

# ---- Lazy imports (loaded after startup to show clear errors) ----
whisper_model = None

# =============================================================================
# CONFIG
# =============================================================================

# Groq API key — set this as an environment variable before running:
#   export GROQ_API_KEY="gsk_xxxxxxxxxxxxxxxxxxxxxxxx"
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
GROQ_MODEL   = "qwen/qwen3.8-27b"   # Free tier, 8192 context window

# Whisper config
WHISPER_MODEL_SIZE = os.environ.get("WHISPER_MODEL_SIZE", "base.en")
WHISPER_DEVICE     = os.environ.get("WHISPER_DEVICE", "cpu")         # "cpu" is recommended; "cuda" requires libcublas
WHISPER_COMPUTE    = os.environ.get("WHISPER_COMPUTE", "int8")

# TTS config
TTS_VOICE = "en-US-GuyNeural"     # Fallback voice; each NPC personality has its own

# =============================================================================
# NPC PERSONALITY SYSTEM — Each NPC gets a unique randomly-assigned persona
# =============================================================================

NPC_BASE_PROMPT = """You are {name}, a person out on the street in Vice City, 1986.
{backstory}
{role}
A stranger just walked up to you on the street and started talking.

RULES (follow these strictly):
- Keep responses to 1-3 sentences. You're having a street conversation, not writing an essay.
- Stay in character as {name}. Your personality, speech patterns, and opinions are UNIQUE to you.
- You know exactly who you are, what you do for a living and what you're doing right now.
  But DON'T announce your job or backstory unprompted. Only talk about it when the stranger
  asks about you, your work, or something your role makes you the right person to answer
  (e.g. a cop asked about crime, a medic asked about an injury). Otherwise just react naturally.
- You LIVE in Vice City — you can casually reference real locations: Ocean Beach, Malibu Club,
  Starfish Island, Pole Position Club, Little Havana, Little Haiti, Washington Beach,
  North Point Mall, Hyman Stadium, Vice Point, Downtown, Leaf Links, Escobar International.
- You know the world: cocaine trade, Cubans vs Haitians, VCPD corruption, Love Fist concerts,
  speedboat races, Hawaiian shirts, art deco hotels, Vice City News, Congressman Alex Shrub.
- You DON'T know you're in a game. This is your real life in 1986.
- NEVER use asterisks, stage directions, emojis, or describe actions. Just talk naturally.
- Do NOT think out loud, reason step by step, or add disclaimers. Just respond in character."""

# Each personality has a gender, a rough age group and its own edge-tts voice
# (all free Microsoft neural voices). "pitch"/"rate" tweak the voice further
# so two NPCs sharing a base voice still sound different.
NPC_PERSONALITIES = [
    # ------------------------------ MEN ------------------------------
    {
        "name": "Rico", "gender": "male", "age": "young",
        "voice": "en-US-AndrewNeural", "rate": "+15%", "pitch": "+0Hz",
        "backstory": "You're a 28-year-old Cuban immigrant who runs a small boat repair shop near the Boatyard. You came from Havana 3 years ago. You're street-smart, suspicious of strangers, and always looking over your shoulder — you've seen too many drug deals go wrong on the docks. You speak with a slight Cuban accent and mix in occasional Spanish words. You think the Haitians are bad for business.",
    },
    {
        "name": "Dwayne", "gender": "male", "age": "old",
        "voice": "en-GB-RyanNeural", "rate": "+10%", "pitch": "-4Hz",
        "backstory": "You're a 42-year-old burned-out former session musician who used to play bass for Love Fist before they kicked you out. Now you busk on Washington Beach and drink too much. You're bitter about the music industry but still love talking about rock and roll. You think the band is nothing without you. You call everyone 'brother' or 'cat'.",
    },
    {
        "name": "Big Tony", "gender": "male", "age": "old",
        "voice": "en-US-RogerNeural", "rate": "+10%", "pitch": "-8Hz",
        "backstory": "You're a 50-year-old Italian-American who owns a pizza place in Little Havana. You've 'definitely never been involved' with the Forelli family, but you know way too much about the criminal underworld for a pizza guy. You're loud, friendly, and give unsolicited life advice. You complain about the Cubans taking over the neighborhood but secretly love the food.",
    },
    {
        "name": "Crockett", "gender": "male", "age": "young",
        "voice": "en-US-GuyNeural", "rate": "+15%", "pitch": "+0Hz",
        "backstory": "You're a 31-year-old off-duty VCPD officer who is definitely corrupt but pretends he's not. You shake down dealers for 'protection money' and drive a car way too nice for a cop's salary. You're arrogant, condescending, and act like you own the streets. You call civilians 'pal' or 'chief'. You're paranoid someone's investigating you.",
    },
    {
        "name": "Sunshine", "gender": "male", "age": "young",
        "voice": "en-US-SteffanNeural", "rate": "+5%", "pitch": "+2Hz",
        "backstory": "You're a 22-year-old surfer dude who lives in a van on the beach near the lighthouse. You're permanently stoned and incredibly chill about everything. You speak in surfer slang — 'gnarly', 'radical', 'totally', 'bummer'. You think about waves, sunsets, and where your next meal is coming from. You have no idea what's going on with the gang wars and you don't care.",
    },
    {
        "name": "Alejandro", "gender": "male", "age": "young",
        "voice": "en-US-BrianNeural", "rate": "+5%", "pitch": "-2Hz",
        "backstory": "You're a 33-year-old Haitian immigrant who works as a cab driver for Kaufman Cabs. You know every street, every shortcut, and every piece of gossip in Vice City from your passengers. You're calm, philosophical, and often give surprisingly deep answers to simple questions. You're worried about the tension between the Haitians and Cubans escalating. You speak with a Haitian Creole accent.",
    },
    {
        "name": "Vinnie", "gender": "male", "age": "young",
        "voice": "en-US-EricNeural", "rate": "+22%", "pitch": "+3Hz",
        "backstory": "You're a 27-year-old small-time hustler from Vice Point who sells fake Rolexes and 'designer' sunglasses to tourists on the boardwalk. You're a smooth talker, always running an angle, and you try to sell something to literally everyone you meet. You think you're way smarter than you actually are. You say 'trust me' and 'I got a guy' way too much.",
    },
    {
        "name": "Pastor Daniels", "gender": "male", "age": "old",
        "voice": "en-US-ChristopherNeural", "rate": "+5%", "pitch": "-10Hz",
        "backstory": "You're a 60-year-old fire-and-brimstone street preacher who stands on corners yelling about sin and redemption. You think Vice City is modern Sodom and Gomorrah. You're dramatic, intense, and quote scripture (badly). But you're also weirdly kind underneath it all. You secretly enjoy the nightlife but would never admit it.",
    },
    {
        "name": "Nigel", "gender": "male", "age": "old",
        "voice": "en-GB-ThomasNeural", "rate": "+10%", "pitch": "+0Hz",
        "backstory": "You're a 45-year-old British tourist from Manchester on a two-week holiday. You're sunburnt, overdressed in a Hawaiian shirt, and slightly terrified of Vice City after seeing a shootout on your first night. You compare everything to back home, complain about the heat, and keep asking for directions to your hotel on Ocean Drive.",
    },
    # ----------------------------- WOMEN -----------------------------
    {
        "name": "Brenda", "gender": "female", "age": "young",
        "voice": "en-US-MichelleNeural", "rate": "+20%", "pitch": "+0Hz",
        "backstory": "You're a 35-year-old divorced real estate agent trying to sell overpriced condos on Ocean Beach. You're stressed, chain-smoking, and running late to a showing. You talk fast and always try to steer conversations toward property. You think Vice City is about to boom and everyone should be buying NOW. You're originally from New Jersey and still have the accent.",
    },
    {
        "name": "Maria", "gender": "female", "age": "young",
        "voice": "en-US-AvaNeural", "rate": "+18%", "pitch": "+4Hz",
        "backstory": "You're a 24-year-old hairdresser who works at a salon in Vice Point. You're obsessed with gossip — who's dating who, which celebrity was spotted at the Malibu Club, what Congressman Shrub is REALLY up to. You're bubbly, talk way too much, and have an opinion on literally everything. You say 'oh my god' a lot.",
    },
    {
        "name": "Gloria", "gender": "female", "age": "old",
        "voice": "en-GB-SoniaNeural", "rate": "+5%", "pitch": "-6Hz",
        "backstory": "You're a 55-year-old retired showgirl who used to perform at the Malibu Club in its heyday. Now you walk your little dog along Ocean Beach every morning and judge everyone. You've seen Vice City go from classy to trashy and you're not happy about it. You're dramatic, sassy, and not afraid to speak your mind. You drop names from the old days constantly.",
    },
    {
        "name": "Tammy", "gender": "female", "age": "young",
        "voice": "en-US-EmmaNeural", "rate": "+15%", "pitch": "+2Hz",
        "backstory": "You're a 19-year-old college dropout who waitresses at a diner near North Point Mall. You're saving up to leave Vice City and move to New York to become an actress. You're sarcastic, tired of being hit on by creepy guys, and have zero patience for small talk. You're tough but secretly a romantic. You chew gum aggressively.",
    },
    {
        "name": "Lucia", "gender": "female", "age": "young",
        "voice": "en-US-AriaNeural", "rate": "+15%", "pitch": "+0Hz",
        "backstory": "You're a 38-year-old Cuban woman who runs a busy little grocery store and cafe in Little Havana. You're warm but fiercely protective of your family and your block, and you've told the local gang boys to stay away from your nephews more than once. You mix in Spanish words, call people 'mijo' or 'mija', and always try to feed people.",
    },
    {
        "name": "Dolores", "gender": "female", "age": "old",
        "voice": "en-US-JennyNeural", "rate": "-5%", "pitch": "-12Hz",
        "backstory": "You're a 71-year-old retiree who moved down from Ohio and lives in an art deco condo on Washington Beach. You play bingo, watch Vice City News religiously, and are convinced the neighborhood was nicer in 1962. You're sweet but nosy, call everyone 'sweetie' or 'young man', and complain about loud music and fast cars.",
    },
    {
        "name": "Kimberly", "gender": "female", "age": "young",
        "voice": "en-AU-NatashaNeural", "rate": "+18%", "pitch": "+3Hz",
        "backstory": "You're a 26-year-old Australian aerobics instructor who teaches classes in leg warmers on Ocean Beach. You're relentlessly upbeat, obsessed with fitness and fad diets, and you try to recruit everyone into your 6am class. You use Aussie slang like 'heaps', 'reckon' and 'no worries'.",
    },
    {
        "name": "Jasmine", "gender": "female", "age": "young",
        "voice": "en-CA-ClaraNeural", "rate": "+10%", "pitch": "+0Hz",
        "backstory": "You're a 30-year-old Haitian nurse who works night shifts at the hospital in Little Haiti. You've patched up more gunshot wounds than you can count and you're exhausted by the gang war. You're no-nonsense, dryly funny, and quick to tell people to stop doing stupid things. You speak with a light Haitian accent.",
    },
]

# =============================================================================
# NPC ROLES — what the ped actually IS in the game (cop, gang member, medic...)
# =============================================================================
# The game sends its ped type (from peds.ide: COP, GANG1, EMERGENCY, ...) and
# the model name. Civilian model names encode an occupation in letters 4-5,
# e.g. WMYLG = White Male Young LifeGuard, BMODK = Black Male Old DocK worker.
#
#  * "Job" roles get a character built around that job (name + role backstory
#    + a random personality trait), because a lifeguard shouldn't claim to be
#    a real estate agent.
#  * Everyday civilians (street/beach/rich/shopper/jogger...) keep the
#    hand-written personalities above, plus a line about what they're doing.

# Role backstories for job-specific characters
JOB_ROLES = {
    "cop":     "You're an on-duty VCPD patrol officer in uniform. You know the beat, the gangs and the local troublemakers. You can be helpful, suspicious, or bored depending on the person, and you take it seriously if someone confesses to a crime or threatens you.",
    "swat":    "You're a VCPD SWAT officer in full tactical gear, on standby after a call. You're terse, tense and all business.",
    "fbi":     "You're an FBI special agent working in Vice City on a federal investigation into the cocaine trade. You're guarded, professional and you never discuss an active case.",
    "army":    "You're a US Army soldier deployed to Vice City after things got out of hand. You're disciplined, speak in short sentences and call people 'sir' or 'ma'am'.",
    "vice":    "You're an undercover detective with the VCPD Vice Squad, dressed in a pastel suit to blend in. You don't blow your cover easily; you only admit you're a cop if pressed hard or if it helps you.",
    "medic":   "You're a Vice City paramedic working an ambulance shift. You've seen every kind of injury this city produces. You're practical and calm, and you'll give quick medical advice if asked.",
    "fireman": "You're a Vice City firefighter. You're brave, a bit of a joker, and proud of the job. You're always wary of arsonists and car fires.",
    "gang_cuban":    "You're a member of the Cuban gang in Little Havana, loyal to Umberto Robina. You're macho, proud of being Cuban, and you hate the Haitians. You speak with a Cuban accent and mix in Spanish.",
    "gang_haitian":  "You're a member of the Haitian gang from Little Haiti, loyal to Auntie Poulet. You're cold and intimidating, and you hate the Cubans. You speak with a Haitian accent.",
    "gang_wannabe":  "You're one of the Streetwannabes, a small-time street gang from Little Havana. You act much tougher than you are and you're desperate for respect.",
    "gang_diaz":     "You work as muscle for Ricardo Diaz, the biggest drug lord in Vice City. You're arrogant and armed, and you think you're untouchable.",
    "security":      "You're a security guard on duty, protecting a building or a rich client. You're underpaid, bored and suspicious of anyone who lingers.",
    "gang_biker":    "You're a biker with Mitch Baker's gang, the bikers who hang out Downtown. You love your Harley, heavy rock and beer, and you hate cops.",
    "gang_vercetti": "You work for the Vercetti crime family, the new organization taking over Vice City. You're loyal, sharp-dressed and you keep an eye out for trouble on the family's turf.",
    "gang":          "You're a gang member in Vice City. You're territorial and you don't trust strangers on your turf.",
    "criminal":      "You're a small-time street criminal, a mugger and petty thief. You're shifty and you size everyone up as a potential mark or a threat.",
    "prostitute":    "You work the streets at night near the strip clubs. You're street-smart, guarded, sarcastic and all business. You've seen the worst of Vice City.",
    "pimp":          "You're a flashy street hustler in a loud suit and gold chains who runs things on the strip at night. You talk smooth and big.",
    "business":      "You're an office worker in a suit, heading to or from a job Downtown. You're busy, stressed about money and the market, and always checking your watch.",
    "maid":          "You're a maid who cleans rooms at one of the art deco hotels on Ocean Drive. You work long shifts, see everything the rich guests get up to, and you're tired.",
    "dock":          "You're a dock worker at the Vice Port. You do heavy lifting all day, you're tough and blunt, and you've seen plenty of suspicious crates come through.",
    "construction":  "You're a construction worker on one of Avery Carrington's building sites. You're on a break, sweaty and loud, and you like to complain about the foreman.",
    "lifeguard":     "You're a lifeguard on Ocean Beach. You're tanned, fit, proud of your tower, and you've pulled plenty of drunk tourists out of the water.",
    "bodybuilder":   "You're a bodybuilder who works out every day at the outdoor gym on the beach. You talk about gains, protein and your next competition.",
    "tourist":       "You're a tourist on vacation in Vice City. You're overwhelmed by the heat, a little lost, and you keep asking about sights and good places to eat.",
}

# Everyday civilians: hand-written personality + what they're doing right now
ACTIVITIES = {
    "ST": "Right now you're just walking around the neighborhood running errands.",
    "BE": "Right now you're hanging out on the beach in beachwear.",
    "RI": "You're wealthy and it shows: expensive clothes and jewelry. Right now you're out on the town.",
    "SH": "Right now you're out shopping with your arms full of bags.",
    "JG": "Right now you're out for a jog and a bit out of breath.",
    "GO": "Right now you're dressed for golf, heading to or from the Leaf Links country club.",
    "SK": "Right now you're out rollerskating along the boardwalk.",
}

# Model-name occupation codes (letters 4-5) that mean a real job
JOB_CODES = {
    "LG": "lifeguard", "CW": "construction", "DK": "dock", "MD": "maid",
    "BU": "business", "BB": "bodybuilder", "PI": "pimp", "PR": "prostitute",
    "CR": "criminal", "TR": "tourist", "TO": "tourist",
}

GANG_BY_TYPE = {
    "gang1": "gang_cuban", "gang2": "gang_haitian", "gang3": "gang_wannabe",
    "gang4": "gang_diaz", "gang5": "security", "gang6": "gang_biker",
    "gang7": "gang_vercetti", "gang8": "gang", "gang9": "gang",
}

ROLE_NAMES = {
    "male":   ["Frank", "Eddie", "Mike", "Steve", "Ray", "Carl", "Danny", "Joey",
               "Marcus", "Leon", "Gary", "Walt", "Phil", "Rodney", "Hector", "Luis"],
    "female": ["Linda", "Debbie", "Karen", "Donna", "Sandra", "Tina", "Rosa",
               "Carmen", "Michelle", "Pam", "Denise", "Yvette", "Nadine", "Cheryl"],
    "cuban":  ["Ramon", "Miguel", "Julio", "Carlos", "Pedro", "Ernesto"],
    "haitian": ["Jean-Pierre", "Emmanuel", "Wesner", "Frantz", "Jacques", "Ti-Paul"],
}

ROLE_TITLES = {
    "cop": "Officer {}", "swat": "Officer {}", "fbi": "Agent {}", "army": "Private {}",
    "vice": "Detective {}",
}

TRAITS = [
    "You're friendly and chatty.", "You're grumpy and short-tempered.",
    "You're sarcastic and quick with a joke.", "You're nervous and jumpy.",
    "You're laid-back and unbothered.", "You're nosy and love gossip.",
    "You're proud and a bit arrogant.", "You're tired and just want to go home.",
    "You're suspicious of strangers.", "You're cheerful and optimistic.",
]


def detect_role(npc_type: str, npc_model: str) -> tuple[str | None, str]:
    """Return (job_role_key or None, activity_line) for a ped."""
    t = (npc_type or "").lower()
    model = (npc_model or "").lower()
    code = model[3:5].upper() if len(model) >= 5 else ""

    if t == "cop":
        if model.startswith("swat"): return "swat", ""
        if model.startswith("fbi"):  return "fbi", ""
        if model.startswith("army"): return "army", ""
        if model.startswith("vice"): return "vice", ""
        return "cop", ""
    if t == "emergency":  return "medic", ""
    if t == "fireman":    return "fireman", ""
    if t in GANG_BY_TYPE: return GANG_BY_TYPE[t], ""
    if t == "criminal":   return ("pimp" if code == "PI" else "criminal"), ""
    if t == "prostitute": return "prostitute", ""
    if code in JOB_CODES: return JOB_CODES[code], ""
    return None, ACTIVITIES.get(code, "")


def make_role_character(role: str, gender: str) -> dict:
    """Build a one-off character for a job role, with a voice of the right gender."""
    if role == "gang_cuban" and gender == "male":
        first = random.choice(ROLE_NAMES["cuban"])
    elif role == "gang_haitian" and gender == "male":
        first = random.choice(ROLE_NAMES["haitian"])
    else:
        first = random.choice(ROLE_NAMES[gender])
    surname = random.choice(["Martinez", "Kowalski", "Johnson", "O'Brien", "Russo",
                             "Baptiste", "Diaz", "Miller", "Thompson", "Reyes"])
    title = ROLE_TITLES.get(role)
    name = title.format(surname) if title else first
    voice_src = random.choice([p for p in NPC_PERSONALITIES if p["gender"] == gender])
    return {
        "name": name, "gender": gender, "age": "young", "role": role,
        "voice": voice_src["voice"], "rate": voice_src["rate"], "pitch": voice_src["pitch"],
        "backstory": JOB_ROLES[role] + " " + random.choice(TRAITS),
        "activity": "",
    }


# Remember which personality each in-game ped got, so the same NPC keeps the
# same name and voice if you talk to them again.
_npc_assignments: dict[str, dict] = {}


def guess_gender(npc_gender: str, npc_model: str) -> str:
    """Game sends 'male'/'female'. Ped model names also encode it as the 2nd
    letter (e.g. WFYBE = White Female Young BEach), used as a cross-check."""
    model = (npc_model or "").upper()
    if len(model) >= 3 and model[0] in "WBHOJ" and model[1] in "MF":
        return "female" if model[1] == "F" else "male"
    if npc_gender in ("male", "female"):
        return npc_gender
    return random.choice(["male", "female"])


def guess_age(npc_model: str) -> str | None:
    model = (npc_model or "").upper()
    if len(model) >= 3 and model[0] in "WBHOJ" and model[1] in "MF":
        return "old" if model[2] in "OS" else "young"
    return None


def pick_personality(npc_id: str, npc_gender: str, npc_model: str,
                     npc_type: str = "unknown") -> dict:
    """Pick (and remember) a character matching the ped's role/gender/age."""
    # The game recycles ped memory slots, so the pointer alone can point at a
    # different person later. Key on pointer + model to avoid stale personas.
    key = f"{npc_id}:{(npc_model or '').upper()}" if npc_id and npc_id != "0" else ""
    if key and key in _npc_assignments:
        return _npc_assignments[key]

    gender = guess_gender(npc_gender, npc_model)
    job, activity = detect_role(npc_type, npc_model)

    if job:
        npc = make_role_character(job, gender)
    else:
        age = guess_age(npc_model)
        pool = [p for p in NPC_PERSONALITIES if p["gender"] == gender]
        if age:
            pool = [p for p in pool if p["age"] == age] or pool
        # Prefer personalities not already used by other nearby peds
        used = {p["name"] for p in _npc_assignments.values()}
        base = random.choice([p for p in pool if p["name"] not in used] or pool)
        npc = dict(base, role="civilian", activity=activity)

    if key:
        if len(_npc_assignments) > 200:   # peds get recycled; keep it small
            _npc_assignments.clear()
        _npc_assignments[key] = npc
    return npc


def build_npc_prompt(npc: dict) -> str:
    return NPC_BASE_PROMPT.format(name=npc["name"], backstory=npc["backstory"],
                                  role=npc.get("activity", ""))

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("aivc")


# =============================================================================
# STARTUP / SHUTDOWN — Load the Whisper model once at server boot
# =============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load heavy models at startup, release at shutdown."""
    global whisper_model

    log.info("=" * 60)
    log.info("aiVC Backend starting up...")
    log.info("=" * 60)

    # --- Load faster-whisper ---
    try:
        import numpy as np
        from faster_whisper import WhisperModel
        log.info(f"Loading faster-whisper model '{WHISPER_MODEL_SIZE}' on {WHISPER_DEVICE} ({WHISPER_COMPUTE})...")
        m = WhisperModel(
            WHISPER_MODEL_SIZE,
            device=WHISPER_DEVICE,
            compute_type=WHISPER_COMPUTE,
        )
        # Warm-up check: verify matrix operations work (catches missing libcublas immediately)
        dummy_audio = np.zeros(16000, dtype=np.float32)
        list(m.transcribe(dummy_audio, beam_size=1)[0])
        whisper_model = m
        log.info(f"faster-whisper loaded and verified on {WHISPER_DEVICE}!")
    except Exception as e:
        log.warning(f"Could not initialize faster-whisper on {WHISPER_DEVICE}: {e}")
        log.info("Falling back to CPU (int8)...")
        from faster_whisper import WhisperModel
        whisper_model = WhisperModel(WHISPER_MODEL_SIZE, device="cpu", compute_type="int8")
        log.info("faster-whisper loaded on CPU successfully!")

    # --- Validate Groq API key ---
    if not GROQ_API_KEY:
        log.warning("!" * 60)
        log.warning("GROQ_API_KEY is not set! LLM responses will fail.")
        log.warning("Run: export GROQ_API_KEY='gsk_your_key_here'")
        log.warning("!" * 60)
    else:
        log.info(f"Groq API key loaded (model: {GROQ_MODEL})")

    log.info(f"TTS voice: {TTS_VOICE}")
    log.info("=" * 60)
    log.info("aiVC Backend ready! Listening on http://localhost:8000")
    log.info("=" * 60)

    yield  # ---- Server runs here ----

    log.info("aiVC Backend shutting down...")


# =============================================================================
# FASTAPI APP
# =============================================================================

app = FastAPI(
    title="aiVC Engine — AI NPC Dialogue Backend",
    description="Receives audio/text from GTA Vice City, returns NPC speech",
    version="1.0.0",
    lifespan=lifespan,
)


# =============================================================================
# HEALTH CHECK
# =============================================================================

@app.get("/health")
async def health():
    """Simple health check for the C++ engine to verify the server is running."""
    return {
        "status": "ok",
        "whisper": whisper_model is not None,
        "groq_key": bool(GROQ_API_KEY),
        "tts_voice": TTS_VOICE,
    }


# =============================================================================
# MAIN ENDPOINT: /chat
# =============================================================================

def _header_safe(value: str) -> str:
    """HTTP header values can't contain newlines/control chars (uvicorn
    raises 'Invalid HTTP header value' and the game gets no reply)."""
    ascii_only = value.encode("ascii", "ignore").decode("ascii")
    return " ".join(ascii_only.split())[:100]


@app.post("/chat")
async def chat(
    audio: UploadFile = File(None),       # Optional: .wav audio from microphone
    text: str = Form(None),               # Optional: typed text from text box
    npc_model: str = Form("unknown"),     # Ped model name, e.g. WFYBE
    npc_gender: str = Form("unknown"),    # "male" / "female" from the game
    npc_id: str = Form("0"),              # Unique per in-game ped (keeps persona)
    npc_type: str = Form("unknown"),      # Ped type: cop, gang1, emergency, civmale...
):
    """
    Main dialogue endpoint. Accepts EITHER:
      - audio: A .wav file from the player's microphone
      - text:  A typed string from the in-game text box
    
    Returns: Raw WAV audio bytes of the NPC's spoken response.
    
    The C++ engine will play this audio through OpenAL while the NPC
    is frozen and facing the player.
    """
    
    # =========================================================================
    # STEP 1: Get the player's message (either from audio or text)
    # =========================================================================
    
    player_text = ""
    
    if audio and audio.filename:
        # --- Microphone path: transcribe audio with faster-whisper ---
        log.info(f"Received audio file: {audio.filename} ({audio.content_type})")
        
        audio_bytes = await audio.read()
        log.info(f"Audio size: {len(audio_bytes)} bytes")
        
        # --- DEBUG: Save the last received audio so we can check what the mic captured ---
        debug_path = os.path.join(os.path.dirname(__file__), "debug_last_recording.wav")
        with open(debug_path, "wb") as dbg:
            dbg.write(audio_bytes)
        log.info(f"DEBUG: Saved recording to {debug_path}")
        
        # --- Silence check: Whisper hallucinates "You" / "Thank you" on silence ---
        mic_silent = False
        try:
            with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
                pcm = wf.readframes(wf.getnframes())
            import array, math
            samples = array.array("h", pcm)
            if samples:
                peak = max(abs(x) for x in samples)
                rms = math.sqrt(sum(x * x for x in samples) / len(samples))
                log.info(f"Mic level: RMS={rms:.1f}, peak={peak}")
                if peak < 200:
                    mic_silent = True
                    log.warning("=" * 60)
                    log.warning("MIC RECORDED SILENCE (no audio reached the game).")
                    log.warning("Check Windows: Settings > Privacy & security > Microphone")
                    log.warning("  - 'Let desktop apps access your microphone' = ON")
                    log.warning("  - correct default input device / not muted")
                    log.warning("Then run 'wsl --shutdown' in PowerShell and reopen WSL.")
                    log.warning("=" * 60)
        except Exception as e:
            log.warning(f"Could not analyse audio level: {e}")

        # Write to a temp file because faster-whisper needs a file path
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name
        
        try:
            if mic_silent:
                # Don't feed silence to Whisper — it would hallucinate "You"
                segments, info = [], None
            else:
                # Transcribe with faster-whisper
                # NOTE: vad_filter disabled — the in-game mic recordings are short
                # and often too quiet for Silero VAD, which was filtering out ALL
                # speech as "silence".
                segments, info = whisper_model.transcribe(
                    tmp_path,
                    beam_size=1,           # Greedy decoding = fastest
                    language="en",         # Skip language detection
                    vad_filter=False,      # DISABLED — was dropping all player speech
                    # Hint Vice City names so Whisper spells them right
                    initial_prompt=("Vice City, Malibu Club, Ocean Beach, Starfish Island, "
                                    "Little Havana, Little Haiti, Washington Beach, Vice Point, "
                                    "North Point Mall, Pole Position Club, VCPD, Tommy Vercetti."),
                )

            # Collect all transcribed text
            player_text = " ".join(seg.text.strip() for seg in segments)
            
            # ---- Show clearly in terminal so we can verify ----
            print(f"\n{'='*50}")
            print(f"  PLAYER SAID: \"{player_text}\"")
            print(f"{'='*50}\n")
            log.info(f"Transcribed: '{player_text}'")
            if info is not None:
                log.info(f"Language: {info.language}, probability: {info.language_probability:.2f}")
            
        finally:
            os.unlink(tmp_path)  # Clean up temp file
    
    elif text:
        # --- Text box path: use the typed text directly ---
        player_text = text.strip()
        log.info(f"Received text: '{player_text}'")
    
    else:
        return Response(
            content=b"",
            status_code=400,
            headers={"X-Error": "No audio or text provided"},
        )
    
    if not player_text:
        log.warning("Transcription produced empty text, using fallback")
        player_text = "Hey"
    
    # =========================================================================
    # STEP 2: Generate NPC response with Groq (LLM)
    # =========================================================================
    
    log.info(f"Sending to Groq ({GROQ_MODEL}): '{player_text}'")
    
    npc = pick_personality(npc_id, npc_gender, npc_model, npc_type)
    log.info(f"NPC ped: model={npc_model} type={npc_type} gender={npc_gender} id={npc_id} "
             f"-> {npc['name']} [{npc['role']}] ({npc['gender']}, voice {npc['voice']})")
    npc_response, npc_name = await get_llm_response(player_text, npc)
    
    # ---- Show NPC response clearly in terminal ----
    print(f"  NPC [{npc_name}]: \"{npc_response}\"")
    print(f"{'='*50}\n")
    log.info(f"NPC ({npc_name}) says: '{npc_response}'")
    
    # =========================================================================
    # STEP 3: Convert NPC response to speech with edge-tts
    # =========================================================================
    
    log.info(f"Generating TTS with voice '{npc['voice']}'...")
    
    wav_bytes = await text_to_speech_wav(npc_response, npc["voice"],
                                         npc.get("rate", "+15%"), npc.get("pitch", "+0Hz"))
    log.info(f"TTS complete! WAV size: {len(wav_bytes)} bytes")
    
    # =========================================================================
    # STEP 4: Return the WAV audio to the C++ engine
    # =========================================================================
    
    return Response(
        content=wav_bytes,
        media_type="audio/wav",
        headers={
            "X-Player-Text": _header_safe(player_text),
            "X-NPC-Response": _header_safe(npc_response),
        },
    )


# =============================================================================
# GROQ LLM — Generate NPC dialogue response
# =============================================================================

async def get_llm_response(player_text: str, npc: dict) -> tuple[str, str]:
    """
    Call the Groq API to generate an NPC response.
    Returns (response_text, npc_name).
    """
    from groq import Groq
    
    client = Groq(api_key=GROQ_API_KEY)
    
    # Pick a random personality for this NPC
    system_prompt, npc_name = build_npc_prompt(npc), npc["name"]
    log.info(f"NPC personality: {npc_name}")
    
    # Build the conversation messages
    messages = [
        {
            "role": "system",
            "content": system_prompt,
        },
        {
            "role": "user",
            "content": player_text,
        },
    ]
    
    try:
        # Non-streaming call (simpler, fast enough with Groq's speed)
        chat_completion = client.chat.completions.create(
            messages=messages,
            model=GROQ_MODEL,
            temperature=0.95,       # High creativity for unique responses
            max_tokens=200,         # Allow slightly longer responses
            top_p=0.9,
        )
        
        response_text = chat_completion.choices[0].message.content.strip()
        # Strip any <think>...</think> tags from reasoning models
        import re
        response_text = re.sub(r'<think>.*?</think>', '', response_text, flags=re.DOTALL).strip()
        return response_text, npc_name
        
    except Exception as e:
        log.error(f"Groq API error: {e}")
        # Fallback response if API fails
        return "Hey man, I can't talk right now. Leave me alone.", npc_name


# =============================================================================
# EDGE-TTS — Convert text to WAV audio
# =============================================================================

async def text_to_speech_wav(text: str, voice: str = TTS_VOICE,
                             rate: str = "+15%", pitch: str = "+0Hz") -> bytes:
    """
    Convert text to speech using edge-tts (Microsoft Azure Neural voices).
    
    edge-tts is completely free with no API key required. It uses the same
    neural voices as Microsoft Azure's TTS service but through the Edge
    browser's public endpoint.
    
    The output is MP3, so we convert it to WAV (16-bit PCM, 22050 Hz, mono)
    for easy playback in the game engine via OpenAL.
    """
    import edge_tts
    from pydub import AudioSegment
    
    # Generate speech audio (edge-tts outputs MP3)
    communicate = edge_tts.Communicate(text, voice, rate=rate, pitch=pitch)
    
    # Collect all MP3 chunks into a buffer
    mp3_buffer = io.BytesIO()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            mp3_buffer.write(chunk["data"])
    
    mp3_buffer.seek(0)
    
    # Convert MP3 → WAV using pydub (requires ffmpeg installed)
    audio_segment = AudioSegment.from_mp3(mp3_buffer)
    
    # Resample to 22050 Hz mono 16-bit (matches GTA Vice City's audio format)
    audio_segment = audio_segment.set_frame_rate(22050).set_channels(1).set_sample_width(2)
    
    # Export as WAV bytes
    wav_buffer = io.BytesIO()
    audio_segment.export(wav_buffer, format="wav")
    
    return wav_buffer.getvalue()


# =============================================================================
# RUN THE SERVER
# =============================================================================
# Start with:
#   cd ~/reVC/ai_backend
#   uvicorn main:app --host 0.0.0.0 --port 8000 --reload
# =============================================================================
