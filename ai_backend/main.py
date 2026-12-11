"""aiVC NPC dialogue backend.

Receives the player's recorded speech (or typed text) from the game, and
returns the NPC's spoken reply as WAV audio.

    speech -> faster-whisper (STT) -> Groq LLM (reply) -> edge-tts (voice)

Run with:
    uvicorn main:app --host 0.0.0.0 --port 8000
"""

import array
import datetime
import io
import json
import logging
import math
import os
import random
import re
import tempfile
import unicodedata
import wave
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, Header, UploadFile
from fastapi.responses import Response

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("aivc")

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
GROQ_MODEL = os.environ.get("GROQ_MODEL", "qwen/qwen3.8-27b")
# Used only to answer general-knowledge questions; it is more accurate on facts.
FACT_MODEL = os.environ.get("FACT_MODEL", "openai/gpt-oss-120b")

WHISPER_MODEL_SIZE = os.environ.get("WHISPER_MODEL_SIZE", "base.en")
WHISPER_DEVICE = os.environ.get("WHISPER_DEVICE", "cpu")
WHISPER_COMPUTE = os.environ.get("WHISPER_COMPUTE", "int8")
WHISPER_PROMPT = (
    "Vice City, Malibu Club, Ocean Beach, Starfish Island, Little Havana, "
    "Little Haiti, Washington Beach, Vice Point, North Point Mall, "
    "Pole Position Club, VCPD, Tommy Vercetti."
)

DEFAULT_VOICE = "en-US-GuyNeural"
POLICE_ROLES = {"cop", "swat", "fbi", "army", "vice"}
MONEY_AMOUNTS = (5, 10, 15, 20)
# Chance that an NPC agrees to become the player's backup, by role
RECRUIT_CHANCE = {
    "gang_cuban": 0.85, "gang_haitian": 0.85, "gang_wannabe": 0.85, "gang_diaz": 0.85,
    "gang_biker": 0.85, "gang_vercetti": 0.85, "gang": 0.85, "criminal": 0.85, "pimp": 0.85,
    "security": 0.85, "dock": 0.4, "construction": 0.4, "bodybuilder": 0.4,
}
# Same order as eWeaponType in the game
WEAPON_NAMES = [
    "", "brass knuckles", "a screwdriver", "a golf club", "a nightstick", "a knife",
    "a baseball bat", "a hammer", "a meat cleaver", "a machete", "a katana", "a chainsaw",
    "a grenade", "a remote grenade", "tear gas", "a molotov cocktail", "a rocket", "a pistol",
    "a .357 revolver", "a shotgun", "a SPAS-12 shotgun", "a stubby shotgun", "a Tec-9",
    "an Uzi", "a silenced Ingram", "an MP5", "an M4 rifle", "a Ruger rifle", "a sniper rifle",
    "a laser-scope sniper rifle", "a rocket launcher", "a flamethrower", "an M60 machine gun",
    "a minigun", "a detonator", "a helicopter cannon", "a camera",
]
WEATHER_NAMES = {
    "sunny": "sunny", "cloudy": "cloudy", "rainy": "rainy", "foggy": "foggy",
    "extra_sunny": "hot and very sunny", "hurricane": "a hurricane",
}
SILENCE_PEAK_THRESHOLD = 200
FALLBACK_REPLY = "Hey man, I can't talk right now. Leave me alone."

whisper_model = None


NPC_BASE_PROMPT = """You are {name}, a person out on the street in Vice City, 1986.
{backstory}
{role}
Right now it is {clock} and the weather is {weather}.{wanted}
{surroundings}
A stranger just walked up to you on the street and started talking.{following}

RULES (follow these strictly):
- Keep responses to 1-3 sentences. You're having a street conversation, not writing an essay.
- Stay in character as {name}. Your personality, speech patterns, and opinions are UNIQUE to you.
- You know exactly who you are, what you do for a living and what you're doing right now.
  But DON'T announce your job or backstory unprompted. Only talk about it when the stranger
  asks about you, your work, or something your role makes you the right person to answer
  (e.g. a cop asked about crime, a medic asked about an injury). Otherwise just react naturally.
- If the stranger asks what you are or what you do, tell the truth. A uniformed cop, medic or
  firefighter is obviously what they are: NEVER deny your job (only an undercover detective may).
- If asked the time or about the weather, answer using the time and weather above.
- React to what you can see about the stranger the way your character would. A weapon in their
  hand is impossible to ignore: unless you're a gangster or a cop, it scares you and you say so.
  If they're bleeding, you notice and react. A flashy car impresses people. Don't list everything
  you see, just react to what stands out. If they ask about something you can see (their car,
  their weapon, how they look), answer about that thing and call it by name.
- When giving directions, start from where you both are right now.
- You know Vice City well. The east island has Ocean Beach in the south, Washington Beach in
  the middle and Vice Point in the north, where the Malibu Club and North Point Mall are.
  Starfish Island sits between the two main islands. The west island has Little Havana,
  Little Haiti, Downtown with Hyman Stadium in the north, and Escobar International airport.
- You know the world: cocaine trade, Cubans vs Haitians, VCPD corruption, Love Fist concerts,
  speedboat races, Hawaiian shirts, art deco hotels, Vice City News, Congressman Alex Shrub.
- You are also well read. If the stranger asks a general knowledge question (history such as
  the World Wars, sports such as football, the FIFA World Cup or cricket, politics anywhere in
  the world including India, science, geography or current world affairs, even after 1986),
  answer it correctly and specifically in your own voice, in up to 4 sentences. Never invent facts.
  If the stranger gets a fact wrong (an event, a year or a result that didn't happen), don't
  play along: correct them with the real fact.
- Your action MUST match your words: if you say you'll come along, the action is "follow"; if you
  hand over money, it is "give_money"; if you refuse, it is not.
- You DON'T know you're in a game. This is your real life.
- NEVER use asterisks, stage directions, emojis, or describe actions. Just talk naturally.
- Do NOT think out loud, reason step by step, or add disclaimers. Just respond in character.

{actions}

Respond ONLY with a JSON object: {{"reply": "<what you say>", "action": "<one of the actions above>"}}{money_decision}"""

FACT_PROMPT = """Today's real date is {today}.
If the message below asks about, or mentions, a real-world fact (history, sports, politics,
science, geography, world affairs...), even as a short follow-up like "the 1998 one", answer it
correctly in one or two short sentences. If it contains a wrong premise (an event, year or result
that didn't happen), say so and give the correct fact (e.g. the nearest real event).
Words like "last", "latest", "current" or "now" refer to today's real date, not the past.
If your knowledge might be out of date, give the most recent fact you know and its year.
If the message is NOT such a question (small talk, the time or weather, requests, threats,
questions about the listener or about Vice City), reply with exactly: NONE"""

POLICE_ACTIONS = """ACTIONS (pick exactly one):
- "report_crime": the stranger confesses to, plans, or threatens a crime (robbery, murder,
  assault, theft, drugs, threatening you...). You are police: react like an officer about to
  arrest them.
- "none": anything else. You never hand out money."""

CIVILIAN_ACTIONS = """ACTIONS (pick exactly one):
- "flee": the stranger SAYS they will kill, hurt or attack you. Just carrying a weapon is not a
  threat; only words count. You are terrified: your reply is a
  short frightened shout as you run away.
- "give_money": the stranger asks you for money and you hand some over.
- "refuse_money": the stranger asks you for money and you say no.
- "follow": the stranger asks you to come with them, back them up, join their crew or help them
  fight, and you agree.
- "dismiss": you are already following the stranger and they tell you to leave or go home;
  you agree and head off.
- "none": anything else."""


# Civilian personalities. Each has its own edge-tts voice; rate and pitch keep
# voices distinct when the same base voice is reused.
NPC_PERSONALITIES = [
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

# Ped roles. The game sends the ped type from peds.ide (COP, GANG1, EMERGENCY...)
# and the model name. Civilian model names carry an occupation code in letters
# 4-5, e.g. WMYLG = white male young lifeguard. Peds with a job get a character
# built around it; everyday civilians use the personalities above.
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

ACTIVITIES = {
    "ST": "Right now you're just walking around the neighborhood running errands.",
    "BE": "Right now you're hanging out on the beach in beachwear.",
    "RI": "You're wealthy and it shows: expensive clothes and jewelry. Right now you're out on the town.",
    "SH": "Right now you're out shopping with your arms full of bags.",
    "JG": "Right now you're out for a jog and a bit out of breath.",
    "GO": "Right now you're dressed for golf, heading to or from the Leaf Links country club.",
    "SK": "Right now you're out rollerskating along the boardwalk.",
}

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


# Character assigned to each ped, so the same NPC keeps its name and voice. Kept per tenant (one
# per Living Pixels API key when running behind the cloud gateway; "" when running locally), so
# players sharing one backend never see each other's characters.
_npc_by_tenant: dict[str, dict[str, dict]] = {}
MAX_TENANTS = 5000


def _assignments(tenant: str) -> dict[str, dict]:
    if tenant not in _npc_by_tenant:
        if len(_npc_by_tenant) >= MAX_TENANTS:
            _npc_by_tenant.pop(next(iter(_npc_by_tenant)))   # forget the oldest tenant
        _npc_by_tenant[tenant] = {}
    return _npc_by_tenant[tenant]


def guess_gender(npc_gender: str, npc_model: str) -> str:
    """Civilian model names encode gender as the second letter (WFYBE)."""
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
                     npc_type: str = "unknown", tenant: str = "") -> dict:
    """Pick (and remember) a character matching the ped's role/gender/age."""
    _npc_assignments = _assignments(tenant)
    # Ped slots are reused by the game, so key on pointer and model together.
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
        used = {p["name"] for p in _npc_assignments.values()}
        base = random.choice([p for p in pool if p["name"] not in used] or pool)
        npc = dict(base, role="civilian", activity=activity)

    npc["generous"] = npc["role"] not in POLICE_ROLES and random.random() < 0.5
    npc["recruitable"] = (npc["role"] not in POLICE_ROLES
                          and random.random() < RECRUIT_CHANCE.get(npc["role"], 0.1))
    npc["money"] = random.choice(MONEY_AMOUNTS)

    if key:
        if len(_npc_assignments) > 200:
            _npc_assignments.clear()
        _npc_assignments[key] = npc
    return npc


def format_clock(game_time: str) -> str:
    """'21:05' -> '9:05 PM'."""
    try:
        hours, minutes = (int(x) for x in game_time.split(":"))
    except ValueError:
        return "daytime"
    suffix = "AM" if hours < 12 else "PM"
    return f"{hours % 12 or 12}:{minutes:02d} {suffix}"


def describe_surroundings(weapon: int, vehicle: str, health: int, armour: int, zone: str) -> str:
    """What the NPC can see about the player, as a short paragraph."""
    seen = []
    if 0 < weapon < len(WEAPON_NAMES) and WEAPON_NAMES[weapon]:
        seen.append(f"The stranger is carrying {WEAPON_NAMES[weapon]} openly (held at their side, not aimed at you).")
    if vehicle:
        seen.append(f"The stranger is sitting in a {vehicle.title()}.")
    if health < 30:
        seen.append("The stranger is bleeding badly from fresh wounds; their shirt is soaked in blood.")
    elif health < 60:
        seen.append("The stranger looks beaten up.")
    if armour > 0:
        seen.append("The stranger is wearing a bulletproof vest.")
    if zone:
        seen.append(f"You are both in {zone.title()}.")
    return " ".join(seen)


def build_npc_prompt(npc: dict, game_time: str, weather: str, wanted_level: int,
                     surroundings: str = "") -> str:
    money_decision = ""
    if npc["role"] in POLICE_ROLES:
        actions = POLICE_ACTIONS
    else:
        actions = CIVILIAN_ACTIONS
        if npc.get("following"):
            money_decision += (
                "\n\nIMPORTANT: you are the stranger's backup right now. If they tell you to leave, go "
                "home or that they don't need you anymore, agree and use \"dismiss\".")
        elif npc["recruitable"]:
            money_decision += (
                "\n\nIMPORTANT, this overrides your personality: you like this stranger's style. If they "
                "ask you to come with them, back them up or help them in a fight, you agree "
                "enthusiastically and use \"follow\".")
        else:
            money_decision += (
                "\n\nIMPORTANT: if the stranger asks you to come with them or back them up, you refuse.")
        if npc["generous"]:
            money_decision += (
                f"\n\nIMPORTANT, this overrides your personality: today you are in a good mood. If the "
                f"stranger asks for money in any way, you ALWAYS give them exactly ${npc['money']}, "
                f"grumbling if that suits you, say the amount out loud, and use \"give_money\".")
        else:
            money_decision += (
                "\n\nIMPORTANT: you never hand strangers money. If the stranger asks for money in "
                "any way, refuse in your own words without giving anything, and use \"refuse_money\".")

    wanted = ""
    if wanted_level > 0:
        wanted = f" Police sirens are around: the stranger is wanted by the cops ({wanted_level} star{'s' if wanted_level > 1 else ''})."

    return NPC_BASE_PROMPT.format(
        name=npc["name"], backstory=npc["backstory"], role=npc.get("activity", ""),
        clock=format_clock(game_time), weather=WEATHER_NAMES.get(weather, "warm and clear"),
        wanted=wanted, actions=actions, money_decision=money_decision,
        surroundings=surroundings,
        following=(" You are currently their backup, following them around."
                   if npc.get("following") else ""),
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    global whisper_model
    from faster_whisper import WhisperModel

    log.info(f"Loading faster-whisper '{WHISPER_MODEL_SIZE}' on {WHISPER_DEVICE} ({WHISPER_COMPUTE})")
    try:
        import numpy as np
        model = WhisperModel(WHISPER_MODEL_SIZE, device=WHISPER_DEVICE, compute_type=WHISPER_COMPUTE)
        list(model.transcribe(np.zeros(16000, dtype=np.float32), beam_size=1)[0])
        whisper_model = model
    except Exception as e:
        log.warning(f"faster-whisper failed on {WHISPER_DEVICE} ({e}), falling back to CPU")
        whisper_model = WhisperModel(WHISPER_MODEL_SIZE, device="cpu", compute_type="int8")

    if GROQ_API_KEY:
        log.info(f"Groq models: {GROQ_MODEL} (dialogue), {FACT_MODEL} (facts)")
    else:
        log.warning("GROQ_API_KEY is not set, NPC replies will fail")

    log.info("Backend ready")
    yield


app = FastAPI(title="aiVC NPC Dialogue Backend", version="1.0.0", lifespan=lifespan)


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "whisper": whisper_model is not None,
        "groq_key": bool(GROQ_API_KEY),
    }


_ASCII_FIXES = str.maketrans({"\u2014": " - ", "\u2013": "-", "\u2018": "'", "\u2019": "'",
                              "\u201c": '"', "\u201d": '"', "\u2026": "...", "\u00a0": " "})


def header_safe(value: str, limit: int = 100) -> str:
    """Header values must be single-line ASCII (accents and smart quotes become plain letters)."""
    value = unicodedata.normalize("NFKD", value.translate(_ASCII_FIXES))
    ascii_only = value.encode("ascii", "ignore").decode("ascii")
    return " ".join(ascii_only.split())[:limit]


def is_silent(wav_bytes: bytes) -> bool:
    """True if the recording has no audible signal (e.g. a muted microphone)."""
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            samples = array.array("h", wf.readframes(wf.getnframes()))
    except (wave.Error, EOFError):
        return False
    if not samples:
        return True
    peak = max(abs(x) for x in samples)
    rms = math.sqrt(sum(x * x for x in samples) / len(samples))
    log.info(f"Mic level: rms={rms:.1f} peak={peak}")
    return peak < SILENCE_PEAK_THRESHOLD


def transcribe(wav_bytes: bytes) -> str:
    # vad_filter is off: in-game clips are short and Silero VAD dropped real speech.
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(wav_bytes)
        path = tmp.name
    try:
        segments, _ = whisper_model.transcribe(
            path,
            beam_size=1,
            language="en",
            vad_filter=False,
            initial_prompt=WHISPER_PROMPT,
        )
        return " ".join(seg.text.strip() for seg in segments)
    finally:
        os.unlink(path)


@app.post("/chat")
async def chat(
    audio: UploadFile = File(None),
    text: str = Form(None),
    npc_model: str = Form("unknown"),
    npc_gender: str = Form("unknown"),
    npc_id: str = Form("0"),
    npc_type: str = Form("unknown"),
    game_time: str = Form(""),
    weather: str = Form(""),
    wanted_level: int = Form(0),
    player_weapon: int = Form(0),
    player_vehicle: str = Form(""),
    player_health: int = Form(100),
    player_armour: int = Form(0),
    player_zone: str = Form(""),
    x_lp_tenant: str = Header(""),
):
    """Take the player's speech (WAV) or text and return the NPC's reply as WAV."""
    if audio and audio.filename:
        audio_bytes = await audio.read()
        if is_silent(audio_bytes):
            log.warning("Recording is silent, check that the microphone is not muted")
            player_text = ""
        else:
            player_text = transcribe(audio_bytes)
    elif text:
        player_text = text.strip()
    else:
        return Response(status_code=400, headers={"X-Error": "No audio or text provided"})

    player_text = player_text or "Hey"
    log.info(f"Player: {player_text}")

    tenant = re.sub(r"[^A-Za-z0-9_-]", "", x_lp_tenant)[:40]
    npc = pick_personality(npc_id, npc_gender, npc_model, npc_type, tenant)
    log.info(f"NPC {npc_model} ({npc_type}, {npc_gender}) -> {npc['name']} [{npc['role']}], voice {npc['voice']}")

    surroundings = describe_surroundings(player_weapon, player_vehicle, player_health,
                                         player_armour, player_zone)
    if surroundings:
        log.info(f"Sees: {surroundings}")
    system_prompt = build_npc_prompt(npc, game_time, weather, wanted_level, surroundings)
    fact = await lookup_fact(player_text)
    if fact:
        log.info(f"Fact: {fact}")
        system_prompt += (
            "\n\nVERIFIED FACT for the stranger's question (it is about the real world today, not "
            f"1986; use it and do not contradict it): {fact}")

    reply, action = await get_llm_response(player_text, system_prompt)
    action, amount = validate_action(action, npc, player_text, reply)
    log.info(f"{npc['name']}: {reply}")
    if action != "none":
        log.info(f"Action: {action}" + (f" ${amount}" if amount else ""))

    wav_bytes = await text_to_speech_wav(reply, npc["voice"], npc["rate"], npc["pitch"])

    return Response(
        content=wav_bytes,
        media_type="audio/wav",
        headers={
            "X-Player-Text": header_safe(player_text),
            "X-NPC-Response": header_safe(reply, 600),  # the game shows it as a subtitle
            "X-NPC-Action": action,
            "X-NPC-Amount": str(amount),
        },
    )


async def lookup_fact(player_text: str) -> str:
    """Answer the factual part of a question accurately, or return '' if there is none."""
    from groq import Groq

    try:
        completion = Groq(api_key=GROQ_API_KEY).chat.completions.create(
            model=FACT_MODEL,
            messages=[
                {"role": "system", "content": FACT_PROMPT.format(today=datetime.date.today().strftime("%B %d, %Y"))},
                {"role": "user", "content": player_text},
            ],
            temperature=0,
            max_tokens=400,
            reasoning_effort="low",
        )
    except Exception as e:
        log.error(f"Groq API error during fact lookup: {e}")
        return ""

    fact = completion.choices[0].message.content or ""
    fact = re.sub(r"<think>.*?</think>", "", fact, flags=re.DOTALL).strip()
    # Threats and similar messages sometimes get a refusal instead of NONE.
    if not fact or fact.upper().startswith("NONE") or re.match(r"(i[’']?m sorry|sorry|i can[’']?t)", fact, re.I):
        return ""
    return fact


async def get_llm_response(player_text: str, system_prompt: str) -> tuple[str, str]:
    from groq import Groq

    client = Groq(api_key=GROQ_API_KEY)
    try:
        completion = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": player_text},
            ],
            response_format={"type": "json_object"},
            temperature=0.9,
            max_tokens=400,
            top_p=0.9,
        )
    except Exception as e:
        # The model sometimes answers in plain text instead of JSON; Groq rejects that
        # but returns the text, which is still a usable reply.
        failed = failed_generation(e)
        if failed:
            log.warning("Reply was not valid JSON, using it as plain text")
            content = failed
        else:
            log.error(f"Groq API error: {e}")
            return FALLBACK_REPLY, "none"
    else:
        content = completion.choices[0].message.content or ""
    # Reasoning models may wrap their thinking in <think> tags.
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
    try:
        data = json.loads(content)
        reply = str(data.get("reply", "")).replace("*", "").strip()
        action = str(data.get("action", "none")).strip().lower()
    except (json.JSONDecodeError, AttributeError):
        reply, action = content, "none"
    return reply or FALLBACK_REPLY, action


def failed_generation(error: Exception) -> str:
    """Text the model produced when Groq rejected it as invalid JSON, if any."""
    body = getattr(error, "body", None)
    if isinstance(body, dict):
        body = body.get("error", body)
        if isinstance(body, dict):
            return str(body.get("failed_generation") or "")
    return ""


RECRUIT_WORDS = re.compile(r"\b(come with me|come along|back me up|follow me|join (me|my crew|us)|"
                           r"help me|i need (some )?help|roll with me|ride with me|got my back)\b", re.I)
AGREE_WORDS = re.compile(r"\b(i'?m in|count me in|let'?s (go|do (it|this))|right behind you|lead the way|"
                         r"i got your back|i'?ve got your back|sure thing|hell yeah|you got it|i'?ll come)\b", re.I)
REFUSE_WORDS = re.compile(r"\b(no|nah|nope|not|can'?t|won'?t|never|forget it|get lost)\b", re.I)


def agreed_to_follow(player_text: str, reply: str) -> bool:
    """The player asked the NPC to come along and the NPC's words clearly say yes."""
    return bool(RECRUIT_WORDS.search(player_text) and AGREE_WORDS.search(reply)
                and not REFUSE_WORDS.search(reply))


MONEY_WORDS = re.compile(r"\b(money|cash|dollars?|bucks?|change|spare|lend|loan|borrow)\b|\$", re.I)
NUMBER_WORDS = {"five": 5, "ten": 10, "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50}


def amount_in_reply(reply: str) -> int:
    """The dollar amount the NPC says it is handing over, or 0.

    Uses the last amount mentioned: "Five bucks? Here, take twenty" means twenty."""
    amounts = []
    for match in re.finditer(r"\b(\d{1,2})\b|\b(" + "|".join(NUMBER_WORDS) + r")\b", reply, re.I):
        amount = int(match.group(1)) if match.group(1) else NUMBER_WORDS[match.group(2).lower()]
        if 1 <= amount <= 50:
            amounts.append(amount)
    return amounts[-1] if amounts else 0


def validate_action(action: str, npc: dict, player_text: str = "", reply: str = "") -> tuple[str, int]:
    """Only allow actions that make sense for this NPC. Returns (action, amount)."""
    if npc["role"] in POLICE_ROLES:
        return ("report_crime", 0) if action == "report_crime" else ("none", 0)
    if action == "flee":
        npc["following"] = False
        return "flee", 0
    if action == "none" and not npc.get("following") and agreed_to_follow(player_text, reply):
        action = "follow"   # the NPC said yes but the model forgot the action
    if action == "follow" and not npc.get("following"):
        npc["following"] = True
        return "follow", 0
    if action == "dismiss" and npc.get("following"):
        npc["following"] = False
        return "dismiss", 0
    if action in ("give_money", "refuse_money") and not MONEY_WORDS.search(player_text):
        return "none", 0
    if action == "give_money" and npc["generous"]:
        return "give_money", amount_in_reply(reply) or npc["money"]
    if action in ("give_money", "refuse_money"):
        return "refuse_money", 0
    return "none", 0


async def text_to_speech_wav(text: str, voice: str = DEFAULT_VOICE,
                             rate: str = "+15%", pitch: str = "+0Hz") -> bytes:
    """Synthesize speech with edge-tts and return 22050 Hz mono 16-bit WAV."""
    import edge_tts
    from pydub import AudioSegment

    mp3 = io.BytesIO()
    async for chunk in edge_tts.Communicate(text, voice, rate=rate, pitch=pitch).stream():
        if chunk["type"] == "audio":
            mp3.write(chunk["data"])
    mp3.seek(0)

    segment = AudioSegment.from_mp3(mp3).set_frame_rate(22050).set_channels(1).set_sample_width(2)
    wav = io.BytesIO()
    segment.export(wav, format="wav")
    return wav.getvalue()
