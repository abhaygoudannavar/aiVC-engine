<p align="center">
  <img src="aivc-sticker.gif" alt="aiVC" width="320">
</p>

# aiVC Engine

**Created by Abhay Goudannavar and Suhaan Raqeeb Khavas**

## About the Project

`aiVC-engine` is a modified, reverse-engineered GTA Vice City engine (based on reVC) that lets you talk to NPCs with your own voice.

Walk up to any pedestrian, hold `T` and speak. The NPC stops, turns to face you and answers out loud, in character. A cop knows he is a cop, a Haitian gang member talks like one, a lifeguard talks about the beach, and every character has their own voice.

## How to play

The AI runs on our server, so there's nothing else to install. You only need your own copy of
**GTA Vice City for PC** (from Steam or a disc): Rockstar's game files are not included.

1. **Get a free key** on the [Living Pixels website](https://display-nine-orcin.vercel.app/#play) ("Get my free key").
   It looks like `lp_x8Kq...`. Keep it: it's shown only once.
2. **Download aiVC** for [Windows](https://65-20-76-10.sslip.io/downloads/aiVC-Windows.zip) (8 MB) or [Linux](https://65-20-76-10.sslip.io/downloads/aiVC-linux.zip) (19 MB).
3. **Make a copy of your GTA Vice City folder** and unzip aiVC into the copy. Say *Yes* to replacing files.
4. **Double-click `Play aiVC`.** Paste your key when it asks; it remembers it.
   (On Linux, paste the key after `api_key =` in `ai_config.txt`, then run `./reVC`.)
5. **Talk to anyone.** Walk up to someone, **hold `T`**, say something and let go. They answer
   out loud, with subtitles, and can act on what you say: give you money, join your crew or call the cops.

**Something wrong?** The game writes `aivc_log.txt` in its folder. `Recording is silent` means
Windows is blocking the microphone (Settings > Privacy > Microphone). `refused the API key` means
the key is wrong: run `Change API key`. One key gives 200 AI replies a day and works in
[AI Minecraft](https://github.com/abhaygoudannavar/AI-Minecraft) too.

## Screenshots

![screen_ 1613087332](https://user-images.githubusercontent.com/1521437/107714111-f84f3200-6ccc-11eb-902e-d757481d579a.png)
![screen_ 1613086852](https://user-images.githubusercontent.com/1521437/107714115-fa18f580-6ccc-11eb-9de5-eb4cd04865d3.png)
![screen_ 1613086989](https://user-images.githubusercontent.com/1521437/107714103-f38a7e00-6ccc-11eb-88a3-c8c2033c51d6.png)
![screen_ 1613087193](https://user-images.githubusercontent.com/1521437/107714106-f4bbab00-6ccc-11eb-96a9-13821d9b9684.png)

## How It Works

```
 Hold T near an NPC          Python backend (FastAPI)                     Back in the game
 ───────────────────         ──────────────────────────────────────       ─────────────────
 OpenAL mic capture   ──▶    faster-whisper   speech  ─▶ text             NPC frozen, facing
 16 kHz WAV over HTTP        Groq LLM         text    ─▶ reply      ──▶   the player while the
                             edge-tts         reply   ─▶ voice (WAV)      reply plays (OpenAL)
```

1. **Capture** – While `T` is held, the engine records the microphone with OpenAL and freezes the nearest NPC.
2. **Identify** – The engine sends the recording together with the NPC's ped type (cop, gang, medic, civilian...), model name and gender, plus what the NPC can perceive: the in-game time and weather, the player's wanted level, weapon, vehicle, health and current district.
3. **Transcribe** – The backend converts speech to text with faster-whisper.
4. **Respond** – A character is chosen to match the NPC, and the Groq LLM writes a short reply in that character's voice, together with an action (run away, report a crime, hand over money, follow the player...). General-knowledge questions are first answered by a separate, more accurate model so the character never gets facts wrong.
5. **Speak** – edge-tts turns the reply into speech using a voice that matches the character's gender.
6. **Play** – The engine plays the reply on its own OpenAL context, so game sound and radio are unaffected, and carries out the NPC's action at the same moment.

## Features

- Push-to-talk voice conversations with any pedestrian, up to 15 seconds per message
- 17 civilian personalities with distinct voices, plus role-based characters for cops, SWAT, FBI, army, Vice Squad, medics, firefighters, every gang, security guards and job civilians (lifeguards, dock workers, construction workers, maids, tourists...)
- Male NPCs get male voices and female NPCs get female voices
- The same NPC keeps the same name and voice for the whole session
- Characters live in 1986 Vice City and reference its places, gangs and events
- **Crime has consequences** – confess or threaten a crime to a police officer and your wanted level goes up; the police respond as they normally would
- **Threats scare people** – tell a civilian you will hurt them and they scream and run, exactly as if you had attacked them
- **Ask for money** – some NPCs hand over $5 to $20 and your cash goes up; others refuse in their own words
- **Recruit backup** – ask a gang member or criminal to come with you and they follow you, ride in your car and fight alongside you; tell them to go home to dismiss them
- **NPCs see you** – they notice the weapon in your hand, the car you are in and your injuries, and give directions from the district you are actually in
- **World awareness** – NPCs know the in-game time and weather, and can answer general-knowledge questions about history, sports, politics and world affairs accurately
- Silent recordings (for example a muted microphone) are detected and reported instead of being sent to speech recognition

## Tech Stack

| Part | Technology |
|---|---|
| Game engine | C++ (reVC), librw, GLFW, SDL2 |
| Audio capture and playback | OpenAL Soft |
| Game ↔ backend communication | cpp-httplib (multipart HTTP on a background thread) |
| Backend server | Python, FastAPI, Uvicorn |
| Speech to text | faster-whisper (`base.en`, runs locally on CPU) |
| Dialogue | Groq API (`qwen3.8-27b` for characters, `gpt-oss-120b` for facts), JSON replies with actions |
| Text to speech | edge-tts (Microsoft neural voices), pydub + ffmpeg |

## Project Structure

| Path | Description |
|---|---|
| `src/extras/AINpcDialogue.cpp` | Microphone capture, request to the backend, playback of the NPC reply |
| `src/peds/PlayerPed.cpp` | `T` key handling, picking the nearest NPC, freezing it during the conversation |
| `src/core/Game.cpp` | Initialises, updates and shuts down the dialogue system |
| `ai_backend/main.py` | FastAPI backend: transcription, characters and roles, LLM reply, voice synthesis |

## How We Built It

1. Started from the reVC engine and added a push-to-talk hook in the player update loop that finds the nearest NPC and freezes it.
2. Added microphone capture with OpenAL and sent the recording to a local FastAPI backend with cpp-httplib, on a background thread so the game never stutters.
3. Built the backend pipeline: faster-whisper for speech recognition, the Groq API for dialogue and edge-tts for speech.
4. Played the reply through a separate OpenAL context so it never interferes with the game's own audio.
5. Wrote personalities for Vice City residents, then made NPCs role-aware using the game's ped types and model names, with gender-matched voices.
6. Made the replies structured: the LLM returns JSON with a reply and an action, the backend checks the action against the NPC's role, and the engine carries it out through the game's own systems (wanted level, flee and follow objectives, player money).
7. Gave NPCs eyes and a clock: the engine reports the time, weather, district and the player's weapon, vehicle and health, and NPCs react to them.
8. Fixed issues found while testing: long recordings being cut off, Whisper inventing words from silence, line breaks breaking HTTP headers, crackling NPC audio on WSL, and wrong answers to factual questions.

## Build it yourself (developers)

Only needed if you want to change the code or run the AI on your own machine: players can use the
[downloads above](#how-to-play). You need a legitimate copy of GTA Vice City for the game assets (models, textures, audio). This repository only contains the engine source code and the AI backend.

Windows builds come from GitHub Actions: **Actions > Build aiVC for Windows > Run workflow**
(the build is kept for one day). The steps below build and run it on Linux or WSL.

### Requirements

- Linux, or WSL (Ubuntu) on Windows
- GCC, CMake, Make
- SDL2, OpenAL, libsndfile, mpg123, GLFW
- Python 3.10+ and ffmpeg
- A free Groq API key from [console.groq.com/keys](https://console.groq.com/keys)

### 1. Install dependencies (Ubuntu/WSL)

```bash
sudo apt update
sudo apt install build-essential cmake pkg-config libsdl2-dev libopenal-dev \
    libsndfile1-dev libmpg123-dev libglfw3-dev python3-venv ffmpeg
```

### 2. Clone the repository

```bash
git clone https://github.com/abhaygoudannavar/aiVC-engine.git
cd aiVC-engine
```

### 3. Build the engine

```bash
mkdir -p build
cd build
cmake ..
cmake --build . --parallel
```

This produces the game binary at `build/src/reVC`.

### 4. Set up the AI backend

```bash
cd ai_backend
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
export GROQ_API_KEY="your_groq_api_key"
```

## Running

Start the backend in one terminal:

```bash
cd aiVC-engine/ai_backend
source venv/bin/activate
uvicorn main:app --host 0.0.0.0 --port 8000
```

Start the game in a second terminal. The working directory must be your GTA Vice City folder:

```bash
cd /path/to/your/GTA_VC_1.0_Assets
/path/to/aiVC-engine/build/src/reVC
```

In game, walk up to an NPC, **hold `T`**, speak, and **release `T`**. The backend terminal shows what you said and what the NPC replied.

## Troubleshooting

- **The NPC always replies as if you said nothing** – The game terminal shows `Recording is silent`. Make sure the microphone is not muted in Windows sound settings (Recording devices) and that desktop apps are allowed to use the microphone, then run `wsl --shutdown` and reopen WSL.
- **`Could not reach the backend`** – With your own backend: it is not running on port 8000. With Living Pixels AI: check your internet connection and the `server` line in `ai_config.txt`.
- **Choppy NPC voice with Bluetooth earphones** – Windows switches Bluetooth headsets to low-quality hands-free mode while their microphone is in use. Use the laptop microphone or wired earphones.

## Contributing

Contributions are welcome. The main areas of development are:

- `src/peds/PlayerPed.cpp` – interaction logic and key hooks
- `src/extras/AINpcDialogue.cpp` – audio capture, playback and backend communication
- `ai_backend/main.py` – characters, roles and the AI pipeline

Fork the repository and open a pull request.

## Credits

Built on top of the reVC reverse-engineering project by the re3 team. GTA Vice City is a trademark of Rockstar Games; this project does not include any game assets.
