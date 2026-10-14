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
TTS_VOICE = "en-US-GuyNeural"     # Male American English neural voice

# NPC system prompt — gives the LLM a Vice City personality
NPC_SYSTEM_PROMPT = """You are a random pedestrian NPC in Vice City (1986, Miami).
You are standing on the sidewalk and a stranger (the player, Tommy Vercetti) just
walked up to you and started talking. Respond naturally as a Vice City civilian would:
- Keep responses VERY SHORT (strictly 1 to 2 short sentences). You're a busy person.
- Use casual 1980s Miami slang when appropriate.
- You don't know you're in a game. This is your real life.
- If the player says something weird, react like a normal person would.
- Don't be overly helpful or robotic. Be a real human."""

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

@app.post("/chat")
async def chat(
    audio: UploadFile = File(None),       # Optional: .wav audio from microphone
    text: str = Form(None),               # Optional: typed text from text box
    npc_model: str = Form("unknown"),     # NPC model ID (for future personality)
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
        
        # Write to a temp file because faster-whisper needs a file path
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name
        
        try:
            # Transcribe with faster-whisper
            segments, info = whisper_model.transcribe(
                tmp_path,
                beam_size=1,           # Greedy decoding = fastest
                language="en",         # Skip language detection
                vad_filter=True,       # Filter out silence
            )
            
            # Collect all transcribed text
            player_text = " ".join(seg.text.strip() for seg in segments)
            log.info(f"Transcribed: '{player_text}'")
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
    
    npc_response = await get_llm_response(player_text, npc_model)
    log.info(f"NPC says: '{npc_response}'")
    
    # =========================================================================
    # STEP 3: Convert NPC response to speech with edge-tts
    # =========================================================================
    
    log.info(f"Generating TTS with voice '{TTS_VOICE}'...")
    
    wav_bytes = await text_to_speech_wav(npc_response)
    log.info(f"TTS complete! WAV size: {len(wav_bytes)} bytes")
    
    # =========================================================================
    # STEP 4: Return the WAV audio to the C++ engine
    # =========================================================================
    
    return Response(
        content=wav_bytes,
        media_type="audio/wav",
        headers={
            "X-Player-Text": player_text[:100].encode("ascii", "ignore").decode("ascii"),
            "X-NPC-Response": npc_response[:100].encode("ascii", "ignore").decode("ascii"),
        },
    )


# =============================================================================
# GROQ LLM — Generate NPC dialogue response
# =============================================================================

async def get_llm_response(player_text: str, npc_model: str) -> str:
    """
    Call the Groq API to generate an NPC response.
    
    Groq runs LLaMA 3 on their custom LPU hardware at ~500 tokens/sec,
    which means responses come back in under 1 second. This is faster
    than running a local LLM and costs $0 on the free tier.
    
    Free tier limits (as of 2024):
      - 30 requests/minute
      - 14,400 requests/day
      - That's more than enough for a single-player game mod
    """
    from groq import Groq
    
    client = Groq(api_key=GROQ_API_KEY)
    
    # Build the conversation messages
    messages = [
        {
            "role": "system",
            "content": NPC_SYSTEM_PROMPT,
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
            temperature=0.8,       # Slightly creative responses
            max_tokens=150,        # Keep responses short (NPC shouldn't monologue)
            top_p=0.9,
        )
        
        response_text = chat_completion.choices[0].message.content.strip()
        return response_text
        
    except Exception as e:
        log.error(f"Groq API error: {e}")
        # Fallback response if API fails
        return "Hey man, I can't talk right now. Leave me alone."


# =============================================================================
# EDGE-TTS — Convert text to WAV audio
# =============================================================================

async def text_to_speech_wav(text: str) -> bytes:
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
    communicate = edge_tts.Communicate(text, TTS_VOICE, rate="+15%")
    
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
