#include "AINpcDialogue.h"
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <vector>
#include <string>
#include <thread>
#include <mutex>
#include <atomic>

// OpenAL for mic capture and playback
#include <AL/al.h>
#include <AL/alc.h>

// cpp-httplib for HTTP POST
#define CPPHTTPLIB_IMPLEMENTATION
#include "../../vendor/httplib/httplib.h"

// =============================================================================
// Internal state
// =============================================================================

// Microphone capture (uses default OpenAL device — separate from game)
static ALCdevice*   s_captureDevice   = nullptr;
static bool         s_isRecording     = false;
static std::vector<int16_t> s_micBuffer;

// --- Dedicated playback device + context (completely isolated from game audio) ---
static ALCdevice*   s_playDevice      = nullptr;
static ALCcontext*  s_playContext     = nullptr;
static ALuint       s_alSource        = 0;
static ALuint       s_alBuffer        = 0;
static bool         s_isPlaying       = false;
static uint32_t     s_playbackEndTime = 0;

// Background HTTP thread
static std::thread          s_httpThread;
static std::mutex           s_responseMutex;
static std::atomic<bool>    s_responseReady{false};
static std::vector<uint8_t> s_responseWav;   // WAV bytes from the server
static std::atomic<bool>    s_httpBusy{false};

// State for HUD
enum class DialogueState {
    IDLE,
    RECORDING,
    PROCESSING,
    PLAYING
};
static std::atomic<DialogueState> s_state{DialogueState::IDLE};

// Info about the NPC we're talking to (sent to the backend with the audio)
static std::string s_npcGender = "unknown";
static std::string s_npcModel  = "unknown";
static std::string s_npcId     = "0";
static std::string s_npcType   = "unknown";

// Must match ePedType order in peds/PedType.h
static const char* const kPedTypeNames[] = {
    "player1", "player2", "player3", "player4",
    "civmale", "civfemale", "cop",
    "gang1", "gang2", "gang3", "gang4", "gang5", "gang6", "gang7", "gang8", "gang9",
    "emergency", "fireman", "criminal", "unused1", "prostitute", "special", "unused2",
};

void AINpcDialogue::SetTargetNpc(bool isFemale, const char* modelName, int pedType, uintptr_t npcId)
{
    s_npcGender = isFemale ? "female" : "male";
    const int numTypes = (int)(sizeof(kPedTypeNames) / sizeof(kPedTypeNames[0]));
    s_npcType = (pedType >= 0 && pedType < numTypes) ? kPedTypeNames[pedType] : "unknown";
    s_npcModel  = (modelName && *modelName) ? modelName : "unknown";
    char buf[32];
    snprintf(buf, sizeof(buf), "%llx", (unsigned long long)npcId);
    s_npcId = buf;
}

// =============================================================================
// WAV file builder (packages raw PCM into a valid WAV in memory)
// =============================================================================
static std::vector<uint8_t> BuildWavFile(const int16_t* samples, size_t numSamples,
                                          int sampleRate = 16000, int channels = 1)
{
    uint32_t dataSize = (uint32_t)(numSamples * sizeof(int16_t));
    uint32_t fileSize = 36 + dataSize;

    std::vector<uint8_t> wav(44 + dataSize);
    uint8_t* p = wav.data();

    // RIFF header
    memcpy(p, "RIFF", 4); p += 4;
    memcpy(p, &fileSize, 4); p += 4;
    memcpy(p, "WAVE", 4); p += 4;

    // fmt chunk
    memcpy(p, "fmt ", 4); p += 4;
    uint32_t fmtSize = 16;
    memcpy(p, &fmtSize, 4); p += 4;
    uint16_t audioFmt = 1; // PCM
    memcpy(p, &audioFmt, 2); p += 2;
    uint16_t ch = (uint16_t)channels;
    memcpy(p, &ch, 2); p += 2;
    uint32_t sr = (uint32_t)sampleRate;
    memcpy(p, &sr, 4); p += 4;
    uint32_t byteRate = sr * ch * 2;
    memcpy(p, &byteRate, 4); p += 4;
    uint16_t blockAlign = ch * 2;
    memcpy(p, &blockAlign, 2); p += 2;
    uint16_t bitsPerSample = 16;
    memcpy(p, &bitsPerSample, 2); p += 2;

    // data chunk
    memcpy(p, "data", 4); p += 4;
    memcpy(p, &dataSize, 4); p += 4;
    memcpy(p, samples, dataSize);

    return wav;
}

// =============================================================================
// Parse a WAV response to get raw PCM data
// =============================================================================
struct WavInfo {
    const uint8_t* pcmData;
    uint32_t pcmSize;
    uint16_t channels;
    uint32_t sampleRate;
    uint16_t bitsPerSample;
};

static bool ParseWavHeader(const uint8_t* data, size_t size, WavInfo& info)
{
    if (size < 44) return false;
    if (memcmp(data, "RIFF", 4) != 0) return false;
    if (memcmp(data + 8, "WAVE", 4) != 0) return false;

    size_t pos = 12;
    bool foundFmt = false;
    while (pos + 8 < size) {
        uint32_t chunkSize;
        memcpy(&chunkSize, data + pos + 4, 4);

        if (memcmp(data + pos, "fmt ", 4) == 0) {
            if (pos + 8 + chunkSize > size) return false;
            memcpy(&info.channels, data + pos + 10, 2);
            memcpy(&info.sampleRate, data + pos + 12, 4);
            memcpy(&info.bitsPerSample, data + pos + 22, 2);
            foundFmt = true;
        }
        else if (memcmp(data + pos, "data", 4) == 0) {
            info.pcmData = data + pos + 8;
            info.pcmSize = chunkSize;
            return foundFmt;
        }
        pos += 8 + chunkSize;
    }
    return false;
}


// =============================================================================
// Helper: switch to our private playback context and back
// =============================================================================
static ALCcontext* s_savedGameContext = nullptr;

static void EnterPlaybackContext()
{
    s_savedGameContext = alcGetCurrentContext();
    alcMakeContextCurrent(s_playContext);
}

static void LeavePlaybackContext()
{
    alcMakeContextCurrent(s_savedGameContext);
    s_savedGameContext = nullptr;
}

// =============================================================================
// Mic draining: OpenAL's capture ring buffer only holds a few seconds, so we
// pull samples out every frame while recording (otherwise long clips get cut).
// =============================================================================
static const size_t kMaxRecordSamples = 16000 * 15;   // hard cap: 15 seconds

static void DrainCapture()
{
    if (!s_captureDevice) return;
    ALCint avail = 0;
    alcGetIntegerv(s_captureDevice, ALC_CAPTURE_SAMPLES, 1, &avail);
    if (avail <= 0) return;
    size_t old = s_micBuffer.size();
    s_micBuffer.resize(old + (size_t)avail);
    alcCaptureSamples(s_captureDevice, s_micBuffer.data() + old, avail);
}

// =============================================================================
// Init / Shutdown
// =============================================================================

void AINpcDialogue::Init()
{
    printf("[AINpc] Initializing AI NPC Dialogue system...\n");
    fflush(stdout);

    // --- Create our own DEDICATED OpenAL device + context for NPC playback ---
    // This is completely separate from the game's audio system, so we never
    // interfere with Vice City's sound effects, radio, or music.
    s_playDevice = alcOpenDevice(nullptr);  // default output device
    if (s_playDevice) {
        s_playContext = alcCreateContext(s_playDevice, nullptr);
        if (s_playContext) {
            // Temporarily switch to our context to create source+buffer
            ALCcontext* prevCtx = alcGetCurrentContext();
            alcMakeContextCurrent(s_playContext);

            alGenSources(1, &s_alSource);
            alGenBuffers(1, &s_alBuffer);
            alSourcef(s_alSource, AL_GAIN, 1.0f);
            alSourcei(s_alSource, AL_SOURCE_RELATIVE, AL_TRUE);
            alSource3f(s_alSource, AL_POSITION, 0.0f, 0.0f, 0.0f);

            // Restore whatever context was active before (might be NULL at startup)
            alcMakeContextCurrent(prevCtx);

            printf("[AINpc] Playback audio device opened successfully!\n");
        } else {
            printf("[AINpc] WARNING: Could not create playback context!\n");
        }
    } else {
        printf("[AINpc] WARNING: Could not open playback audio device!\n");
    }

    // --- Open microphone capture device (separate from playback) ---
    s_captureDevice = alcCaptureOpenDevice(
        nullptr,          // default mic
        16000,            // 16 kHz sample rate
        AL_FORMAT_MONO16, // 16-bit mono
        16000 * 5         // ring buffer; drained every frame in Update()
    );

    if (s_captureDevice) {
        const char* micName = alcGetString(s_captureDevice, ALC_CAPTURE_DEVICE_SPECIFIER);
        printf("[AINpc] Microphone opened successfully: %s\n", micName ? micName : "(unknown)");
    } else {
        printf("[AINpc] WARNING: Could not open microphone. Text-only mode.\n");
    }
    fflush(stdout);
}

void AINpcDialogue::Shutdown()
{
    printf("[AINpc] Shutting down...\n");
    fflush(stdout);

    if (s_isRecording && s_captureDevice) {
        alcCaptureStop(s_captureDevice);
        s_isRecording = false;
    }
    if (s_captureDevice) {
        alcCaptureCloseDevice(s_captureDevice);
        s_captureDevice = nullptr;
    }

    // Clean up our dedicated playback context
    if (s_playContext) {
        ALCcontext* prevCtx = alcGetCurrentContext();
        alcMakeContextCurrent(s_playContext);

        if (s_alSource) {
            alSourceStop(s_alSource);
            alDeleteSources(1, &s_alSource);
            s_alSource = 0;
        }
        if (s_alBuffer) {
            alDeleteBuffers(1, &s_alBuffer);
            s_alBuffer = 0;
        }

        alcMakeContextCurrent(prevCtx);
        alcDestroyContext(s_playContext);
        s_playContext = nullptr;
    }
    if (s_playDevice) {
        alcCloseDevice(s_playDevice);
        s_playDevice = nullptr;
    }

    // Wait for any running HTTP thread to finish before tearing down.
    // If the thread was detached (normal path), just give it a moment
    // to notice s_httpBusy and wind down; it's safe either way since
    // it only writes to atomic/mutex-guarded statics.
    if (s_httpThread.joinable()) {
        s_httpThread.join();
    }
}


// =============================================================================
// Recording
// =============================================================================

void AINpcDialogue::StartRecording()
{
    if (!s_captureDevice) {
        printf("[AINpc] No microphone available!\n");
        fflush(stdout);
        return;
    }
    if (s_isRecording) return;
    if (s_httpBusy.load()) return;  // Don't start if we're still processing

    printf("[AINpc] Recording started...\n");
    fflush(stdout);

    s_micBuffer.clear();
    alcCaptureStart(s_captureDevice);
    s_isRecording = true;
    s_state.store(DialogueState::RECORDING);
}

bool AINpcDialogue::IsRecording()
{
    return s_isRecording;
}

// =============================================================================
// Stop recording and send to backend
// =============================================================================

void AINpcDialogue::StopAndSend()
{
    if (!s_isRecording || !s_captureDevice) return;

    alcCaptureStop(s_captureDevice);
    s_isRecording = false;

    // Drain whatever is left in the capture buffer (appends to s_micBuffer)
    DrainCapture();
    if (s_micBuffer.size() > kMaxRecordSamples)
        s_micBuffer.resize(kMaxRecordSamples);

    printf("[AINpc] Recording stopped. Got %zu samples (%.1f seconds)\n",
           s_micBuffer.size(), s_micBuffer.size() / 16000.0f);
    fflush(stdout);

    {
        int peak = 0;
        for (int16_t v : s_micBuffer) { int a = v < 0 ? -(int)v : v; if (a > peak) peak = a; }
        printf("[AINpc] Mic peak level: %d%s\n", peak,
               peak < 200 ? "  <-- SILENT! Windows mic is not reaching WSL (check mic privacy / default input device)" : "");
        fflush(stdout);
    }

    if (s_micBuffer.size() < 1600) {  // Less than 0.1 seconds
        printf("[AINpc] Recording too short, ignoring.\n");
        fflush(stdout);
        s_state.store(DialogueState::IDLE);
        return;
    }

    // Build a WAV file in memory
    std::vector<uint8_t> wavData = BuildWavFile(
        s_micBuffer.data(), s_micBuffer.size(), 16000, 1
    );

    printf("[AINpc] WAV file built: %zu bytes. Sending to backend...\n", wavData.size());
    fflush(stdout);

    s_state.store(DialogueState::PROCESSING);
    s_httpBusy.store(true);
    s_responseReady.store(false);

    // Fire the HTTP request on a background thread so the game doesn't freeze.
    // IMPORTANT: We detach any old thread instead of join()ing it, because
    // join() blocks the calling (game-loop) thread until the HTTP request
    // finishes, which freezes the entire game for seconds.
    if (s_httpThread.joinable()) {
        s_httpThread.detach();
    }

    s_httpThread = std::thread([wavData = std::move(wavData),
                                npcGender = s_npcGender,
                                npcModel  = s_npcModel,
                                npcId     = s_npcId,
                                npcType   = s_npcType]() {
        printf("[AINpc] HTTP thread started...\n");
        fflush(stdout);

        httplib::Client cli("http://127.0.0.1:8000");
        cli.set_connection_timeout(5);    // 5 second connect timeout
        cli.set_read_timeout(30);         // 30 second read timeout (TTS can be slow)

        // Send as multipart form data with the WAV file
        httplib::UploadFormDataItems items = {
            { "audio", std::string(wavData.begin(), wavData.end()),
              "recording.wav", "audio/wav" },
            { "npc_gender", npcGender, "", "" },
            { "npc_model",  npcModel,  "", "" },
            { "npc_id",     npcId,     "", "" },
            { "npc_type",   npcType,   "", "" },
        };

        auto res = cli.Post("/chat", items);

        if (res && res->status == 200) {
            printf("[AINpc] Got response! %zu bytes of audio\n", res->body.size());
            fflush(stdout);

            std::lock_guard<std::mutex> lock(s_responseMutex);
            s_responseWav.assign(res->body.begin(), res->body.end());
            s_responseReady.store(true);
        } else {
            if (res) {
                printf("[AINpc] HTTP error: status %d\n", res->status);
            } else {
                printf("[AINpc] HTTP error: could not connect to localhost:8000\n");
                printf("[AINpc] Make sure the Python backend is running!\n");
            }
            fflush(stdout);
            s_state.store(DialogueState::IDLE);
        }
        s_httpBusy.store(false);
    });
}


// =============================================================================
// Update — call every frame from the game loop
// =============================================================================

void AINpcDialogue::Update()
{
    // Keep pulling mic samples while T is held so the OpenAL ring buffer
    // never overflows; auto-send if the player talks past the hard cap.
    if (s_isRecording) {
        DrainCapture();
        if (s_micBuffer.size() >= kMaxRecordSamples) {
            printf("[AINpc] Max recording length reached, sending.\n");
            fflush(stdout);
            StopAndSend();
        }
    }

    if (!s_playContext) return;  // No playback device available

    // Check if we got an HTTP response and need to start playback
    if (s_responseReady.load()) {
        s_responseReady.store(false);

        std::lock_guard<std::mutex> lock(s_responseMutex);

        if (s_responseWav.empty()) {
            s_state.store(DialogueState::IDLE);
            return;
        }

        // Parse the WAV to get PCM data
        WavInfo info;
        if (!ParseWavHeader(s_responseWav.data(), s_responseWav.size(), info)) {
            printf("[AINpc] Failed to parse response WAV!\n");
            fflush(stdout);
            s_state.store(DialogueState::IDLE);
            return;
        }

        // Determine OpenAL format
        ALenum format;
        if (info.channels == 1 && info.bitsPerSample == 16)
            format = AL_FORMAT_MONO16;
        else if (info.channels == 2 && info.bitsPerSample == 16)
            format = AL_FORMAT_STEREO16;
        else if (info.channels == 1 && info.bitsPerSample == 8)
            format = AL_FORMAT_MONO8;
        else {
            printf("[AINpc] Unsupported WAV format: %d ch, %d bits\n",
                   info.channels, info.bitsPerSample);
            fflush(stdout);
            s_state.store(DialogueState::IDLE);
            return;
        }

        printf("[AINpc] Playing NPC response: %d Hz, %d ch, %d bits, %u bytes PCM\n",
               info.sampleRate, info.channels, info.bitsPerSample, info.pcmSize);
        fflush(stdout);

        // --- Switch to our private playback context ---
        EnterPlaybackContext();

        // Stop any existing playback and detach buffer
        alSourceStop(s_alSource);
        alSourcei(s_alSource, AL_BUFFER, 0);

        // Upload PCM data to the OpenAL buffer
        ALenum err = alGetError();  // clear any previous errors
        alBufferData(s_alBuffer, format, info.pcmData, info.pcmSize, info.sampleRate);
        err = alGetError();
        if (err != AL_NO_ERROR) {
            printf("[AINpc] OpenAL error uploading buffer: 0x%x\n", err);
            fflush(stdout);
            LeavePlaybackContext();
            s_state.store(DialogueState::IDLE);
            return;
        }

        // Attach buffer to source and play
        alSourcei(s_alSource, AL_LOOPING, AL_FALSE);
        alSourcei(s_alSource, AL_BUFFER, s_alBuffer);
        alSourcePlay(s_alSource);

        err = alGetError();
        if (err != AL_NO_ERROR) {
            printf("[AINpc] OpenAL error starting playback: 0x%x\n", err);
            fflush(stdout);
            LeavePlaybackContext();
            s_state.store(DialogueState::IDLE);
            s_isPlaying = false;
            return;
        }

        // --- Restore game's audio context ---
        LeavePlaybackContext();

        // Calculate audio duration in ms + 500ms grace period for fail-safe timeout
        float durationSec = (float)info.pcmSize / (float)(info.sampleRate * info.channels * (info.bitsPerSample / 8));
        extern uint32_t CTimer_GetTimeInMilliseconds();
        // Use standard clock for fallback
        s_playbackEndTime = (uint32_t)(durationSec * 1000.0f) + 600;
        
        s_isPlaying = true;
        s_state.store(DialogueState::PLAYING);
    }

    // Check if playback finished
    if (s_isPlaying) {
        EnterPlaybackContext();
        ALint state = AL_STOPPED;
        alGetSourcei(s_alSource, AL_SOURCE_STATE, &state);
        LeavePlaybackContext();

        if (state != AL_PLAYING) {
            printf("[AINpc] Playback finished.\n");
            fflush(stdout);
            s_isPlaying = false;
            s_state.store(DialogueState::IDLE);
        }
    }
}

bool AINpcDialogue::IsPlaying()
{
    return s_isPlaying || s_httpBusy.load();
}

// =============================================================================
// HUD — Draw recording/processing/playing indicator
// =============================================================================

void AINpcDialogue::DrawHUD()
{
    // We use printf for now since drawing on screen requires
    // CFont/CSprite2d which need the game's rendering context.
    // For V1, the console output is our "HUD".
}
