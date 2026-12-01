#include "AINpcDialogue.h"

#include <atomic>
#include <cstdarg>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <AL/al.h>
#include <AL/alc.h>

#define CPPHTTPLIB_IMPLEMENTATION
#include "../../vendor/httplib/httplib.h"

static const char*  kBackendUrl       = "http://127.0.0.1:8000";
static const int    kMicSampleRate    = 16000;
static const size_t kMaxRecordSamples = kMicSampleRate * 15;
static const size_t kMinRecordSamples = kMicSampleRate / 2;
static const int    kSilencePeak      = 200;

// Microphone capture
static ALCdevice*           s_captureDevice = nullptr;
static bool                 s_isRecording   = false;
static std::vector<int16_t> s_micBuffer;

// NPC voice playback uses its own device and context so it never touches game audio
static ALCdevice*  s_playDevice  = nullptr;
static ALCcontext* s_playContext = nullptr;
static ALCcontext* s_savedContext = nullptr;
static ALuint      s_alSource    = 0;
static ALuint      s_alBuffer    = 0;
static bool        s_isPlaying   = false;

// Backend request
static std::thread          s_httpThread;
static std::mutex           s_responseMutex;
static std::vector<uint8_t> s_responseWav;
static std::atomic<bool>    s_responseReady{false};
static std::atomic<bool>    s_httpBusy{false};
static NpcAction            s_responseAction = NpcAction::None;
static int                  s_responseAmount = 0;

// Action of the reply that is currently playing, collected by TakeAction()
static NpcAction s_pendingAction = NpcAction::None;
static int       s_pendingAmount = 0;

// Target NPC, sent along with the recording
static std::string s_npcGender = "unknown";
static std::string s_npcModel  = "unknown";
static std::string s_npcType   = "unknown";
static std::string s_npcId     = "0";

// World state, sent along with the recording
static std::string s_gameTime    = "";
static std::string s_weather     = "";
static std::string s_wantedLevel = "0";

// What the NPC can see about the player
static std::string s_playerWeapon  = "0";
static std::string s_playerVehicle = "";
static std::string s_playerHealth  = "100";
static std::string s_playerArmour  = "0";
static std::string s_playerZone    = "";

// Same order as eWeatherType in renderer/Weather.h
static const char* const kWeatherNames[] = {
    "sunny", "cloudy", "rainy", "foggy", "extra_sunny", "hurricane",
};

// Same order as ePedType in peds/PedType.h
static const char* const kPedTypeNames[] = {
    "player1", "player2", "player3", "player4",
    "civmale", "civfemale", "cop",
    "gang1", "gang2", "gang3", "gang4", "gang5", "gang6", "gang7", "gang8", "gang9",
    "emergency", "fireman", "criminal", "unused1", "prostitute", "special", "unused2",
};

static void Log(const char* fmt, ...)
{
    va_list args;
    va_start(args, fmt);
    printf("[AINpc] ");
    vprintf(fmt, args);
    printf("\n");
    fflush(stdout);
    va_end(args);
}

// -----------------------------------------------------------------------------
// WAV helpers
// -----------------------------------------------------------------------------

static std::vector<uint8_t> BuildWavFile(const int16_t* samples, size_t numSamples,
                                         uint32_t sampleRate, uint16_t channels)
{
    uint32_t dataSize      = (uint32_t)(numSamples * sizeof(int16_t));
    uint32_t riffSize      = 36 + dataSize;
    uint32_t fmtSize       = 16;
    uint16_t pcmFormat     = 1;
    uint16_t bitsPerSample = 16;
    uint16_t blockAlign    = channels * 2;
    uint32_t byteRate      = sampleRate * blockAlign;

    std::vector<uint8_t> wav(44 + dataSize);
    uint8_t* p = wav.data();
    auto put = [&p](const void* src, size_t n) { memcpy(p, src, n); p += n; };

    put("RIFF", 4); put(&riffSize, 4); put("WAVE", 4);
    put("fmt ", 4); put(&fmtSize, 4); put(&pcmFormat, 2); put(&channels, 2);
    put(&sampleRate, 4); put(&byteRate, 4); put(&blockAlign, 2); put(&bitsPerSample, 2);
    put("data", 4); put(&dataSize, 4); put(samples, dataSize);
    return wav;
}

struct WavInfo {
    const uint8_t* pcmData;
    uint32_t pcmSize;
    uint16_t channels;
    uint32_t sampleRate;
    uint16_t bitsPerSample;
};

static bool ParseWavHeader(const uint8_t* data, size_t size, WavInfo& info)
{
    if (size < 44 || memcmp(data, "RIFF", 4) != 0 || memcmp(data + 8, "WAVE", 4) != 0)
        return false;

    bool foundFmt = false;
    size_t pos = 12;
    while (pos + 8 < size) {
        uint32_t chunkSize;
        memcpy(&chunkSize, data + pos + 4, 4);

        if (memcmp(data + pos, "fmt ", 4) == 0) {
            if (pos + 8 + chunkSize > size) return false;
            memcpy(&info.channels, data + pos + 10, 2);
            memcpy(&info.sampleRate, data + pos + 12, 4);
            memcpy(&info.bitsPerSample, data + pos + 22, 2);
            foundFmt = true;
        } else if (memcmp(data + pos, "data", 4) == 0) {
            info.pcmData = data + pos + 8;
            info.pcmSize = chunkSize;
            return foundFmt;
        }
        pos += 8 + chunkSize;
    }
    return false;
}

static void EnterPlaybackContext()
{
    s_savedContext = alcGetCurrentContext();
    alcMakeContextCurrent(s_playContext);
}

static void LeavePlaybackContext()
{
    alcMakeContextCurrent(s_savedContext);
    s_savedContext = nullptr;
}

// OpenAL's capture ring buffer is small, so it is drained every frame while recording.
static void DrainCapture()
{
    if (!s_captureDevice) return;
    ALCint available = 0;
    alcGetIntegerv(s_captureDevice, ALC_CAPTURE_SAMPLES, 1, &available);
    if (available <= 0) return;
    size_t oldSize = s_micBuffer.size();
    s_micBuffer.resize(oldSize + (size_t)available);
    alcCaptureSamples(s_captureDevice, s_micBuffer.data() + oldSize, available);
}

// -----------------------------------------------------------------------------
// Lifecycle
// -----------------------------------------------------------------------------

void AINpcDialogue::Init()
{
#ifndef _WIN32
    // The default ~60 ms PulseAudio buffer underruns on WSLg's audio bridge and the
    // NPC voice crackles. Only devices opened after this point are affected, so the
    // game's own audio device keeps its settings.
    setenv("PULSE_LATENCY_MSEC", "150", 0);
#endif

    s_playDevice = alcOpenDevice(nullptr);
    if (s_playDevice)
        s_playContext = alcCreateContext(s_playDevice, nullptr);

    if (s_playContext) {
        ALCcontext* prevContext = alcGetCurrentContext();
        alcMakeContextCurrent(s_playContext);
        alGenSources(1, &s_alSource);
        alGenBuffers(1, &s_alBuffer);
        alSourcef(s_alSource, AL_GAIN, 1.0f);
        alSourcei(s_alSource, AL_SOURCE_RELATIVE, AL_TRUE);
        alSource3f(s_alSource, AL_POSITION, 0.0f, 0.0f, 0.0f);
        alcMakeContextCurrent(prevContext);
        Log("Playback device ready");
    } else {
        Log("Could not open playback device, NPC replies will be silent");
    }

    s_captureDevice = alcCaptureOpenDevice(nullptr, kMicSampleRate, AL_FORMAT_MONO16, kMicSampleRate * 5);
    if (s_captureDevice) {
        const char* name = alcGetString(s_captureDevice, ALC_CAPTURE_DEVICE_SPECIFIER);
        Log("Microphone: %s", name ? name : "unknown");
    } else {
        Log("Could not open microphone");
    }
}

void AINpcDialogue::Shutdown()
{
    if (s_captureDevice) {
        if (s_isRecording)
            alcCaptureStop(s_captureDevice);
        alcCaptureCloseDevice(s_captureDevice);
        s_captureDevice = nullptr;
        s_isRecording = false;
    }

    if (s_playContext) {
        ALCcontext* prevContext = alcGetCurrentContext();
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
        alcMakeContextCurrent(prevContext);
        alcDestroyContext(s_playContext);
        s_playContext = nullptr;
    }
    if (s_playDevice) {
        alcCloseDevice(s_playDevice);
        s_playDevice = nullptr;
    }

    if (s_httpThread.joinable())
        s_httpThread.join();
}

// -----------------------------------------------------------------------------
// Conversation
// -----------------------------------------------------------------------------

void AINpcDialogue::SetTargetNpc(bool isFemale, const char* modelName, int pedType, uintptr_t npcId)
{
    const int numTypes = (int)(sizeof(kPedTypeNames) / sizeof(kPedTypeNames[0]));

    s_npcGender = isFemale ? "female" : "male";
    s_npcModel  = (modelName && *modelName) ? modelName : "unknown";
    s_npcType   = (pedType >= 0 && pedType < numTypes) ? kPedTypeNames[pedType] : "unknown";

    char id[32];
    snprintf(id, sizeof(id), "%llx", (unsigned long long)npcId);
    s_npcId = id;
}

void AINpcDialogue::SetWorldState(int hours, int minutes, int weather, int wantedLevel)
{
    const int numWeathers = (int)(sizeof(kWeatherNames) / sizeof(kWeatherNames[0]));

    char time[8];
    snprintf(time, sizeof(time), "%02d:%02d", hours, minutes);
    s_gameTime    = time;
    s_weather     = (weather >= 0 && weather < numWeathers) ? kWeatherNames[weather] : "";
    s_wantedLevel = std::to_string(wantedLevel);
}

void AINpcDialogue::SetPlayerState(int weapon, const char* vehicle, int health, int armour, const char* zone)
{
    s_playerWeapon  = std::to_string(weapon);
    s_playerVehicle = vehicle ? vehicle : "";
    s_playerHealth  = std::to_string(health);
    s_playerArmour  = std::to_string(armour);
    s_playerZone    = zone ? zone : "";
}

static NpcAction ParseAction(const std::string& name)
{
    if (name == "flee")         return NpcAction::Flee;
    if (name == "report_crime") return NpcAction::ReportCrime;
    if (name == "give_money")   return NpcAction::GiveMoney;
    if (name == "refuse_money") return NpcAction::RefuseMoney;
    if (name == "follow")       return NpcAction::Follow;
    if (name == "dismiss")      return NpcAction::Dismiss;
    return NpcAction::None;
}

void AINpcDialogue::StartRecording()
{
    if (!s_captureDevice) {
        Log("No microphone available");
        return;
    }
    if (s_isRecording || s_httpBusy.load())
        return;

    s_micBuffer.clear();
    alcCaptureStart(s_captureDevice);
    s_isRecording = true;
    Log("Recording...");
}

bool AINpcDialogue::IsRecording()
{
    return s_isRecording;
}

static void SendToBackend(std::vector<uint8_t> wav)
{
    // A finished request thread is detached rather than joined so the game loop never blocks.
    if (s_httpThread.joinable())
        s_httpThread.detach();

    s_httpBusy.store(true);
    s_responseReady.store(false);

    s_httpThread = std::thread([wav = std::move(wav), gender = s_npcGender, model = s_npcModel,
                                type = s_npcType, id = s_npcId, time = s_gameTime,
                                weather = s_weather, wanted = s_wantedLevel,
                                weapon = s_playerWeapon, vehicle = s_playerVehicle,
                                health = s_playerHealth, armour = s_playerArmour,
                                zone = s_playerZone]() {
        httplib::Client client(kBackendUrl);
        client.set_connection_timeout(5);
        client.set_read_timeout(30);

        httplib::UploadFormDataItems form = {
            { "audio", std::string(wav.begin(), wav.end()), "recording.wav", "audio/wav" },
            { "npc_gender", gender, "", "" },
            { "npc_model",  model,  "", "" },
            { "npc_type",   type,   "", "" },
            { "npc_id",     id,     "", "" },
            { "game_time",    time,    "", "" },
            { "weather",      weather, "", "" },
            { "wanted_level", wanted,  "", "" },
            { "player_weapon",  weapon,  "", "" },
            { "player_vehicle", vehicle, "", "" },
            { "player_health",  health,  "", "" },
            { "player_armour",  armour,  "", "" },
            { "player_zone",    zone,    "", "" },
        };

        auto res = client.Post("/chat", form);
        if (res && res->status == 200) {
            std::lock_guard<std::mutex> lock(s_responseMutex);
            s_responseWav.assign(res->body.begin(), res->body.end());
            s_responseAction = ParseAction(res->get_header_value("X-NPC-Action"));
            s_responseAmount = atoi(res->get_header_value("X-NPC-Amount").c_str());
            s_responseReady.store(true);
        } else if (res) {
            Log("Backend returned HTTP %d", res->status);
        } else {
            Log("Could not reach the backend at %s, is it running?", kBackendUrl);
        }
        s_httpBusy.store(false);
    });
}

void AINpcDialogue::StopAndSend()
{
    if (!s_isRecording || !s_captureDevice)
        return;

    alcCaptureStop(s_captureDevice);
    s_isRecording = false;

    DrainCapture();
    if (s_micBuffer.size() > kMaxRecordSamples)
        s_micBuffer.resize(kMaxRecordSamples);

    // A quick tap of T is not an attempt to talk.
    if (s_micBuffer.size() < kMinRecordSamples)
        return;

    int peak = 0;
    for (int16_t sample : s_micBuffer) {
        int level = sample < 0 ? -(int)sample : sample;
        if (level > peak) peak = level;
    }
    Log("Recorded %.1fs, peak level %d", s_micBuffer.size() / (float)kMicSampleRate, peak);
    if (peak < kSilencePeak)
        Log("Recording is silent, check that the microphone is not muted");

    SendToBackend(BuildWavFile(s_micBuffer.data(), s_micBuffer.size(), kMicSampleRate, 1));
}

static void PlayResponse()
{
    std::lock_guard<std::mutex> lock(s_responseMutex);

    WavInfo info;
    if (s_responseWav.empty() || !ParseWavHeader(s_responseWav.data(), s_responseWav.size(), info)) {
        Log("Invalid audio in backend response");
        return;
    }

    ALenum format;
    if (info.channels == 1 && info.bitsPerSample == 16)
        format = AL_FORMAT_MONO16;
    else if (info.channels == 2 && info.bitsPerSample == 16)
        format = AL_FORMAT_STEREO16;
    else if (info.channels == 1 && info.bitsPerSample == 8)
        format = AL_FORMAT_MONO8;
    else {
        Log("Unsupported audio format: %d channels, %d bits", info.channels, info.bitsPerSample);
        return;
    }

    EnterPlaybackContext();
    alSourceStop(s_alSource);
    alSourcei(s_alSource, AL_BUFFER, 0);
    alGetError();

    alBufferData(s_alBuffer, format, info.pcmData, info.pcmSize, info.sampleRate);
    alSourcei(s_alSource, AL_LOOPING, AL_FALSE);
    alSourcei(s_alSource, AL_BUFFER, s_alBuffer);
    alSourcePlay(s_alSource);

    ALenum err = alGetError();
    LeavePlaybackContext();

    if (err != AL_NO_ERROR) {
        Log("OpenAL playback error 0x%x", err);
        return;
    }
    s_isPlaying = true;
    s_pendingAction = s_responseAction;
    s_pendingAmount = s_responseAmount;
}

void AINpcDialogue::Update()
{
    if (s_isRecording) {
        DrainCapture();
        if (s_micBuffer.size() >= kMaxRecordSamples) {
            Log("Maximum recording length reached");
            StopAndSend();
        }
    }

    if (!s_playContext)
        return;

    if (s_responseReady.exchange(false))
        PlayResponse();

    if (s_isPlaying) {
        ALint state = AL_STOPPED;
        EnterPlaybackContext();
        alGetSourcei(s_alSource, AL_SOURCE_STATE, &state);
        LeavePlaybackContext();
        if (state != AL_PLAYING)
            s_isPlaying = false;
    }
}

bool AINpcDialogue::IsPlaying()
{
    return s_isPlaying || s_httpBusy.load();
}

NpcAction AINpcDialogue::TakeAction(int& amount)
{
    NpcAction action = s_pendingAction;
    amount = s_pendingAmount;
    s_pendingAction = NpcAction::None;
    s_pendingAmount = 0;
    return action;
}
