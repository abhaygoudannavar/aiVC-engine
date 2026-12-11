#include "AINpcDialogue.h"

#include <atomic>
#include <chrono>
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

#ifdef _WIN32
// On Windows the request goes through WinHTTP, Windows' own HTTPS stack (system certificates,
// system proxy). cpp-httplib's OpenSSL reader gave up after ~0.5 s on Windows ("Failed to read
// connection") while the backend needs a second or two to think and speak.
#include <winhttp.h>
#pragma comment(lib, "winhttp.lib")

struct WinHttpReply {
    int         status = 0;
    std::string body, action, amount, text, error;
};

static std::wstring Widen(const std::string& s) {
    int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int)s.size(), nullptr, 0);
    std::wstring w(n, L'\0');
    if (n > 0) MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int)s.size(), &w[0], n);
    return w;
}

static std::string QueryHeaderAscii(HINTERNET req, const wchar_t* name) {
    DWORD size = 0;
    WinHttpQueryHeaders(req, WINHTTP_QUERY_CUSTOM, name, WINHTTP_NO_OUTPUT_BUFFER, &size, WINHTTP_NO_HEADER_INDEX);
    if (GetLastError() != ERROR_INSUFFICIENT_BUFFER || size == 0) return "";
    std::wstring v(size / sizeof(wchar_t), L'\0');
    if (!WinHttpQueryHeaders(req, WINHTTP_QUERY_CUSTOM, name, &v[0], &size, WINHTTP_NO_HEADER_INDEX)) return "";
    v.resize(size / sizeof(wchar_t));
    std::string out;
    for (wchar_t c : v) out += (c < 128) ? (char)c : '?';
    return out;
}

static WinHttpReply WinHttpPost(const std::string& url, const std::string& apiKey,
                                const std::string& contentType, const std::string& body) {
    WinHttpReply r;
    std::wstring wurl = Widen(url);
    wchar_t host[256] = {}, path[2048] = {};
    URL_COMPONENTS uc = {};
    uc.dwStructSize = sizeof(uc);
    uc.lpszHostName = host; uc.dwHostNameLength = 256;
    uc.lpszUrlPath  = path; uc.dwUrlPathLength  = 2048;
    if (!WinHttpCrackUrl(wurl.c_str(), 0, 0, &uc)) { r.error = "bad backend URL"; return r; }

    HINTERNET ses = WinHttpOpen(L"aiVC/1.0", WINHTTP_ACCESS_TYPE_DEFAULT_PROXY,
                                WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0);
    HINTERNET con = ses ? WinHttpConnect(ses, host, uc.nPort, 0) : nullptr;
    HINTERNET req = con ? WinHttpOpenRequest(con, L"POST", path, nullptr, WINHTTP_NO_REFERER,
                                             WINHTTP_DEFAULT_ACCEPT_TYPES,
                                             uc.nScheme == INTERNET_SCHEME_HTTPS ? WINHTTP_FLAG_SECURE : 0)
                        : nullptr;
    if (req) {
        // resolve, connect, send, receive (ms): the backend may take a while on a slow turn
        WinHttpSetTimeouts(req, 10000, 10000, 30000, 60000);
        std::wstring headers = L"Content-Type: " + Widen(contentType) + L"\r\n";
        if (!apiKey.empty()) headers += L"X-API-Key: " + Widen(apiKey) + L"\r\n";
        if (WinHttpSendRequest(req, headers.c_str(), (DWORD)-1L, (LPVOID)body.data(), (DWORD)body.size(),
                               (DWORD)body.size(), 0) &&
            WinHttpReceiveResponse(req, nullptr)) {
            DWORD status = 0, size = sizeof(status);
            WinHttpQueryHeaders(req, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                                WINHTTP_HEADER_NAME_BY_INDEX, &status, &size, WINHTTP_NO_HEADER_INDEX);
            r.status = (int)status;
            r.action = QueryHeaderAscii(req, L"X-NPC-Action");
            r.amount = QueryHeaderAscii(req, L"X-NPC-Amount");
            r.text   = QueryHeaderAscii(req, L"X-NPC-Response");
            for (;;) {
                DWORD avail = 0, got = 0;
                if (!WinHttpQueryDataAvailable(req, &avail) || avail == 0) break;
                size_t at = r.body.size();
                r.body.resize(at + avail);
                if (!WinHttpReadData(req, &r.body[at], avail, &got)) { r.body.resize(at); break; }
                r.body.resize(at + got);
            }
        }
    }
    if (r.status == 0) r.error = "WinHTTP error " + std::to_string(GetLastError());
    if (req) WinHttpCloseHandle(req);
    if (con) WinHttpCloseHandle(con);
    if (ses) WinHttpCloseHandle(ses);
    return r;
}

static std::string BuildMultipart(const httplib::UploadFormDataItems& items, const std::string& boundary) {
    std::string out;
    for (const auto& it : items) {
        out += "--" + boundary + "\r\nContent-Disposition: form-data; name=\"" + it.name + "\"";
        if (!it.filename.empty()) out += "; filename=\"" + it.filename + "\"";
        out += "\r\n";
        if (!it.content_type.empty()) out += "Content-Type: " + it.content_type + "\r\n";
        out += "\r\n" + it.content + "\r\n";
    }
    return out + "--" + boundary + "--\r\n";
}
#endif

// AI backend, read from ai_config.txt in the game folder ("server = ...", "api_key = ..."), where
// players paste their Living Pixels API key. The environment variables AIVC_BACKEND_URL and
// AIVC_API_KEY override the file; with neither, the game uses a backend on this PC.
static const char*  kConfigFile        = "ai_config.txt";
static const char*  kDefaultBackendUrl = "http://127.0.0.1:8000";
struct BackendConfig {
    std::string url;       // as configured, without a trailing slash
    std::string origin;    // scheme://host[:port]
    std::string basePath;  // path prefix, e.g. "/aivc" (may be empty)
    std::string apiKey;
};
static BackendConfig s_backend;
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
static std::string          s_responseText;      // the NPC's words (X-NPC-Response)
static std::string          s_subtitleText;
static int                  s_subtitleMs = 0;
static bool                 s_subtitleReady = false;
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

static std::string Trim(const std::string& s)
{
    size_t b = s.find_first_not_of(" \t\r\n");
    size_t e = s.find_last_not_of(" \t\r\n");
    return b == std::string::npos ? "" : s.substr(b, e - b + 1);
}

// Reads "key = value" lines; '#' starts a comment line.
static void ReadConfigFile(std::string& server, std::string& apiKey)
{
    FILE* f = fopen(kConfigFile, "r");
    if (!f)
        return;
    char line[1024];
    while (fgets(line, sizeof(line), f)) {
        std::string text = Trim(line);
        size_t eq = text.find('=');
        if (text.empty() || text[0] == '#' || eq == std::string::npos)
            continue;
        std::string name = Trim(text.substr(0, eq));
        std::string value = Trim(text.substr(eq + 1));
        if (name == "server")
            server = value;
        else if (name == "api_key")
            apiKey = value;
    }
    fclose(f);
}

static void LoadBackendConfig()
{
    std::string fileServer, fileKey;
    ReadConfigFile(fileServer, fileKey);

    const char* env = getenv("AIVC_BACKEND_URL");
    std::string url = (env && *env) ? env : !fileServer.empty() ? fileServer : kDefaultBackendUrl;
    while (!url.empty() && url.back() == '/')
        url.pop_back();

    size_t scheme = url.find("://");
    size_t pathStart = url.find('/', scheme == std::string::npos ? 0 : scheme + 3);
    s_backend.url = url;
    s_backend.origin = pathStart == std::string::npos ? url : url.substr(0, pathStart);
    s_backend.basePath = pathStart == std::string::npos ? "" : url.substr(pathStart);

    const char* key = getenv("AIVC_API_KEY");
    s_backend.apiKey = (key && *key) ? key : fileKey;

    Log("AI backend: %s%s", s_backend.url.c_str(), s_backend.apiKey.empty() ? "" : " (with API key)");
    if (s_backend.apiKey.empty() && s_backend.origin.find("127.0.0.1") == std::string::npos
        && s_backend.origin.find("localhost") == std::string::npos)
        Log("No API key: paste your Living Pixels API key into %s in the game folder", kConfigFile);
#ifndef CPPHTTPLIB_OPENSSL_SUPPORT
    if (s_backend.origin.rfind("https://", 0) == 0)
        Log("This build has no HTTPS support, so %s cannot be reached. Rebuild with OpenSSL.", s_backend.url.c_str());
#endif
}

void AINpcDialogue::Init()
{
    LoadBackendConfig();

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
                                zone = s_playerZone, backend = s_backend]() {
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

        auto started = std::chrono::steady_clock::now();
        int status = 0;
        std::string body, actionHeader, amountHeader, responseText, error;
#ifdef _WIN32
        std::string boundary = "----aiVCBoundary" + std::to_string(GetTickCount64());
        WinHttpReply reply = WinHttpPost(backend.url + "/chat", backend.apiKey,
                                         "multipart/form-data; boundary=" + boundary,
                                         BuildMultipart(form, boundary));
        status = reply.status; body = std::move(reply.body);
        actionHeader = reply.action; amountHeader = reply.amount; error = reply.error;
        responseText = reply.text;
#else
        httplib::Client client(backend.origin);
        client.set_connection_timeout(5);
        client.set_read_timeout(30);
        if (!backend.apiKey.empty())
            client.set_default_headers({ { "X-API-Key", backend.apiKey } });
        auto res = client.Post(backend.basePath + "/chat", form);
        if (res) {
            status = res->status; body = res->body;
            actionHeader = res->get_header_value("X-NPC-Action");
            amountHeader = res->get_header_value("X-NPC-Amount");
            responseText = res->get_header_value("X-NPC-Response");
        } else {
            error = httplib::to_string(res.error());
        }
#endif
        long long waitedMs = (long long)std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - started).count();
        if (status)
            Log("Backend answered HTTP %d after %lld ms", status, waitedMs);
        if (status == 200) {
            std::lock_guard<std::mutex> lock(s_responseMutex);
            s_responseWav.assign(body.begin(), body.end());
            s_responseAction = ParseAction(actionHeader);
            s_responseAmount = atoi(amountHeader.c_str());
            s_responseText = responseText;
            s_responseReady.store(true);
        } else if (status == 401) {
            Log("The AI backend refused the API key, check api_key in %s", kConfigFile);
        } else if (status == 429) {
            Log("API key limit reached, try again later");
        } else if (status) {
            Log("Backend returned HTTP %d", status);
        } else {
            Log("Could not reach the backend at %s after %lld ms: %s", backend.url.c_str(), waitedMs,
                error.c_str());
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
    if (!s_responseText.empty()) {
        int bytesPerSecond = info.sampleRate * info.channels * (info.bitsPerSample / 8);
        s_subtitleMs = bytesPerSecond > 0 ? (int)((long long)info.pcmSize * 1000 / bytesPerSecond) + 800 : 5000;
        s_subtitleText = s_responseText;
        s_subtitleReady = true;
    }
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

bool AINpcDialogue::TakeSubtitle(std::string& text, int& durationMs)
{
    if (!s_subtitleReady)
        return false;
    s_subtitleReady = false;
    // The game's message box holds 255 characters and treats '~' as a formatting code.
    std::string clean;
    for (char c : s_subtitleText)
        if (c >= 32 && c < 127 && c != '~')
            clean += c;
    if (clean.size() > 240) {
        size_t cut = clean.rfind(' ', 236);
        clean = clean.substr(0, cut == std::string::npos ? 236 : cut) + "...";
    }
    text = clean;
    durationMs = s_subtitleMs;
    return !text.empty();
}

NpcAction AINpcDialogue::TakeAction(int& amount)
{
    NpcAction action = s_pendingAction;
    amount = s_pendingAmount;
    s_pendingAction = NpcAction::None;
    s_pendingAmount = 0;
    return action;
}
