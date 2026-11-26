#pragma once
// =============================================================================
// AINpcDialogue — AI NPC Dialogue System
// =============================================================================
// Handles: microphone capture (OpenAL), HTTP transport (cpp-httplib),
//          and WAV playback of NPC responses.
//
// Usage: Call AINpcDialogue::StartRecording() when T is pressed,
//        AINpcDialogue::StopAndSend() when T is released.
//        The module runs the HTTP request on a background thread
//        so the game doesn't freeze during the network call.
// =============================================================================

#include <cstdint>

class AINpcDialogue
{
public:
    // Call once at game init (e.g. from CGame::InitialiseRenderWare)
    static void Init();

    // Call once at game shutdown
    static void Shutdown();

    // Tell the backend who we're talking to (gender + model name + ped type
    // pick the role/personality/voice; npcId keeps the same persona per ped).
    static void SetTargetNpc(bool isFemale, const char* modelName, int pedType, uintptr_t npcId);

    // Start recording microphone audio (called when T is pressed)
    static void StartRecording();

    // Stop recording and send audio to the Python backend (called when T is released)
    // This runs the HTTP request on a background thread.
    static void StopAndSend();

    // Pump the response — call every frame from ProcessControl.
    // Returns true if the NPC response audio is currently playing.
    static bool IsPlaying();

    // Call every frame to poll for finished HTTP responses and start playback.
    static void Update();

    // Is the system currently recording from the mic?
    static bool IsRecording();

    // Draw a small HUD indicator showing recording / processing / playing state
    static void DrawHUD();
};
