#pragma once

#include <cstdint>

// Voice conversations with NPCs.
//
// While the player holds T, microphone audio is captured with OpenAL. On release
// the clip is sent to the Python backend on a background thread, and the NPC's
// spoken reply is played back on a dedicated OpenAL context.
class AINpcDialogue
{
public:
    static void Init();
    static void Shutdown();

    // Call every frame: drains the microphone and starts playback when a reply arrives.
    static void Update();

    // Describes the NPC being spoken to; the backend uses it to pick a role and voice.
    static void SetTargetNpc(bool isFemale, const char* modelName, int pedType, uintptr_t npcId);

    static void StartRecording();
    static void StopAndSend();

    static bool IsRecording();

    // True while waiting for the backend or playing the NPC's reply.
    static bool IsPlaying();
};
