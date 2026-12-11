#pragma once

#include <cstdint>
#include <string>

// Something the NPC decided to do as part of its reply.
enum class NpcAction
{
    None,
    Flee,         // threatened: run away from the player
    ReportCrime,  // police heard about a crime: raise the wanted level
    GiveMoney,    // hands the player some cash
    RefuseMoney,
    Follow,       // agrees to be the player's backup: follows and fights alongside them
    Dismiss,      // a follower is told to leave
};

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

    // Game state the NPC is aware of: clock, weather (eWeatherType) and the player's wanted level.
    static void SetWorldState(int hours, int minutes, int weather, int wantedLevel);

    // What the NPC can see about the player: weapon (eWeaponType), vehicle model and
    // zone name (both may be null), health and armour.
    static void SetPlayerState(int weapon, const char* vehicle, int health, int armour, const char* zone);

    static void StartRecording();
    static void StopAndSend();

    static bool IsRecording();

    // True while waiting for the backend or playing the NPC's reply.
    static bool IsPlaying();

    // Returns the NPC's action once its reply starts playing, then resets to None.
    // amount is the cash given for GiveMoney.
    static NpcAction TakeAction(int& amount);

    // The NPC's words, once, when its reply starts playing: for a subtitle shown for durationMs.
    static bool TakeSubtitle(std::string& text, int& durationMs);
};
