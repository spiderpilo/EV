from ev.config import SYSTEM_PROMPT


def build_messages(user_message: str, context: dict | None = None, system_prompt: str | None = None,
                   history: list[dict] | None = None) -> list[dict]:
    """Chat messages for one turn. Everything system-level goes in a single leading message,
    because many chat templates reject or ignore a second one."""
    system = system_prompt or SYSTEM_PROMPT
    perception = []
    if context and "face_recognized" in context:
        who = "Piolo (owner)" if context["face_recognized"] else "unknown person"
        perception.append(f"You can see: {who}")
    if context and "voice_verified" in context:
        status = "verified as owner" if context["voice_verified"] else "not verified"
        perception.append(f"Speaker: {status}")
    if perception:
        system += "\n\nCurrent perception: " + "; ".join(perception)
    return [{"role": "system", "content": system}, *(history or []),
            {"role": "user", "content": user_message}]


def recent_conversation(history: list[dict] | None, turns: int = 3, clip: int = 1000) -> str:
    """The last few turns as plain text, for models that don't share EV's chat history."""
    names = {"user": "Piolo", "assistant": "EV"}
    return "\n".join(f"{names.get(m['role'], m['role'])}: {m['content'][:clip]}"
                     for m in (history or [])[-turns * 2:])
