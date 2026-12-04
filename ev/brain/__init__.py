def load_brain():
    """The brain chosen by LLM_BACKEND in ev/config.py."""
    from ev.config import LLM_BACKEND

    if LLM_BACKEND == "ollama":
        from ev.brain.ollama import OllamaBrain
        return OllamaBrain()
    if LLM_BACKEND == "transformers":
        from ev.brain.llm import LLMBrain
        return LLMBrain()
    raise ValueError(f"Unknown LLM_BACKEND: {LLM_BACKEND!r}")
