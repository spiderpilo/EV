"""Coding-agent subsystem: EV delegates software-engineering work to a local coding agent."""
from ev.coding.agent import CodingAgent
from ev.coding.claude_agent import ClaudeCodingAgent
from ev.coding.service import CodingError, CodingService

__all__ = ["CodingAgent", "ClaudeCodingAgent", "CodingError", "CodingService"]
