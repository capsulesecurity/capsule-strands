"""Capsule plugin for Strands Agents.

Puts a Strands agent's prompts and tool calls behind Capsule policies and reports every session for audit.
"""

from .config import CapsuleConfig
from .plugin import PLUGIN_VERSION, CapsuleBlockedError, CapsulePlugin

__all__ = ["CapsuleBlockedError", "CapsuleConfig", "CapsulePlugin", "PLUGIN_VERSION"]
