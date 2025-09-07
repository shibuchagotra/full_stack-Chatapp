from __future__ import annotations
from dataclasses import dataclass, fields
from typing import Optional
from langchain_groq import ChatGroq

@dataclass(kw_only=True)
class Configuration:
    """Configuration for the ChatGroq agent."""
    model: str = "gemma2-9b-it"

    @classmethod
    def from_runnable_config(cls, config: Optional[dict] = None) -> Configuration:
        configurable = (config.get("configurable") or {}) if config else {}
        _fields = {f.name for f in fields(cls) if f.init}
        return cls(**{k: v for k, v in configurable.items() if k in _fields})

