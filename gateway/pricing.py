"""Token-cost estimates from a price table (USD per 1M tokens) kept in YAML.

Prices change and differ by account, so they live in a file you edit, not in code.
A model with no entry gets no cost (None) rather than a guess.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field


class ModelPrice(BaseModel):
    model_config = ConfigDict(extra="forbid")
    input: float = Field(ge=0)  # USD per 1M prompt tokens
    output: float = Field(ge=0)  # USD per 1M completion tokens


class PriceTable(BaseModel):
    model_config = ConfigDict(extra="forbid")
    currency: str = "USD"
    models: dict[str, ModelPrice] = Field(default_factory=dict)

    @classmethod
    def from_file(cls, path: str | Path | None) -> PriceTable:
        if not path or not Path(path).exists():
            return cls()
        return cls.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})

    def price_for(self, model: str | None) -> ModelPrice | None:
        """Exact name first, then the longest listed prefix, so a dated
        name like ``gpt-4o-mini-2024-07-18`` uses the ``gpt-4o-mini`` price."""
        if not model:
            return None
        if model in self.models:
            return self.models[model]
        prefixes = [name for name in self.models if model.startswith(name)]
        return self.models[max(prefixes, key=len)] if prefixes else None

    def cost(self, model: str | None, prompt_tokens: int, completion_tokens: int) -> float | None:
        price = self.price_for(model)
        if price is None:
            return None
        return round((prompt_tokens * price.input + completion_tokens * price.output) / 1_000_000, 8)
