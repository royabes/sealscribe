import threading
from pathlib import Path

import yaml


class ModelRegistry:
    """Config-driven model registry. Each capability has an `active` model and a set
    of `options`. The active model is swappable at runtime and persists to disk."""

    def __init__(self, path: str):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._data: dict = {}
        self.reload()

    def reload(self) -> None:
        with open(self.path, "r") as f:
            self._data = yaml.safe_load(f) or {}

    def capabilities(self) -> list[str]:
        return list(self._data.keys())

    def all(self) -> dict:
        return self._data

    def capability(self, name: str) -> dict:
        if name not in self._data:
            raise KeyError(name)
        return self._data[name]

    def active(self, capability: str) -> dict:
        cap = self.capability(capability)
        active_name = cap.get("active")
        options = cap.get("options", {}) or {}
        if active_name not in options:
            raise KeyError(
                f"active model '{active_name}' missing from options for '{capability}'"
            )
        return {"name": active_name, **options[active_name]}

    def option(self, capability: str, name: str) -> dict:
        cap = self.capability(capability)
        options = cap.get("options", {}) or {}
        if name not in options:
            raise KeyError(name)
        return {"name": name, **options[name]}

    def set_active(self, capability: str, name: str) -> dict:
        with self._lock:
            cap = self.capability(capability)
            if name not in (cap.get("options", {}) or {}):
                raise ValueError(
                    f"unknown model '{name}' for capability '{capability}'"
                )
            cap["active"] = name
            self._persist()
        return self.active(capability)

    def _persist(self) -> None:
        with open(self.path, "w") as f:
            yaml.safe_dump(self._data, f, sort_keys=False)
