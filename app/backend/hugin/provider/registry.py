"""The model registry: ``config/models.toml`` loaded and validated, and a provider per id.

Swapping a model is a change of configuration: a new entry, then one value, ``[roles] chat``
of the registry. ``HUGIN_ACTIVE_MODEL`` or ``--model`` override it for one run. No code changes.
"""

import hashlib
import json
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from hugin.calllog import CallLog, JsonlCallLog
from hugin.core.config import Settings
from hugin.core.egress import AllowList
from hugin.core.secrets import EnvSecrets, SecretSource
from hugin.provider.contract import ModelEntry, ModelProvider
from hugin.provider.openai_compat import OpenAICompatProvider
from hugin.provider.transport import check_address


class RegistryError(Exception):
    """The registry file is missing or invalid, or does not hold the requested model."""


class _Roles(BaseModel):
    """Which registry id the app uses for each role. The only role is ``chat``; an unknown key
    is refused, so a typo fails."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    chat: str | None = Field(default=None, min_length=1)


class _RegistryFile(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    models: tuple[ModelEntry, ...] = Field(min_length=1)
    roles: _Roles | None = None


class _Address(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    endpoint: str | None = None
    socket: str | None = None

    @model_validator(mode="after")
    def _one_address(self) -> Self:
        if (self.endpoint is None) == (self.socket is None):
            raise ValueError("[address] needs exactly one of endpoint and socket")
        return self


class _OverlayFile(BaseModel):
    """A registry that takes its entries from another file in its directory and replaces only
    their address. Holds ``base`` and ``[address]``, nothing else."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    base: str = Field(min_length=1)
    address: _Address

    @model_validator(mode="after")
    def _base_is_a_file_name(self) -> Self:
        if Path(self.base).name != self.base or self.base in {".", ".."}:
            raise ValueError(f"base {self.base!r} must be a file name in the same directory")
        return self


# The one address field an overlay sets, ``endpoint`` or ``socket``, with its value.
type Address = dict[str, str]


def read_toml(path: Path, what: str = "model registry") -> dict[str, Any]:
    """The TOML file at ``path``; ``RegistryError`` naming ``what`` and the path otherwise."""
    try:
        with path.open("rb") as file:
            return tomllib.load(file)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise RegistryError(f"{what} {path}: {exc}") from exc


def read_overlay(path: Path, raw: dict[str, Any], what: str) -> tuple[dict[str, Any], Address]:
    """An overlay (``raw``, read from ``path``): its base, read raw, and the address that
    replaces every address in it. The same rules for the model and the embedder registry: only
    ``base`` and ``[address]``, the base a file name in the same directory and not itself an
    overlay, exactly one of ``endpoint`` and ``socket``. ``RegistryError`` otherwise."""
    try:
        overlay = _OverlayFile.model_validate(raw)
    except ValidationError as exc:
        raise RegistryError(f"{what} {path}: {exc}") from exc
    base_raw = read_toml(path.parent / overlay.base, what)
    if "base" in base_raw:
        raise RegistryError(
            f"{what} {path}: base {overlay.base!r} is itself an overlay; "
            "an overlay names a full registry"
        )
    address = {"endpoint": overlay.address.endpoint, "socket": overlay.address.socket}
    return base_raw, {key: value for key, value in address.items() if value is not None}


def with_address(item: object, address: Address) -> object:
    """``item``, a raw table with an address, with its ``endpoint`` and ``socket`` replaced by
    ``address``. Anything that is not a table is left as it is, for validation to name."""
    if not isinstance(item, dict):
        return item
    kept = {key: value for key, value in item.items() if key not in {"endpoint", "socket"}}
    return {**kept, **address}


def _resolve_overlay(path: Path, raw: dict[str, Any]) -> dict[str, Any]:
    """The overlay's raw content as a full registry: the base's models, their address replaced."""
    base_raw, address = read_overlay(path, raw, "model registry")
    resolved = dict(base_raw)
    resolved["models"] = [with_address(model, address) for model in base_raw.get("models", [])]
    return resolved


@dataclass(frozen=True, slots=True)
class Registry:
    path: Path
    entries: Mapping[str, ModelEntry]
    # Role name to registry id; empty when the file has no ``[roles]`` (test fixtures do not).
    roles: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))

    @classmethod
    def load(cls, path: Path) -> Self:
        raw = read_toml(path)
        if "base" in raw:
            raw = _resolve_overlay(path, raw)
        try:
            parsed = _RegistryFile.model_validate(raw)
        except ValidationError as exc:
            raise RegistryError(f"model registry {path}: {exc}") from exc
        entries: dict[str, ModelEntry] = {}
        for entry in parsed.models:
            if entry.id in entries:
                raise RegistryError(f"model registry {path}: id {entry.id!r} appears twice")
            entries[entry.id] = entry
        roles: dict[str, str] = {}
        if parsed.roles is not None and parsed.roles.chat is not None:
            roles["chat"] = parsed.roles.chat
        for role, model_id in roles.items():
            if model_id not in entries:
                known = ", ".join(sorted(entries))
                raise RegistryError(
                    f"model registry {path}: [roles] {role} names {model_id!r}, "
                    f"which is not an entry (known: {known})"
                )
        return cls(path, MappingProxyType(entries), MappingProxyType(roles))

    def entry(self, model_id: str) -> ModelEntry:
        try:
            return self.entries[model_id]
        except KeyError:
            known = ", ".join(sorted(self.entries))
            raise RegistryError(
                f"model {model_id!r} is not in {self.path} (known: {known})"
            ) from None

    def role(self, name: str) -> str:
        """The registry id the file sets for the role ``name``."""
        try:
            return self.roles[name]
        except KeyError:
            raise RegistryError(f"model registry {self.path}: [roles] {name} is not set") from None


def resolve_model_id(
    settings: Settings, registry: Registry, model_id: str | None = None
) -> tuple[str, str]:
    """The chat model's registry id and where it came from: ``--model`` (``model_id``), then
    ``HUGIN_ACTIVE_MODEL``, then ``[roles] chat`` of the registry. The one place that decides."""
    if model_id:
        return model_id, "--model"
    if settings.active_model:
        return settings.active_model, "HUGIN_ACTIVE_MODEL"
    if "chat" in registry.roles:
        return registry.roles["chat"], "roles.chat"
    raise RegistryError(
        f"no chat model: set [roles] chat in {registry.path}, "
        "or set HUGIN_ACTIVE_MODEL, or pass --model"
    )


def config_version(entry: BaseModel) -> str:
    """SHA-256 of the entry's canonical JSON, defaults included: a model's entry, or an
    embedder's (``config/embedders.toml``) with all its placements.

    The call log carries it, so it says exactly which configuration answered.
    """
    canonical = json.dumps(
        entry.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


def open_provider(
    settings: Settings,
    model_id: str | None = None,
    *,
    secrets: SecretSource | None = None,
    calllog: CallLog | None = None,
) -> ModelProvider:
    """A provider for ``model_id``, by default the chat model (``resolve_model_id``).

    The entry's ``key_ref`` is looked up in ``secrets``, by default ``EnvSecrets`` (the
    environment, then ``app/backend/.env``); no value, no key sent. Every call is written to
    ``calllog``, by default ``JsonlCallLog`` in ``HUGIN_CALLLOG_DIR``. Raises
    ``RegistryError`` for an unknown id and ``EgressBlocked`` if the model's address is not
    on the allow-list.
    """
    registry = Registry.load(settings.registry_path)
    entry = registry.entry(resolve_model_id(settings, registry, model_id)[0])
    allow = AllowList.parse(settings.egress_allow)
    # Before the key is fetched: no secret for a model this process may not reach, and a
    # secrets service would itself be a connection.
    check_address(entry, allow, name=entry.id)
    source = secrets if secrets is not None else EnvSecrets()
    key = source.get(entry.key_ref) if entry.key_ref else None
    match entry.adapter:
        case "openai_compat":
            return OpenAICompatProvider(
                entry,
                config_version=config_version(entry),
                allow=allow,
                calllog=calllog if calllog is not None else JsonlCallLog(settings.calllog_dir),
                api_key=key,
            )
