"""The embedder registry: ``config/embedders.toml`` loaded and validated, and a provider per
embedder and placement (design note ``tech/retrieval-v1.md`` section 4.1).

A separate file from ``config/models.toml``: an embedder has an identity that an index must
match (``compat_hash``) and several places it can be reached (``placements``), which a
language model has not. The embedder the app uses is one value of the file, ``[roles]
retrieval``; ``HUGIN_ACTIVE_EMBEDDER`` overrides it for one run. Swapping an embedder is a
change of configuration and a new index: an entry, its vector table (a migration and a line in
``hugin.retrieval.store.VECTOR_TABLES``), the index build, then that one value. Choosing a
placement is a setting (``HUGIN_EMBED_BUILD_PLACEMENT``, ``HUGIN_EMBED_QUERY_PLACEMENT``), and
no code branches on it.
"""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from hugin.calllog import CallLog, JsonlCallLog
from hugin.core.config import Settings
from hugin.core.egress import AllowList
from hugin.core.secrets import EnvSecrets, SecretSource
from hugin.provider.embed_contract import EmbedderEntry, EmbeddingProvider, Placement
from hugin.provider.embeddings import OpenAICompatEmbedder
from hugin.provider.registry import (
    Address,
    RegistryError,
    config_version,
    read_overlay,
    read_toml,
    with_address,
)
from hugin.provider.transport import check_address

# How messages name this registry, beside its path.
WHAT: Final = "embedder registry"


class _Roles(BaseModel):
    """Which registry id the app uses for each role. The only role is ``retrieval``: index
    builds and queries. An unknown key is refused, so a typo fails."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    retrieval: str | None = Field(default=None, min_length=1)


class _RegistryFile(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    embedders: tuple[EmbedderEntry, ...] = Field(min_length=1)
    roles: _Roles | None = None


def _resolve_overlay(path: Path, raw: dict[str, Any]) -> dict[str, Any]:
    """The overlay's raw content as a full registry: the base's embedders, the address of
    every placement replaced. The identity fields are the base's, so the compatibility hash
    is too."""
    base_raw, address = read_overlay(path, raw, WHAT)
    resolved = dict(base_raw)
    resolved["embedders"] = [
        _with_placement_address(embedder, address) for embedder in base_raw.get("embedders", [])
    ]
    return resolved


def _with_placement_address(embedder: object, address: Address) -> object:
    if not isinstance(embedder, dict) or not isinstance(embedder.get("placements"), dict):
        return embedder  # not a full entry: validation names what is wrong
    placements = {
        name: with_address(where, address) for name, where in embedder["placements"].items()
    }
    return {**embedder, "placements": placements}


@dataclass(frozen=True, slots=True)
class EmbedderRegistry:
    path: Path
    entries: Mapping[str, EmbedderEntry]
    # Role name to registry id; empty when the file has no ``[roles]`` (test fixtures do not).
    roles: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))

    @classmethod
    def load(cls, path: Path) -> Self:
        """The registry at ``path``, or the full registry an overlay at ``path`` resolves to;
        ``RegistryError`` when it is missing, not TOML, not valid, or names an embedder
        twice."""
        raw = read_toml(path, WHAT)
        if "base" in raw:
            raw = _resolve_overlay(path, raw)
        try:
            parsed = _RegistryFile.model_validate(raw)
        except ValidationError as exc:
            raise RegistryError(f"{WHAT} {path}: {exc}") from exc
        entries: dict[str, EmbedderEntry] = {}
        for entry in parsed.embedders:
            if entry.id in entries:
                raise RegistryError(f"{WHAT} {path}: id {entry.id!r} appears twice")
            entries[entry.id] = entry
        roles: dict[str, str] = {}
        if parsed.roles is not None and parsed.roles.retrieval is not None:
            roles["retrieval"] = parsed.roles.retrieval
        for role, embedder_id in roles.items():
            if embedder_id not in entries:
                known = ", ".join(sorted(entries))
                raise RegistryError(
                    f"{WHAT} {path}: [roles] {role} names {embedder_id!r}, "
                    f"which is not an entry (known: {known})"
                )
        return cls(path, MappingProxyType(entries), MappingProxyType(roles))

    def entry(self, embedder_id: str) -> EmbedderEntry:
        try:
            return self.entries[embedder_id]
        except KeyError:
            known = ", ".join(sorted(self.entries))
            raise RegistryError(
                f"embedder {embedder_id!r} is not in {self.path} (known: {known})"
            ) from None

    def role(self, name: str) -> str:
        """The registry id the file sets for the role ``name``."""
        try:
            return self.roles[name]
        except KeyError:
            raise RegistryError(f"{WHAT} {self.path}: [roles] {name} is not set") from None


def resolve_embedder_id(
    settings: Settings, registry: EmbedderRegistry, embedder_id: str | None = None
) -> tuple[str, str]:
    """The embedder's registry id and where it came from: ``embedder_id`` (source
    ``argument``), then ``HUGIN_ACTIVE_EMBEDDER``, then ``[roles] retrieval`` of the registry.
    The one place that decides."""
    if embedder_id:
        return embedder_id, "argument"
    if settings.active_embedder:
        return settings.active_embedder, "HUGIN_ACTIVE_EMBEDDER"
    if "retrieval" in registry.roles:
        return registry.roles["retrieval"], "roles.retrieval"
    raise RegistryError(
        f"no embedder: set [roles] retrieval in {registry.path}, or set HUGIN_ACTIVE_EMBEDDER"
    )


def embedder_in_use(settings: Settings) -> EmbedderEntry:
    """The entry of the embedder the app uses (``resolve_embedder_id``) in the settings'
    registry. ``RegistryError`` when the registry is invalid, sets no embedder, or does not
    hold the one an override names."""
    registry = EmbedderRegistry.load(settings.embedder_registry_path)
    return registry.entry(resolve_embedder_id(settings, registry)[0])


def compat_hash(entry: EmbedderEntry) -> str:
    """SHA-256 of the canonical JSON of the entry's identity (``EmbedderEntry.IDENTITY_FIELDS``).

    Equal for every placement of the entry and whatever its query prefix; changed by
    anything that changes the vectors of a passage: the model file, the pooling, the
    dimensions, the passage prefix, the input cap. The retrieval store refuses a query
    vector whose hash is not the index's.
    """
    return _sha256_json(entry.identity())


def open_embedder(
    settings: Settings,
    *,
    placement: Placement,
    embedder_id: str | None = None,
    secrets: SecretSource | None = None,
    calllog: CallLog | None = None,
) -> EmbeddingProvider:
    """A provider for ``embedder_id`` (by default the embedder in use, ``resolve_embedder_id``)
    at ``placement``.

    Pass ``settings.embed_build_placement`` for an index build and
    ``settings.embed_query_placement`` for queries. The placement's ``key_ref`` is looked up
    in ``secrets``, by default ``EnvSecrets`` (the environment, then ``app/backend/.env``),
    only after its address has passed the allow-list. Every call is written to ``calllog``,
    by default ``JsonlCallLog`` in ``HUGIN_CALLLOG_DIR``. Raises ``RegistryError`` for an
    unknown id or a placement the entry does not list, and ``EgressBlocked`` if the
    placement's address is not on the allow-list.
    """
    registry = EmbedderRegistry.load(settings.embedder_registry_path)
    entry = registry.entry(resolve_embedder_id(settings, registry, embedder_id)[0])
    where = entry.placements.get(placement)
    if where is None:
        listed = ", ".join(sorted(entry.placements))
        raise RegistryError(f"embedder {entry.id} has no placement {placement} (listed: {listed})")
    allow = AllowList.parse(settings.egress_allow)
    # Before the key is fetched: no secret for a server this process may not reach.
    check_address(where, allow, name=f"{entry.id} ({placement})")
    source = secrets if secrets is not None else EnvSecrets()
    key = source.get(where.key_ref) if where.key_ref else None
    match entry.adapter:
        case "openai_compat_embeddings":
            return OpenAICompatEmbedder(
                entry,
                placement,
                compat_hash=compat_hash(entry),
                config_version=config_version(entry),
                allow=allow,
                calllog=calllog if calllog is not None else JsonlCallLog(settings.calllog_dir),
                api_key=key,
            )


def _sha256_json(value: Mapping[str, object]) -> str:
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode()).hexdigest()
