"""Task-local memoization with deterministic LRU and accounted byte limits."""

from __future__ import annotations

from collections import Counter, OrderedDict
from collections.abc import Hashable
from dataclasses import dataclass, fields, is_dataclass
import sys
from typing import TYPE_CHECKING, TypeAlias, cast

import numpy as np

from axiom.data.models import Grid

if TYPE_CHECKING:
    from axiom.perception.models import Component, Connectivity, Grouping, Scene
    from axiom.perception.shapes import ShapeKind, ShapeSignature

GridKey: TypeAlias = tuple[tuple[int, ...], str, bytes]


def grid_key(grid: Grid) -> GridKey:
    return grid.shape, grid.dtype.str, grid.tobytes()


def _accounted_size(value: object) -> int:
    if isinstance(value, np.ndarray):
        # Views can retain a larger buffer than the cells they expose.
        base = value
        while isinstance(base.base, np.ndarray):
            base = base.base
        return sys.getsizeof(value) + (0 if value is base else sys.getsizeof(base)) + (
            0 if base.flags.owndata else max(base.nbytes, sys.getsizeof(base.base))
        )
    size = sys.getsizeof(value)
    if isinstance(value, tuple):
        return size + sum(_accounted_size(item) for item in value)
    if is_dataclass(value) and not isinstance(value, type):
        return size + sum(_accounted_size(getattr(value, item.name)) for item in fields(value))
    return size


@dataclass(frozen=True, slots=True)
class CacheReport:
    hits: dict[str, int]
    misses: dict[str, int]
    evictions: int
    uncached: int
    peak_entries: int
    peak_bytes: int


class TaskCache:
    """Memoize successful pure results for the lifetime of one search."""

    def __init__(self, max_entries: int, max_bytes: int) -> None:
        if any(type(value) is not int or value < 0 for value in (max_entries, max_bytes)):
            raise ValueError("cache limits must be nonnegative integers")
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self._entries: OrderedDict[tuple[str, Hashable], tuple[object, int]] = OrderedDict()
        self._hits: Counter[str] = Counter()
        self._misses: Counter[str] = Counter()
        self._bytes = self._peak_bytes = self._peak_entries = self._evictions = self._uncached = 0

    def get(self, category: str, key: Hashable) -> object | None:
        address = (category, key)
        entry = self._entries.get(address)
        if entry is None:
            self._misses[category] += 1
            return None
        self._entries.move_to_end(address)
        self._hits[category] += 1
        return entry[0]

    def put(self, category: str, key: Hashable, value: object) -> None:
        address = (category, key)
        if isinstance(value, np.ndarray):
            # A private immutable backing buffer prevents a caller from making the entry writeable.
            value = np.frombuffer(value.tobytes(), dtype=value.dtype).reshape(value.shape)
        size = _accounted_size(address) + _accounted_size(value) + sys.getsizeof((value, 0))
        if self.max_entries == 0 or size > self.max_bytes:
            self._uncached += 1
            return
        previous = self._entries.pop(address, None)
        if previous is not None:
            self._bytes -= previous[1]
        while self._entries and (
            len(self._entries) == self.max_entries or self._bytes + size > self.max_bytes
        ):
            _, (_, removed_size) = self._entries.popitem(last=False)
            self._bytes -= removed_size
            self._evictions += 1
        self._entries[address] = (value, size)
        self._bytes += size
        self._peak_entries = max(self._peak_entries, len(self._entries))
        self._peak_bytes = max(self._peak_bytes, self._bytes)

    def report(self) -> CacheReport:
        return CacheReport(
            dict(self._hits), dict(self._misses), self._evictions, self._uncached,
            self._peak_entries, self._peak_bytes,
        )

    def scene(self, grid: Grid, *, background: int, connectivity: Connectivity, grouping: Grouping) -> Scene:
        from axiom.perception.components import extract_scene

        key = scene_key(grid, background, connectivity, grouping)
        cached = self.get("scene", key)
        if cached is not None:
            return cast("Scene", cached)
        scene = extract_scene(grid, background=background, connectivity=connectivity, grouping=grouping)
        self.put("scene", key, scene)
        return scene

    def shape_kind(self, component: Component) -> ShapeKind:
        from axiom.perception.shapes import classify_shape

        key = component.mask.shape, component.mask.tobytes()
        cached = self.get("shape_kind", key)
        if cached is not None:
            return cast("ShapeKind", cached)
        kind = classify_shape(component)
        self.put("shape_kind", key, kind)
        return kind

    def shape_signature(self, component: Component) -> ShapeSignature:
        from axiom.perception.shapes import shape_signature

        key = component.mask.shape, component.mask.tobytes()
        cached = self.get("shape_signature", key)
        if cached is not None:
            return cast("ShapeSignature", cached)
        signature = shape_signature(component)
        self.put("shape_signature", key, signature)
        return signature


def scene_key(grid: Grid, background: int, connectivity: int, grouping: str) -> Hashable:
    return grid_key(grid), background, connectivity, grouping
