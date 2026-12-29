"""Unified persistent GDN-slot & KV-row arena with LRU prefix caching and lazy on-demand eviction.

A single physical persistent region (Engine.state, Engine.conv_state, Engine.kv) backs:
  * PrefixCache entries (both one-pass ROOT evidence and AutoThink THINK_ROOT evidence);
  * Active AutoThink DecodePool sequences (leased dynamically via lease() / release_lease());
  * Long-context (> max_tokens) chunked-prefill ping-pong state slots and KV rows (leased only for the duration of
    Engine.run_chunked()).

When no thoughts or >max_tokens chunked prefills are running, 100% of persistent slots and KV rows serve as PrefixCache.
When a ThinkJob or chunked prefill needs slots or a contiguous KV run, lease() claims free space first and lazily evicts
only the minimum unpinned LRU cache entries inside a viable immovable-lease span (falling back to soft-pinned cache
entries only if required to prevent hard execution failure).
"""
from __future__ import annotations

import dataclasses
import threading


@dataclasses.dataclass
class Entry:
    key: bytes            # evidence key (ROOT: int32 bytes [+ image digests]; THINK_ROOT: b"\x01" + ...)
    slot: int             # state / conv arena slot
    kv_start: int         # first KV-arena row of the evidence's keys and values
    length: int           # evidence tokens
    last_used: int = 0
    hits: int = 0


class PrefixCache:
    def __init__(self, slots, kv_start, kv_rows, min_tokens=64, max_pins=None):
        """slots: persistent arena slots managed by this pool; kv_start, kv_rows: persistent KV-arena rows;
        min_tokens: shorter evidence is recomputed; max_pins: soft-pin budget for active AutoThink evidence."""
        self.lock = threading.RLock()
        self.free = list(slots)[::-1]
        self.capacity = len(self.free)
        self.kv_start, self.kv_rows, self.min_tokens = kv_start, kv_rows, min_tokens
        self.max_pins = self.capacity if max_pins is None else max(0, max_pins)
        self.entries: dict[bytes, Entry] = {}
        self.leases: dict[int, tuple[int, tuple[int, ...]]] = {}   # kv_start -> (length, slots_tuple)
        self.leased_slots = 0
        self.pin_counts: dict[bytes, int] = {}
        self.clock = 0
        self.stats = {"hits": 0, "misses": 0, "inserts": 0, "evictions": 0, "not_cached": 0, "batch_shared": 0,
                      "hit_tokens": 0, "lease_evictions": 0}

    def __len__(self):
        with self.lock:
            return len(self.entries)

    def has(self, key: bytes) -> bool:
        with self.lock:
            return key in self.entries

    def pin(self, key: bytes | None) -> bool:
        """Protect an evidence key across AutoThink Pass 2 -> Pass 3 (up to max_pins distinct keys)."""
        if key is None:
            return False
        with self.lock:
            if key not in self.pin_counts and len(self.pin_counts) >= self.max_pins:
                return False
            self.pin_counts[key] = self.pin_counts.get(key, 0) + 1
            e = self.entries.get(key)
            if e is not None:
                self.clock += 1
                e.last_used = self.clock
            return True

    def unpin(self, key: bytes | None):
        if key is None:
            return
        with self.lock:
            c = self.pin_counts.get(key, 0)
            if c <= 1:
                self.pin_counts.pop(key, None)
            else:
                self.pin_counts[key] = c - 1

    def lookup(self, tokens, count=True, key=None):
        """The entry for exactly these evidence tokens (np.int32; key: their key when not their bytes), or None;
        marks it used."""
        with self.lock:
            e = self.entries.get(tokens.tobytes() if key is None else key)
            if e is not None:
                self.clock += 1
                e.last_used = self.clock
                if count:
                    self.count_hit(e)
            return e

    def count_hit(self, e):
        """A request served from entry e."""
        with self.lock:
            e.hits += 1
            self.stats["hits"] += 1
            self.stats["hit_tokens"] += e.length

    def insert(self, tokens, pinned, key=None):
        """A new entry for these evidence tokens (a slot and a KV range; key: as lookup's), evicting least recently
        used entries that are neither in `pinned` (keys the batch being planned uses) nor soft-pinned; None when full."""
        with self.lock:
            n = len(tokens)
            self.stats["misses"] += 1
            if n > self.kv_rows or not self.capacity:
                self.stats["not_cached"] += 1
                return None
            spans = self._lease_spans(n)
            if not spans:
                self.stats["not_cached"] += 1
                return None
            while True:
                start = self._gap(n) if self.free else None
                if start is not None:
                    break
                victims = [e for e in self.entries.values()
                           if e.key not in pinned and self.pin_counts.get(e.key, 0) == 0]
                if self.free:
                    victims = [e for e in victims if any(lo <= e.kv_start < hi for lo, hi in spans)]
                if not victims:
                    self.stats["not_cached"] += 1
                    return None
                self._evict(min(victims, key=lambda e: e.last_used))
            self.clock += 1
            e = Entry(tokens.tobytes() if key is None else key, self.free.pop(), start, n, self.clock)
            self.entries[e.key] = e
            self.stats["inserts"] += 1
            return e

    def lease(self, n_rows: int, n_slots: int = 1):
        """Hard execution allocation (DecodePool thought sequence or run_chunked >max_tokens buffer): returns
        (tuple_of_slots, kv_start) or None if immovable active leases leave insufficient slots or contiguous KV rows.
        Lazily evicts unpinned LRU cache entries first, falling back to soft-pinned cache entries only as a last resort."""
        with self.lock:
            if n_rows <= 0 or n_rows > self.kv_rows or n_slots <= 0:
                return None
            if len(self.free) + len(self.entries) < n_slots:
                return None
            spans = self._lease_spans(n_rows)
            if not spans:
                return None
            while True:
                need_slots = len(self.free) < n_slots
                start = None if need_slots else self._gap(n_rows)
                if not need_slots and start is not None:
                    break
                unpinned = [e for e in self.entries.values() if self.pin_counts.get(e.key, 0) == 0]
                candidates = unpinned if need_slots else [
                    e for e in unpinned if any(lo <= e.kv_start < hi for lo, hi in spans)
                ]
                if not candidates:
                    all_e = list(self.entries.values())
                    candidates = all_e if need_slots else [
                        e for e in all_e if any(lo <= e.kv_start < hi for lo, hi in spans)
                    ]
                if not candidates:
                    return None
                self._evict(min(candidates, key=lambda e: e.last_used))
                self.stats["lease_evictions"] += 1
            slots = tuple(self.free.pop() for _ in range(n_slots))
            self.leases[start] = (n_rows, slots)
            self.leased_slots += n_slots
            return slots, start

    def release_lease(self, slots, kv_start: int):
        with self.lock:
            info = self.leases.pop(kv_start, None)
            if info is not None:
                _, held = info
                self.free.extend(held)
                self.leased_slots -= len(held)
            elif slots:
                self.free.extend(slots)
                self.leased_slots = max(0, self.leased_slots - len(slots))

    def grow_lease(self, kv_start: int, new_len: int):
        """Elastic lease expansion: try zero-copy in-place rightward expansion first (evicting overlapping cache
        entries); if another active lease blocks rightward growth, relocate to a new non-overlapping span while
        keeping kv_start reserved until release_kv_only(kv_start) is called after D2D KV copy.
        Returns (new_kv_start, relocated) or None."""
        with self.lock:
            info = self.leases.get(kv_start)
            if info is None or new_len <= 0 or new_len > self.kv_rows:
                return None
            old_len, held = info
            if new_len <= old_len:
                return kv_start, False
            # Fast path: in-place rightward expansion
            end_new = kv_start + new_len
            end_old = kv_start + old_len
            if end_new <= self.kv_start + self.kv_rows:
                blocked = any(
                    ls != kv_start and ls < end_new and ls + ll > end_old
                    for ls, (ll, _) in self.leases.items()
                )
                if not blocked:
                    for e in list(self.entries.values()):
                        if e.kv_start < end_new and e.kv_start + e.length > end_old:
                            self._evict(e)
                            self.stats["lease_evictions"] += 1
                    self.leases[kv_start] = (new_len, held)
                    return kv_start, False
            # Fallback: relocate to a fresh non-overlapping span
            spans = self._lease_spans(new_len)
            if not spans:
                return None
            while True:
                new_start = self._gap(new_len)
                if new_start is not None:
                    break
                unpinned = [e for e in self.entries.values() if self.pin_counts.get(e.key, 0) == 0]
                candidates = [e for e in unpinned if any(lo <= e.kv_start < hi for lo, hi in spans)]
                if not candidates:
                    candidates = [e for e in self.entries.values() if any(lo <= e.kv_start < hi for lo, hi in spans)]
                if not candidates:
                    return None
                self._evict(min(candidates, key=lambda e: e.last_used))
                self.stats["lease_evictions"] += 1
            self.leases[new_start] = (new_len, held)
            self.leases[kv_start] = (old_len, ())
            return new_start, True

    def release_kv_only(self, kv_start: int):
        """Release the old KV reservation after a relocated lease's D2D copy has been queued on stream."""
        with self.lock:
            self.leases.pop(kv_start, None)

    def no_room(self):
        """A miss that is not cached because its batch already writes as many new entries as it can; -> None."""
        with self.lock:
            self.stats["misses"] += 1
            self.stats["not_cached"] += 1
            return None

    def discard(self, entries):
        """Drop entries whose forward pass did not run (an error while preparing or launching it)."""
        with self.lock:
            for e in entries:
                if self.entries.get(e.key) is e:
                    self._evict(e, count=False)

    def clear(self):
        """Drop every cache entry (counted as neither evictions nor misses; active leases remain untouched)."""
        with self.lock:
            self.discard(list(self.entries.values()))

    def summary(self):
        with self.lock:
            used = sum(e.length for e in self.entries.values())
            leased_kv = sum(ln for ln, _ in self.leases.values())
            return dict(self.stats, entries=len(self.entries), slots=self.capacity,
                        free_slots=len(self.free), leased_slots=self.leased_slots,
                        pinned_keys=len(self.pin_counts),
                        kv_rows_used=used, kv_rows_leased=leased_kv,
                        kv_rows=self.kv_rows, min_tokens=self.min_tokens)

    def _lease_spans(self, min_len: int) -> list[tuple[int, int]]:
        spans = []
        pos = self.kv_start
        end = self.kv_start + self.kv_rows
        for l_start in sorted(self.leases):
            l_len, _ = self.leases[l_start]
            if l_start - pos >= min_len:
                spans.append((pos, l_start))
            pos = max(pos, l_start + l_len)
        if end - pos >= min_len:
            spans.append((pos, end))
        return spans

    def _gap(self, n: int):
        blocks = [(e.kv_start, e.length) for e in self.entries.values()]
        if self.leases:
            blocks.extend((s, ln) for s, (ln, _) in self.leases.items())
        blocks.sort()
        pos = self.kv_start
        for b_start, b_len in blocks:
            if b_start - pos >= n:
                return pos
            pos = max(pos, b_start + b_len)
        return pos if self.kv_start + self.kv_rows - pos >= n else None

    def _evict(self, e, count=True):
        del self.entries[e.key]
        self.free.append(e.slot)
        if count:
            self.stats["evictions"] += 1
