# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

from __future__ import annotations

import numpy as np

from phala import _core
from phala.core.validation import validate_seed


class SeedManager:
    """Deterministic seed hierarchy spawning independent RNG streams.

    Uses numpy.random.SeedSequence so advancing one stream (e.g., 'env')
    never alters draws from sibling streams (e.g., 'agent', 'policy', 'buffer').
    """

    def __init__(self, seed: int | None = None) -> None:
        validated = validate_seed(seed, "seed")
        self._seed_seq = np.random.SeedSequence(validated)
        self._entropy: int = int(self._seed_seq.entropy)  # type: ignore[arg-type]
        self._streams: dict[str, np.random.Generator] = {}
        self._cpp_streams: dict[str, _core.CppRng] = {}

    @property
    def root_entropy(self) -> int:
        return self._entropy

    def spawn_seed_u64(self, name: str) -> int:
        """Deterministically derive a 64-bit seed word for a named subsystem."""
        if not name:
            raise ValueError("Stream name must be non-empty")
        child_seq = self._derive_sequence(name)
        word = child_seq.generate_state(1, dtype=np.uint64)[0]
        return int(word)

    def stream(self, name: str) -> np.random.Generator:
        """Return (and cache) an independent NumPy PCG64 Generator for `name`."""
        if name not in self._streams:
            child_seq = self._derive_sequence(name)
            self._streams[name] = np.random.Generator(np.random.PCG64(child_seq))
        return self._streams[name]

    def cpp_rng(self, name: str) -> _core.CppRng:
        """Return (and cache) an independent C++ CppRng instance for `name`."""
        if name not in self._cpp_streams:
            seed_u64 = self.spawn_seed_u64(name)
            self._cpp_streams[name] = _core.CppRng(seed_u64)
        return self._cpp_streams[name]

    def child(self, name: str) -> SeedManager:
        """Spawn a nested SeedManager for hierarchical sub-components."""
        return SeedManager(self.spawn_seed_u64(name))

    def _derive_sequence(self, name: str) -> np.random.SeedSequence:
        if not name:
            raise ValueError("Stream name must be non-empty")
        # Encode name deterministically into uint32 words mixed with root entropy
        name_bytes = name.encode("utf-8")
        padded = name_bytes + b"\x00" * ((4 - len(name_bytes) % 4) % 4)
        name_words = np.frombuffer(padded, dtype=np.uint32).tolist()
        root_words = self._seed_seq.generate_state(4, dtype=np.uint32).tolist()
        return np.random.SeedSequence(root_words + name_words)
