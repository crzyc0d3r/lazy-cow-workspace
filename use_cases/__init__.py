"""Practical operational use cases built on ``lazy_cow_workspace``."""

from __future__ import annotations

from typing import Any

from . import (
    optimistic_fleet_merger,
    speculative_patch_tournament,
    staged_migration_rollback,
)

USE_CASE_MODULES = (
    speculative_patch_tournament,
    staged_migration_rollback,
    optimistic_fleet_merger,
)

USE_CASE_REGISTRY = {mod.SLUG: mod for mod in USE_CASE_MODULES}


def list_use_cases() -> list[dict[str, str]]:
    """Return metadata records for all registered practical use cases."""
    return [
        {
            "slug": mod.SLUG,
            "title": mod.TITLE,
            "summary": mod.SUMMARY,
            "module": f"use_cases/{mod.SLUG}.py",
        }
        for mod in USE_CASE_MODULES
    ]


def run_all_use_cases(*, seed: int = 42, only: str | None = None) -> dict[str, Any]:
    """Execute all (or one selected) practical use cases deterministically offline."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(f"seed must be int (not bool), got {type(seed).__name__}")
    if only is not None:
        if not isinstance(only, str) or only not in USE_CASE_REGISTRY:
            valid = ", ".join(sorted(USE_CASE_REGISTRY))
            raise ValueError(f"Unknown use case slug {only!r}; expected one of: {valid}")
        modules = (USE_CASE_REGISTRY[only],)
    else:
        modules = USE_CASE_MODULES

    entries = [mod.run_use_case(seed=seed) for mod in modules]
    return {"use_cases": entries}


__all__ = [
    "USE_CASE_MODULES",
    "USE_CASE_REGISTRY",
    "list_use_cases",
    "optimistic_fleet_merger",
    "run_all_use_cases",
    "speculative_patch_tournament",
    "staged_migration_rollback",
]
