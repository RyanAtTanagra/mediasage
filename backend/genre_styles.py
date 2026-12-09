"""Plex styles (subgenres) in the AI's filter suggestions.

The filter analysis sees the most common styles under each genre it can pick, and the styles it picks become
StyleFilters on the picked genres they belong to. Unstyled tracks stay in, so a pick only narrows a genre's
styled part. The list is trimmed so a local model's small context window isn't spent on it.
"""

from collections import Counter
from typing import Any

from backend import library_cache
from backend.config import get_config
from backend.models import StyleFilter

MIN_TRACKS = 10  # Styles on fewer tracks aren't offered to the AI (they stay selectable in the UI)
PER_GENRE = 20
PER_GENRE_LOCAL = 8  # Ollama and custom providers

PROMPT_RULE = (
    "- styles: Array of style names (subgenres) from the available styles, only when the request is narrower "
    "than a whole genre (e.g. \"post-rock\" -> [\"Post-Rock\"]). A style narrows the genre it is listed under; "
    "pick that genre too. Leave empty for broad requests."
)


def catalog() -> dict[str, dict[str, Any]]:
    """Styles by genre tag from the cache (see library_cache.get_genre_styles); empty without a cache."""
    return library_cache.get_genre_styles() if library_cache.has_cached_tracks() else {}


def choices(styles: dict[str, dict[str, Any]], genre_names: list[str], groups: list[dict] | None = None) -> list[str]:
    """Prompt lines "Genre: Style (count), ..." for the genres (or genre group names) the AI can pick from."""
    local = get_config().llm.provider in ("ollama", "custom")
    limit = PER_GENRE_LOCAL if local else PER_GENRE
    members = {group["name"]: group["genres"] for group in groups or []}
    lines = []
    for name in genre_names:
        counts: Counter = Counter()
        for tag in members.get(name, [name]):
            for style in styles.get(tag, {}).get("styles", []):
                counts[style["name"]] += style["count"]
        top = [f"{style} ({count})" for style, count in counts.most_common() if count >= MIN_TRACKS][:limit]
        if top:
            lines.append(f"{name}: {', '.join(top)}")
    return lines


def pick(styles: dict[str, dict[str, Any]], style_names: Any, genres: list[str]) -> dict[str, StyleFilter]:
    """StyleFilters for the picked genre tags that have any of the AI's style picks (matched case-insensitively)."""
    if not isinstance(style_names, list):
        return {}
    wanted = {name.lower() for name in style_names if isinstance(name, str)}
    picked = {}
    for genre in genres:
        names = [s["name"] for s in styles.get(genre, {}).get("styles", []) if s["name"].lower() in wanted]
        if names:
            picked[genre] = StyleFilter(styles=names)
    return picked
