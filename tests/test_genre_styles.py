"""Tests for Plex styles (subgenres) under genres (#45)."""

import json
from unittest.mock import MagicMock, patch
from xml.etree import ElementTree

import pytest
from fastapi.testclient import TestClient

from backend import genre_styles, library_cache
from backend.models import StyleFilter


@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    monkeypatch.setattr(library_cache, "DB_PATH", tmp_path / "cache.db")
    monkeypatch.setattr(library_cache, "DATA_DIR", tmp_path)
    monkeypatch.setattr(library_cache, "_schema_initialized", False)
    monkeypatch.setattr(library_cache, "_cache_from_previous_server", False)


def add_tracks(*tracks: tuple[list[str], list[str]]) -> None:
    """Replace the cached tracks with one track (on its own album) per (genres, styles)."""
    conn = library_cache.ensure_db_initialized()
    conn.execute("DELETE FROM tracks")
    conn.executemany(
        "INSERT INTO tracks (rating_key, title, artist, album, genres, styles, is_live, parent_rating_key) "
        "VALUES (?, 'Song', 'Artist', ?, ?, ?, 0, ?)",
        [(str(i), f"Album {i}", json.dumps(g), json.dumps(s), f"a{i}") for i, (g, s) in enumerate(tracks)],
    )
    conn.execute("UPDATE sync_state SET track_count = ?", (len(tracks),))
    conn.commit()
    conn.close()


def library() -> None:
    add_tracks(
        (["Pop/Rock"], ["Post-Rock", "Indie Rock"]),  # 0
        (["Pop/Rock"], ["Indie Rock"]),               # 1
        (["Pop/Rock"], []),                           # 2: no style
        (["Pop/Rock", "Electronic"], ["Trip-Hop"]),   # 3
        (["Electronic"], ["Techno"]),                 # 4
        (["Jazz"], []),                               # 5
    )


def keys(**filters) -> set[str]:
    return {t["rating_key"] for t in library_cache.get_tracks_by_filters(**filters)}


class TestStyleFilter:
    def test_without_styles_genres_match_whole(self):
        library()
        assert keys(genres=["Pop/Rock"]) == {"0", "1", "2", "3"}

    def test_styles_narrow_their_genre_and_keep_unstyled_by_default(self):
        library()
        styles = {"Pop/Rock": StyleFilter(styles=["Post-Rock"])}
        assert keys(genres=["Pop/Rock"], styles=styles) == {"0", "2"}

    def test_unstyled_can_be_left_out(self):
        library()
        styles = {"Pop/Rock": {"styles": ["indie rock"], "include_unstyled": False}}
        assert keys(genres=["Pop/Rock"], styles=styles) == {"0", "1"}

    def test_no_style_alone_keeps_only_unstyled(self):
        library()
        styles = {"Pop/Rock": {"styles": [], "include_unstyled": True}}
        assert keys(genres=["Pop/Rock"], styles=styles) == {"2"}

    def test_an_empty_rule_narrows_nothing(self):
        library()
        styles = {"Pop/Rock": {"styles": [], "include_unstyled": False}}
        assert keys(genres=["Pop/Rock"], styles=styles) == {"0", "1", "2", "3"}

    def test_other_selected_genres_still_match_whole(self):
        """A track narrowed out of one genre still comes in through another selected genre."""
        library()
        styles = {"Pop/Rock": {"styles": ["Post-Rock"], "include_unstyled": False}}
        assert keys(genres=["Pop/Rock", "Electronic"], styles=styles) == {"0", "3", "4"}

    def test_styles_of_unselected_genres_are_ignored(self):
        library()
        styles = {"Jazz": {"styles": ["Bebop"], "include_unstyled": False}}
        assert keys(genres=["Electronic"], styles=styles) == {"3", "4"}

    def test_count_and_albums(self):
        library()
        styles = {"Pop/Rock": {"styles": ["Indie Rock"], "include_unstyled": False}}
        assert library_cache.count_tracks_by_filters(genres=["Pop/Rock"], styles=styles) == 2
        albums = library_cache.get_album_candidates(genres=["Pop/Rock"], styles=styles)
        assert {a["parent_rating_key"] for a in albums} == {"a0", "a1"}


class TestGenreStyles:
    def test_styles_by_genre(self):
        library()
        styles = library_cache.get_genre_styles()
        assert set(styles) == {"Pop/Rock", "Electronic"}  # Jazz has no styled tracks
        assert styles["Pop/Rock"] == {
            "styles": [
                {"name": "Indie Rock", "count": 2},
                {"name": "Post-Rock", "count": 1},
                {"name": "Trip-Hop", "count": 1},
            ],
            "unstyled": 1,
        }
        assert styles["Electronic"]["unstyled"] == 0

    def test_endpoint(self):
        from backend.main import app

        library()
        data = TestClient(app).get("/api/library/styles").json()["genres"]
        assert data["Electronic"]["styles"] == [{"name": "Techno", "count": 1}, {"name": "Trip-Hop", "count": 1}]

    def test_filter_preview(self):
        from backend.main import app

        library()
        body = {"genres": ["Pop/Rock"], "decades": [], "exclude_live": False,
                "styles": {"Pop/Rock": {"styles": ["Post-Rock"]}}}
        assert TestClient(app).post("/api/filter/preview", json=body).json()["matching_tracks"] == 2


class TestSync:
    def test_plex_rows_store_album_styles(self):
        track = type("Track", (), {})()
        track.ratingKey, track.title, track.parentTitle = "1", "Song", "Album"
        track.grandparentTitle, track.grandparentRatingKey, track.parentRatingKey = "Artist", "50", "100"
        track.duration, track.userRating, track.viewCount, track.lastViewedAt = 1, None, 0, None
        track.genres = []
        albums = {"100": {"genres": ["Pop/Rock"], "styles": ["Post-Rock", "post-rock", "Shoegaze"], "year": 1990}}
        row = library_cache._plex_track_row(albums, {}, track)
        assert json.loads(row[-1]) == ["Post-Rock", "Shoegaze"]

    def test_fetch_metadata_reads_styles(self):
        from backend.plex_client import PlexClient

        xml = ElementTree.fromstring(
            '<MediaContainer><Directory ratingKey="100" year="1997">'
            '<Genre tag="Pop/Rock"/><Style tag="Post-Rock"/><Style tag="Slowcore"/>'
            "</Directory></MediaContainer>"
        )
        client = PlexClient.__new__(PlexClient)
        client._server = MagicMock()
        client._server.query.return_value = xml
        assert client.fetch_metadata(["100"]) == {
            "100": {"year": 1997, "genres": ["Pop/Rock"], "styles": ["Post-Rock", "Slowcore"]}
        }


class TestAISuggestions:
    STYLES = {
        "Pop/Rock": {"styles": [{"name": f"Style {i}", "count": 100 - i} for i in range(30)]
                     + [{"name": "Tiny", "count": 3}], "unstyled": 5},
        "Rock": {"styles": [{"name": "Style 0", "count": 50}], "unstyled": 0},
    }

    def _provider(self, name):
        config = MagicMock()
        config.llm.provider = name
        return patch("backend.genre_styles.get_config", return_value=config)

    def test_choices_are_trimmed_and_skip_small_styles(self):
        with self._provider("anthropic"):
            (line,) = genre_styles.choices(self.STYLES, ["Pop/Rock", "Jazz"])
        assert line.startswith("Pop/Rock: Style 0 (100), Style 1 (99)")
        assert line.count("(") == genre_styles.PER_GENRE and "Tiny" not in line
        with self._provider("ollama"):
            (line,) = genre_styles.choices(self.STYLES, ["Pop/Rock"])
        assert line.count("(") == genre_styles.PER_GENRE_LOCAL

    def test_choices_for_genre_groups_add_up_members(self):
        groups = [{"name": "Rock", "genres": ["Pop/Rock", "Rock"]}]
        with self._provider("anthropic"):
            (line,) = genre_styles.choices(self.STYLES, ["Rock"], groups)
        assert line.startswith("Rock: Style 0 (150)")

    def test_pick_maps_styles_to_the_picked_genres(self):
        picked = genre_styles.pick(self.STYLES, ["style 1", "Nope", 3], ["Pop/Rock", "Rock"])
        assert picked == {"Pop/Rock": StyleFilter(styles=["Style 1"], include_unstyled=True)}
        assert genre_styles.pick(self.STYLES, "Style 1", ["Pop/Rock"]) == {}

    def test_prompt_analysis_suggests_styles(self, monkeypatch):
        from backend.analyzer import analyze_prompt
        from backend.llm_client import LLMResponse

        library()
        reply = {"genres": ["Pop/Rock"], "decades": [], "styles": ["Post-Rock"]}
        llm = MagicMock()
        llm.analyze.return_value = LLMResponse(content=json.dumps(reply), input_tokens=1, output_tokens=1, model="m")
        llm.parse_json_response.return_value = reply
        monkeypatch.setattr("backend.analyzer.genre_groups.is_active", lambda: False)
        with self._provider("anthropic"), patch("backend.analyzer.get_llm_client", return_value=llm), \
                patch("backend.analyzer.get_current_media_client", return_value=MagicMock()), \
                patch.object(genre_styles, "MIN_TRACKS", 1):
            result = analyze_prompt("slow cinematic post-rock")

        prompt, system = llm.analyze.call_args.args
        assert "Pop/Rock: Indie Rock (2), Post-Rock (1), Trip-Hop (1)" in prompt
        assert "- styles:" in system
        assert result.suggested_styles == {"Pop/Rock": StyleFilter(styles=["Post-Rock"])}

    def test_no_styles_no_style_prompt(self, monkeypatch):
        from backend.analyzer import analyze_prompt
        from backend.llm_client import LLMResponse

        add_tracks((["Jazz"], []))
        reply = {"genres": ["Jazz"], "decades": []}
        llm = MagicMock()
        llm.analyze.return_value = LLMResponse(content=json.dumps(reply), input_tokens=1, output_tokens=1, model="m")
        llm.parse_json_response.return_value = reply
        monkeypatch.setattr("backend.analyzer.genre_groups.is_active", lambda: False)
        with patch("backend.analyzer.get_llm_client", return_value=llm), \
                patch("backend.analyzer.get_current_media_client", return_value=MagicMock()):
            result = analyze_prompt("jazz")

        prompt, system = llm.analyze.call_args.args
        assert "styles" not in prompt.lower() and "styles" not in system and "{styles_rule}" not in system
        assert result.suggested_styles == {}


class TestAlbumRecommendations:
    def _llm(self, reply):
        from backend.llm_client import LLMResponse

        llm = MagicMock()
        llm.generate.return_value = LLMResponse(content="{}", input_tokens=1, output_tokens=1, model="m")
        llm.parse_json_response.return_value = reply
        return llm

    def test_filter_analysis_offers_and_returns_styles(self):
        from backend.recommender import RecommendationPipeline

        llm = self._llm({"genres": ["Pop/Rock"], "decades": [], "styles": ["Post-Rock"]})
        result = RecommendationPipeline(config=MagicMock(), llm_client=llm).analyze_prompt_filters(
            "post-rock", ["Pop/Rock"], ["1990s"], ["Pop/Rock: Post-Rock (10)"]
        )
        prompt, system = llm.generate.call_args.args
        assert "Pop/Rock: Post-Rock (10)" in prompt and '"styles"' in system
        assert result["styles"] == ["Post-Rock"]

    def test_filter_analysis_without_styles(self):
        from backend.recommender import RecommendationPipeline

        llm = self._llm({"genres": ["Jazz"], "decades": [], "styles": ["Bebop"]})
        result = RecommendationPipeline(config=MagicMock(), llm_client=llm).analyze_prompt_filters(
            "jazz", ["Jazz"], ["1990s"]
        )
        prompt, system = llm.generate.call_args.args
        assert "styles" not in prompt.lower() and "styles" not in system
        assert result["styles"] == []

    def test_endpoint_maps_styles_to_genres(self, monkeypatch):
        from backend.main import app

        library()
        pipeline = MagicMock()
        pipeline.analyze_prompt_filters.return_value = {
            "genres": ["Pop/Rock", "Electronic"], "decades": [], "styles": ["Techno", "Post-Rock"],
            "reasoning": "", "token_count": 1, "estimated_cost": 0.0,
        }
        monkeypatch.setattr("backend.main.genre_groups.is_active", lambda: False)
        with patch("backend.main._get_pipeline", return_value=pipeline), \
                patch.object(genre_styles, "MIN_TRACKS", 1):
            data = TestClient(app).post("/api/recommend/analyze-prompt", json={
                "prompt": "p", "genres": ["Pop/Rock", "Electronic", "Jazz"], "decades": [],
            }).json()
        assert data["styles"] == {
            "Pop/Rock": {"styles": ["Post-Rock"], "include_unstyled": True},
            "Electronic": {"styles": ["Techno"], "include_unstyled": True},
        }
        assert pipeline.analyze_prompt_filters.call_args.args[3][0].startswith("Pop/Rock: ")
