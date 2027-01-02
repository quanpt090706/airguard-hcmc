"""Bài trình bày sáu chặng phải khớp file nguồn, code thật và kết quả đang lưu."""

import json
import re
from pathlib import Path

import pandas as pd
import pytest
from airguard import journey as steps
from journey import mock_day
from utils import data

ROOT = Path(__file__).resolve().parents[1]
JOURNEY = ROOT / "app" / "journey"
REBUILD = "Chạy lại: python app/journey/build.py"


def embedded(name: str) -> dict:
    page = (JOURNEY / "journey.html").read_text(encoding="utf-8")
    return json.loads(re.search(rf"^const {name}=(.*);$", page, re.MULTILINE)[1])


def test_page_contains_current_sources():
    page = (JOURNEY / "journey.html").read_text(encoding="utf-8")
    for name in ("player.js", "timeline.js", "scenes.js"):
        assert (JOURNEY / name).read_text(encoding="utf-8") in page, REBUILD
    assert '<body class="embed">' in data.journey_page()


def test_shown_code_still_exists():
    root = JOURNEY.parents[1]
    for snippet in embedded("CODE").values():
        name = snippet["name"]
        assert re.search(rf"\b{re.escape(name)}\b", (root / snippet["path"]).read_text(encoding="utf-8")), REBUILD


@pytest.fixture
def real_files():
    if data.missing_files() or not (ROOT / "data" / "processed" / "hourly_weather.parquet").is_file():
        pytest.skip("Thiếu dữ liệu hoặc model đã tạo")


def test_mock_day_has_every_cleaning_case(real_files):
    with mock_day.served(ROOT):
        raw = steps.raw_day(ROOT, mock_day.STATION, mock_day.ISSUED_AT).reset_index(drop=True)
        clean = steps.cleaned_day(ROOT, mock_day.STATION, mock_day.ISSUED_AT)
    assert list(raw.index[raw.pm25.isna() & raw.no2.isna() & raw.o3.isna()]) == [17]
    assert list(raw.index[raw.fault_pm25]) == [5]
    assert list(raw.index[raw.candidate_pm25 & ~raw.fault_pm25]) == [11]
    assert not raw[["candidate_no2", "candidate_o3"]].any().any()
    assert (clean.pm25[5], clean.pm25[11], clean.pm25[17]) == (raw.pm25[4], raw.pm25[11], raw.pm25[16])


def check_final(shown: dict, final: pd.DataFrame, keys: tuple[str, ...]) -> None:
    for row in final.to_dict("records"):
        for key in keys:
            assert shown[row["pollutant"]][key] == pytest.approx(row[key], abs=1e-4), REBUILD


def forecast(station: int, moment: pd.Timestamp, horizon: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    base, _ = steps.feature_rows(ROOT, station, moment, {})
    guesses = steps.model_guesses(ROOT, station, moment, horizon, base, base, {})
    return base, steps.final_result(ROOT, station, moment, horizon, guesses)


def test_mock_numbers_match_saved_models(real_files):
    shown = embedded("DATA")["day"]
    with mock_day.served(ROOT):
        for horizon in (1, 6, 24):
            base, final = forecast(mock_day.STATION, mock_day.ISSUED_AT, horizon)
            check_final(shown["final"][str(horizon)], final, ("base", "low", "high"))
    assert list(shown["features"]) == pytest.approx(list(base.iloc[0]), abs=1e-4)


def test_real_miss_matches_saved_models(real_files):
    _, final = forecast(3, pd.Timestamp("2021-06-16 08:00"), 6)
    check_final({"o3": embedded("DATA")["miss"]}, final[final.pollutant.eq("o3")], ("base", "low", "high", "y_true"))
