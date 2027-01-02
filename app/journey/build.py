"""Dựng ``journey.html`` cho trang Thử tay: gom số thật và code thật vào một file HTML.

Chạy lại từ thư mục gốc sau khi huấn luyện lại model hoặc sửa các file trong ``app/journey``:
``python app/journey/build.py``. Cần đủ dữ liệu, model và report đã tạo. Code hiển thị được cắt từ ``origin/main``.
Kết quả cũng mở trực tiếp được bằng trình duyệt.
"""

import ast
import html
import io
import json
import keyword
import re
import subprocess
import tokenize
from pathlib import Path

import numpy as np
import pandas as pd
from airguard import journey as J
from airguard.data.anomalies import fit_thresholds
from airguard.features.build import FEATURE_COLUMNS
from mock_day import ISSUED_AT, STATION, served

ROOT, HERE = Path.cwd(), Path(__file__).parent
PROCESSED = ROOT / "data" / "processed"
COLUMNS = ["pm25", "no2", "o3", "temperature", "humidity", "wind_speed", "rain"]
POLLUTANTS = COLUMNS[:3]
TZ = "Asia/Ho_Chi_Minh"
REF = subprocess.check_output(["git", "rev-parse", "origin/main"], text=True).strip()
REPO = "https://github.com/quanpt090706/airguard-hcmc"


def num(value, digits=5):
    return None if value is None or pd.isna(value) else round(float(value), digits)


def nums(values, digits=5):
    return [num(v, digits) for v in values]


# ---------- Code thật từ Git ----------
def paint(source: str) -> list[str]:
    """Tô màu cú pháp Python, trả về từng dòng HTML."""
    lines = source.splitlines()
    marks = [[] for _ in lines]
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        kind = None
        if tok.type == tokenize.STRING or tok.type in (
            getattr(tokenize, "FSTRING_START", -1), getattr(tokenize, "FSTRING_MIDDLE", -1),
            getattr(tokenize, "FSTRING_END", -1)):
            kind = "s"
        elif tok.type == tokenize.COMMENT:
            kind = "c"
        elif tok.type == tokenize.NUMBER:
            kind = "n"
        elif tok.type == tokenize.NAME and keyword.iskeyword(tok.string):
            kind = "k"
        if kind:
            for row in range(tok.start[0], tok.end[0] + 1):
                a = tok.start[1] if row == tok.start[0] else 0
                b = tok.end[1] if row == tok.end[0] else len(lines[row - 1])
                marks[row - 1].append((a, b, kind))
    out = []
    for line, spans in zip(lines, marks):
        pos, text = 0, ""
        for a, b, kind in spans:
            text += html.escape(line[pos:a], False) + f'<i class="{kind}">{html.escape(line[a:b], False)}</i>'
            pos = b
        text += html.escape(line[pos:], False)
        out.append(re.sub(r"(?<=def </i>)|(?<=def)</i> (\w+)", lambda m: f'</i> <b>{m[1]}</b>' if m[1] else "", text))
    return out


SOURCES = {}


def snippet(path: str, name: str, *highlights: str) -> dict:
    """Cắt một hàm hoặc hằng số, tô sáng các dòng chứa từng đoạn chữ trong highlights."""
    full = f"src/airguard/{path}"
    if full not in SOURCES:
        text = subprocess.check_output(["git", "show", f"{REF}:{full}"]).decode("utf-8").replace("\r\n", "\n")
        SOURCES[full] = (text.splitlines(), paint(text), ast.parse(text))
    raw, painted, tree = SOURCES[full]
    first, last = None, None
    for node in tree.body:
        names = [node.name] if hasattr(node, "name") else [
            t.id for t in getattr(node, "targets", []) if isinstance(t, ast.Name)]
        if name in names:
            first, last = node.lineno, node.end_lineno
    if first is None:
        raise SystemExit(f"Không thấy {name} trong {full}")
    rows = range(first, last + 1)
    groups = []
    for text in highlights:
        # "a..b" tô từ dòng chứa a tới dòng chứa b.
        start, _, stop = text.partition("..")
        a = next((r for r in rows if start in raw[r - 1]), None)
        b = next((r for r in rows if a and r >= a and stop in raw[r - 1]), None) if stop else a
        if a is None or b is None:
            raise SystemExit(f"Không thấy đoạn {text!r} trong {name}")
        groups.append([a, b])
    return {"path": full, "name": name, "from": first, "to": last, "marks": groups,
            "lines": [painted[r - 1] for r in rows],
            "url": f"{REPO}/blob/{REF}/{full}#L{first}-L{last}"}


CODE = {
    "config": snippet("config.py", "HORIZONS", "HORIZONS"),
    "stations": snippet("config.py", "STATIONS", "for s in..Station(6"),
    "load": snippet("data/load.py", "load_healthyair", "pd.read_csv..})", "pd.to_datetime", "validate_keys"),
    "meteo": snippet("data/weather.py", "read_open_meteo", "_request(", "raise ValueError", "return _parse"),
    "grid": snippet("data/clean.py", "to_hourly_grid", 'asfreq("h")'),
    "merge": snippet("data/weather.py", "merge_weather", "validate_keys(obs)..validate_keys(weather)", "obs.merge"),
    "prepare": snippet("data/prepare.py", "prepare", "merge_weather(", "matched_hours", "if not summary.grid_hours..raise"),
    "split": snippet("features/split.py", "time_split", "last ="  , "last < train_end"),
    "raw_day": snippet("journey.py", "raw_day", "start =", "return"),
    "fill": snippet("data/clean.py", "fill_inputs", "ffill(limit=limit)"),
    "checks": snippet("data/quality.py", "validation_checks", 'for h in (1, 2, 3):.."mae"', "for limit in..ready_validation"),
    "tables": snippet("data/clean.py", "model_tables", "labels = mask_faulty", "history = fill_inputs..previous =", "valid =..)"),
    "thresholds": snippet("data/anomalies.py", "fit_thresholds", "train = df.loc", "quantile(jump_quantile)", "RETURN_QUANTILE"),
    "faults": snippet("data/anomalies.py", "flag_sensor_faults", "candidate =", "fault = candidate"),
    "mask": snippet("data/anomalies.py", "mask_faulty", 'float("nan")'),
    "as_of": snippet("data/anomalies.py", "observations_as_of", "current = view", "pending =..Cần kiểm tra"),
    "cleaned": snippet("journey.py", "cleaned_day", "result.iloc[:-1"),
    "columns": snippet("features/build.py", "FEATURE_COLUMNS"),
    "predictors": snippet("features/build.py", "_predictors", "blocks = [current]", "for h in LAGS.._lag_", "for h in WINDOWS..(total + current) / h", "calendar = pd..calendar[f"),
    "scaler": snippet("features/split.py", "fit_scaler", "StandardScaler()"),
    "stats": snippet("features/split.py", "_scaler_stats", "fit_scaler(train)"),
    "scaled": snippet("journey.py", "scaled_rows", "return"),
    "guesses": snippet("journey.py", "model_guesses", "original =..scaled =", "X = scaled if", "predict_linear("),
    "linear": snippet("models/linear_baseline.py", "predict_linear", "scaled =", "z = scaled"),
    "persist": snippet("models/baselines.py", "persistence_forecast", "rows.current"),
    "same": snippet("models/baselines.py", "same_hour_forecast", "pd.merge_asof..direction="),
    "choose": snippet("models/linear.py", "choose_best", "for params in..model.fit", "best_score is None or..best_score = score"),
    "ridge": snippet("models/linear.py", "fit_ridge", "return"),
    "lasso": snippet("models/linear.py", "fit_lasso", "return"),
    "svr": snippet("models/linear.py", "fit_svr", "return"),
    "tree": snippet("models/trees.py", "fit_tree_multi", "return"),
    "multi": snippet("models/trees.py", "fit_rf_multi", "Y_train: pd", "return"),
    "single": snippet("models/trees.py", "fit_rf_single", "y_train: pd", "return"),
    "tune": snippet("models/train_trees.py", "tune_model", "for config in RF_CANDIDATES..RF_SCREEN_TREES", "sorted(screened..RF_FINAL_TREES"),
    "load_models": snippet("journey.py", "load_models", "parts =", "return"),
    "base_guess": snippet("journey.py", "baseline_guesses", "follows_condition =..value ="),
    "blend": snippet("models/train_trees.py", "select_blends", "for forest in..candidates.append", "min(candidates)", "choices.append"),
    "final": snippet("journey.py", "final_result", "base = weight", '"low": max'),
    "width": snippet("evaluation/intervals.py", "fit_interval_width", "errors = np.sort", "rank =..return"),
    "apply": snippet("evaluation/intervals.py", "apply_interval", "clip(lower=0)"),
    "metrics": snippet("evaluation/metrics.py", "regression_metrics"),
    "what_if": snippet("models/trees.py", "_changed_row", "delta =..changed.loc[:, name]", "for hours in..delta / hours"),
}


# ---------- Ngày mô phỏng chạy qua code và model thật ----------
observed = pd.read_parquet(PROCESSED / "observations.parquet").sort_values(["station", "time"])
metrics = pd.read_csv("reports/metrics.csv")
manifest = json.loads((ROOT / "models" / "tree_manifest.json").read_text(encoding="utf-8"))


def series(station, start, stop, column):
    rows = observed[(observed.station == station) & observed.time.between(start, stop)]
    return [[t.strftime("%d/%m %H:%M"), num(v)] for t, v in zip(rows.time, rows[column])]


def tree_story(station, when, row):
    """Đường đi thật qua cây đầu tiên của rừng PM2.5 mốc 1 giờ và dự báo của mọi cây."""
    forest = J.load_models(ROOT, "rf_single", 1)[0]
    _, _, scalers = J._dataset(str(PROCESSED))
    scaler = scalers[1]
    x = row[list(forest.feature_names_in_)].to_numpy(dtype=np.float32)
    unscale = lambda v: float(v) * scaler.scale_[0] + scaler.mean_[0]
    votes = [unscale(t.predict(x)[0]) for t in forest.estimators_]
    tree = forest.estimators_[0].tree_
    path, node = [], 0
    while tree.children_left[node] >= 0:
        f = tree.feature[node]
        left = bool(x[0, f] <= tree.threshold[node])
        path.append({"name": forest.feature_names_in_[f], "cut": num(tree.threshold[node]),
                     "value": num(x[0, f]), "left": left})
        node = tree.children_left[node] if left else tree.children_right[node]
    return {"path": path, "leaf": num(unscale(tree.value[node].ravel()[0])), "votes": nums(votes)}


WHAT_IF = {"pm25": range(0, 121, 5), "wind_speed": [x / 2 for x in range(0, 25)], "rain": range(0, 31, 2),
           "temperature": range(20, 41), "humidity": range(30, 101, 5)}


def what_if(station, when, base):
    """Dự báo kết hợp cho nhiều điều kiện, gộp một lượt cho mỗi rừng rồi đối chiếu với app."""
    cases = [(key, float(v)) for key, values in WHAT_IF.items() for v in values]
    rows = pd.concat([J.feature_rows(ROOT, station, when, {k: v})[1] for k, v in cases])
    scalers = J._dataset(str(PROCESSED))[2]
    forests, table = {}, [[v] for _, v in cases]
    for h in (1, 6, 24):
        for index, p in enumerate(POLLUTANTS):
            choice = next(c for c in manifest["blend_selection"] if c["horizon"] == h and c["pollutant"] == p)
            key = (choice["forest"], h)
            if key not in forests:
                forests[key] = J.predict_concentration(J.load_models(ROOT, *key), rows, scalers[h])
            other = J._baseline_value(ROOT, station, when, h, p, choice["baseline"])
            follows = choice["baseline"] == "persistence" or h == 24
            w = choice["forest_weight"]
            for i, (name, value) in enumerate(cases):
                table[i].append(w * forests[key][i, index] + (1 - w) * (value if follows and name == p else other))
    # Một điều kiện được tính lại bằng đúng hàm của app để chắc hai cách ra cùng số.
    name, value = cases[12]
    for h, at in ((1, 1), (6, 4), (24, 7)):
        b, c = J.feature_rows(ROOT, station, when, {name: value})
        final = J.final_result(ROOT, station, when, h, J.model_guesses(ROOT, station, when, h, b, c, {name: value}))
        assert np.allclose(final.set_index("pollutant").value.reindex(POLLUTANTS), table[12][at:at + 3])
    return {key: [nums(r) for (k, _), r in zip(cases, table) if k == key] for key in WHAT_IF}


def scenario(station, when):
    raw, clean = J.raw_day(ROOT, station, when), J.cleaned_day(ROOT, station, when)
    times = pd.to_datetime(raw.time if "time" in raw else raw.index)
    base, _ = J.feature_rows(ROOT, station, when, {})
    scaled, _ = J.scaled_rows(ROOT, base, base)
    sx = J._dataset(str(PROCESSED))[1]
    out = {"station": station, "hours": [t.strftime("%H:%M") for t in times],
           "raw": {c: nums(raw[c]) for c in COLUMNS}, "clean": {c: nums(clean[c]) for c in COLUMNS},
           "features": nums(base[FEATURE_COLUMNS].iloc[0]), "scaled": nums(scaled[FEATURE_COLUMNS].iloc[0])}
    order = list(getattr(sx, "feature_names_in_", FEATURE_COLUMNS))
    out["mean"] = nums([sx.mean_[order.index(c)] for c in FEATURE_COLUMNS])
    out["scale"] = nums([sx.scale_[order.index(c)] for c in FEATURE_COLUMNS])
    out["models"], out["final"] = {}, {}
    for h in (1, 6, 24):
        guesses = J.model_guesses(ROOT, station, when, h, base, base, {})
        out["models"][h] = {m: nums(g.set_index("pollutant").base.reindex(POLLUTANTS))
                            for m, g in guesses.groupby("model")}
        final = J.final_result(ROOT, station, when, h, guesses).set_index("pollutant")
        out["final"][h] = {p: {k: num(final.loc[p, k]) for k in ("base", "low", "high", "forest_weight")}
                           | {"forest": final.loc[p, "forest"], "baseline": final.loc[p, "baseline"]} for p in POLLUTANTS}
    out["tree"] = tree_story(station, when, base)
    out["what_if"] = what_if(station, when, base)
    return out


def real_miss(station, when):
    """Ca thật mà nhóm đoán sai: O₃ sau 6 giờ. Câu nói về sai số không thể dùng ngày mô phỏng."""
    when = pd.Timestamp(when, tz=TZ)
    base, _ = J.feature_rows(ROOT, station, when, {})
    guesses = J.model_guesses(ROOT, station, when, 6, base, base, {})
    final = J.final_result(ROOT, station, when, 6, guesses).set_index("pollutant").loc["o3"]
    forest = guesses.set_index(["model", "pollutant"]).base[("rf_multi", "o3")]
    return {k: num(final[k]) for k in ("base", "low", "high", "y_true")} | {
        "forest": num(forest), "rows": series(station, when - pd.Timedelta(hours=23), when + pd.Timedelta(hours=6), "o3")}


with served(ROOT):
    DAY = scenario(STATION, ISSUED_AT)
DATA = {"ref": REF[:7], "repo": REPO, "features": FEATURE_COLUMNS, "day": DAY, "miss": real_miss(3, "2021-06-16 08:00")}

train = observed[(observed.time >= "2021-02-23") & (observed.time < "2021-05-07")]
DATA["corr"] = {p: [num(np.median([d[p].corr(d[p].shift(k)) for _, d in train.groupby("station")]))
                    for k in range(1, 25)] for p in POLLUTANTS}
thresholds = fit_thresholds(pd.read_parquet(PROCESSED / "hourly_weather.parquet"))
DATA["thresholds"] = json.loads(pd.DataFrame(thresholds).to_json()) if not isinstance(thresholds, dict) else {
    str(k): v if not hasattr(v, "to_dict") else v.to_dict() for k, v in thresholds.items()}
quality = pd.read_csv("reports/data_quality.csv")
DATA["missing"] = quality.sort_values("station").missing_hours.astype(int).tolist()
DATA["last_complete"] = [str(d)[:10] for d in quality.sort_values("station").last_complete]
DATA["cleaning"] = json.loads(pd.read_csv("reports/cleaning_validation.csv").to_json(orient="records"))
DATA["counts"] = json.loads(pd.read_csv("reports/cleaning_counts.csv").to_json(orient="records"))
pool = metrics[metrics.station == 0]
DATA["metrics"] = {m: {str(h): {p: [num(r.mae), num(r.r2), num(r.coverage)]
                                for p, r in g2.set_index("pollutant").iterrows()} for h, g2 in g.groupby("horizon")}
                   for m, g in pool.groupby("model")}

# Trọng số thật của ba model tuyến tính cho PM2.5 mốc 1 giờ.
linear = json.loads((ROOT / "models" / "linear.json").read_text(encoding="utf-8"))
DATA["coef"] = {m: nums(np.atleast_2d(J.load_models(ROOT, m, 1)[0].coef_)[0], 4) for m in ("ridge", "lasso")}
DATA["coef"]["linear"] = nums(linear["models"]["1h"]["coef"][0], 4)

# MAE theo tỷ lệ trộn, tính lại trên đúng 1.151 mẫu chọn cấu hình.
trees = pd.read_parquet(PROCESSED / "tree_predictions.parquet")
late_start = pd.Timestamp("2021-05-16", tz=TZ)
tuning = pd.read_csv(ROOT / "reports/regression_tuning.csv").query("horizon == 1 and pollutant in ['all', 'pm25']")
DATA["tuning"] = {m: {"mae": nums(d.val_mae_scaled), "best": int(np.flatnonzero(d.selected)[0])}
                  for m, d in tuning.groupby("model") if m in ("ridge", "lasso", "svr")}
forests = pd.read_csv(ROOT / "reports/tree_tuning.csv").query("model == 'rf_single' and horizon == 1 and pollutant == 'pm25'")
shape = forests.params.map(json.loads).map(lambda q: json.dumps({k: v for k, v in q.items() if k != "n_estimators"}, sort_keys=True))
screen, final = forests[forests.stage == "screen"], forests[forests.stage == "final"]
DATA["tuning"]["forest"] = {"screen": nums(screen.val_mae_scaled), "final": nums(final.val_mae_scaled),
                            "kept": [list(shape[screen.index]).index(q) for q in shape[final.index]]}
assert len(screen) == 8 and len(final) == 2
DATA["blend"], DATA["errors"] = {}, None
for c in manifest["blend_selection"]:
    part = trees[(trees.split == "validation") & (trees.horizon == c["horizon"]) & (trees.pollutant == c["pollutant"])]
    panel = part.pivot(index=["station", "issued_at"], columns="model", values="y_pred")
    truth = part[part.model == "rf_multi"].set_index(["station", "issued_at"]).y_true.reindex(panel.index)
    issued = panel.index.get_level_values("issued_at")
    early, late = issued + pd.Timedelta(hours=24) < late_start, issued >= late_start
    mix = lambda w, rows: w * panel.loc[rows, c["forest"]] + (1 - w) * panel.loc[rows, c["baseline"]]
    curve = [float((mix(w / 10, early) - truth[early]).abs().mean()) for w in range(11)]
    assert abs(min(curve) - c["selection_mae"]) < 1e-6 and early.sum() == 1151
    DATA["blend"][f"{c['horizon']}_{c['pollutant']}"] = {
        "weight": c["forest_weight"], "forest": c["forest"], "baseline": c["baseline"], "curve": nums(curve)}
    if c["horizon"] == 1 and c["pollutant"] == "pm25":
        errors = np.sort((mix(c["forest_weight"], late) - truth[late]).abs().to_numpy())
        DATA["errors"] = {"n": len(errors), "q": nums(np.quantile(errors, np.linspace(0, 1, 101)))}

if __name__ == "__main__":
    page = (HERE / "template.html").read_text(encoding="utf-8")
    for tag, value in (("DATA", DATA), ("CODE", CODE)):
        text = json.dumps(value, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
        page = page.replace(f"/*{tag}*/null", text)
    for name in ("player.js", "timeline.js", "scenes.js"):
        page = page.replace(f"/*{name}*/", (HERE / name).read_text(encoding="utf-8"))
    (HERE / "journey.html").write_text(page, encoding="utf-8", newline="\n")
    print(f"journey.html {len(page) / 1024:.0f} KB, code tại {REF[:7]}")
