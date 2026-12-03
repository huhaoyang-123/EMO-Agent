"""Read-only, column-projected adapters for frozen industry snapshots."""
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
import re

import numpy as np
import pandas as pd

from emo_agent.analysis.loader import DataError, read_json
from emo_agent.audit import safe_path
from emo_agent.dataset import sha256

REGISTRY_PATH = "configs/industries_v1.json"
EXCHANGES = {1: "SH", 32: "SH", 4: "SZ", 16: "SZ", 64: "BJ"}
ACTIVITY = ("log_post_rate", "post_heat_20", "net_sentiment", "sentiment_change_5")
GUBA_COLUMNS = ("posts", "pos", "neg", "neutral", "observed_hours", "expected_hours",
                "observed_slots", "expected_slots", *ACTIVITY)
OPTICAL_GUBA = {"Tpostnum": "posts", "Pospostnum": "pos", "Negpostnum": "neg", "Neupostnum": "neutral"}
PRICE_COLUMNS = ("Adjprcnd", "Dnshrtrd", "Dnvaltrd", "Dsmvosd", "Markettype")
PANEL_COLUMNS = ("date", "code", "sector", "era", "market_state", *PRICE_COLUMNS, "stock_return_1",
                 "source_book", "source_row", *GUBA_COLUMNS)
COMPANY_COLUMNS = ("date", "code", "exchange", "market_state", "return_1", "adj_close",
                   "volume_shares", "amount_cny", "float_value_cny", "volume_heat_20", *GUBA_COLUMNS)
PRICE_NAMES = {"Adjprcnd": "adj_close", "Dnshrtrd": "volume_shares", "Dnvaltrd": "amount_cny"}


@dataclass(frozen=True)
class Industry:
    id: str
    name: str
    aliases: list[str]
    adapter: str
    universe_code: str
    official_index: str | None
    member_windows: list[list[str]]
    benchmark: str
    sources: list[str]


@dataclass
class IndustryData:
    spec: Industry
    calendar: pd.DatetimeIndex
    companies: pd.DataFrame
    official: pd.DataFrame
    benchmark: pd.DataFrame
    sources: dict
    warnings: list[str]
    official_calendar_dates: pd.DatetimeIndex | None = None


def _dates(values):
    if pd.api.types.is_datetime64_any_dtype(values):
        if values.dt.tz is not None or values.ne(values.dt.normalize()).any():
            raise ValueError("非交易日日期")
        return values
    text = values.astype("string")
    if not text.dropna().str.fullmatch(r"\d{4}-\d{2}-\d{2}").all():
        raise ValueError("日期格式无效")
    return pd.to_datetime(text, format="%Y-%m-%d", errors="raise")


def _keys(frame, keys):
    if frame.empty or frame[list(keys)].isna().any().any() or frame.duplicated(list(keys)).any():
        raise ValueError("空数据、空键或重复键")
    if "code" in keys and not frame.code.astype("string").str.fullmatch(r"[0-9]{6}").all():
        raise ValueError("证券代码必须为六位字符串")


def _csv(path, columns, *, text=(), dates=()):
    frame = pd.read_csv(path, usecols=list(columns), dtype={key: "string" for key in (*text, *dates)})
    for key in dates:
        frame[key] = _dates(frame[key])
    return frame


def _exchanges(frame, directory=None):
    types = frame.dropna(subset=["Markettype"]).loc[:, ["code", "Markettype"]].drop_duplicates()
    if types.Markettype.map(EXCHANGES).isna().any():
        raise ValueError("市场类型未登记")
    types["exchange"] = types.Markettype.map(EXCHANGES)
    types = types[["code", "exchange"]].drop_duplicates()
    if types.code.duplicated().any():
        raise ValueError("同一证券代码映射到多个交易所")
    exchange = frame.code.map(types.set_index("code").exchange)
    if directory is not None and exchange.isna().any():
        by_listing = frame.loc[exchange.isna(), "code"].map(directory)
        exchange = exchange.fillna(by_listing)
    if exchange.isna().any():
        raise ValueError("存在无市场映射的成员")
    return exchange


def _validate_activity(frame):
    counts = frame[["posts", "pos", "neg", "neutral"]]
    if ((counts.lt(0) | counts.mod(1).ne(0)).where(counts.notna(), False).any().any()
            or (counts.notna().any(axis=1) & counts.isna().any(axis=1)).any()
            or not counts.dropna().posts.eq(counts.dropna().iloc[:, 1:].sum(axis=1)).all()):
        raise ValueError("帖量合计或类型无效")
    for observed, expected in [("observed_slots", "expected_slots"), ("observed_hours", "expected_hours")]:
        if (frame[observed].lt(0) | frame[expected].lt(0) | frame[observed].gt(frame[expected])).any():
            raise ValueError("股吧时段覆盖无效")
    if (frame.net_sentiment.abs().gt(1) | (frame.posts.le(0) & frame.net_sentiment.notna())).any():
        raise ValueError("净情绪无效")


def _normalize(frame):
    _keys(frame, ("date", "code"))
    _validate_activity(frame)
    numbers = frame[["Adjprcnd", "Dnshrtrd", "Dnvaltrd", "Dsmvosd", "return_1", *GUBA_COLUMNS]]
    if (np.isinf(numbers).any().any() or frame.Adjprcnd.le(0).any() or frame.return_1.le(-1).any()
            or frame[["Dnshrtrd", "Dnvaltrd", "Dsmvosd"]].lt(0).any().any()):
        raise ValueError("行情或股吧含不合理数值")
    frame["float_value_cny"] = frame.Dsmvosd * 1000
    return frame.rename(columns=PRICE_NAMES).loc[:, list(COMPANY_COLUMNS)].sort_values(["date", "code"])


def _price_history(frame, calendar, *, calculate_return):
    pieces = []
    for code, rows in frame.groupby("code", sort=False):
        daily = rows.set_index("date").reindex(calendar)
        volume = daily.Dnshrtrd.where(daily.market_state.eq("traded"))
        daily["volume_heat_20"] = np.log1p(volume) - np.log1p(volume.shift().rolling(20).mean())
        if calculate_return:
            price = daily.Adjprcnd.where(daily.market_state.eq("traded"))
            daily["return_1"] = price.pct_change(fill_method=None)
        pieces.append(daily.loc[rows.date].assign(code=code).rename_axis("date").reset_index())
    return pd.concat(pieces, ignore_index=True)


def _window_dates(calendar, windows):
    ranges = [calendar[(calendar >= lo) & (calendar <= hi)] for lo, hi in
              ((pd.Timestamp(lo), pd.Timestamp(hi)) for lo, hi in windows)]
    return ranges[0].append(ranges[1:]).unique().sort_values()


def _market_series(frame, calendar):
    if frame.empty or calendar.empty:
        return pd.DataFrame(index=calendar, columns=["close", "return_1", "source", "amount_100m"])
    daily = frame.set_index("date").reindex(calendar)
    daily["return_1"] = daily.close.pct_change(fill_method=None)
    return daily


class IndustryStore:
    def __init__(self, root):
        self.root = Path(root).resolve()
        config = read_json(self.root / REGISTRY_PATH)
        try:
            if config["schema_version"] != 1:
                raise ValueError("版本")
            self.sources = config["sources"]
            self.analysis_through = pd.Timestamp(config["analysis_through"]) if "analysis_through" in config else None
            self.industries = {item["id"]: Industry(**item) for item in config["industries"]}
            if len(self.industries) != len(config["industries"]):
                raise ValueError("行业键重复")
            self.frames = {}
            self.source_results = {}
            self.errors = {}
        except (TypeError, KeyError, ValueError) as exc:
            raise DataError("行业注册表结构无效。") from exc

    def _file(self, name):
        if name not in self.source_results:
            spec = self.sources[name].copy()
            fallback = spec.pop("fallback", None)
            path = safe_path(self.root, spec["path"])
            if fallback and not path.exists():
                spec = {**fallback, "fallback_used": True}
                path = safe_path(self.root, spec["path"])
            state = "missing"
            if path.is_file():
                state = "verified" if sha256(path) == spec["sha256"] else "hash_mismatch"
            self.source_results[name] = {**spec, "state": state}
        spec = self.source_results[name]
        if spec["state"] == "verified":
            return safe_path(self.root, spec["path"])
        raise DataError(f"{name} 来源缺失或校验失败。")

    def _read(self, name, reader, empty):
        try:
            return reader(self._file(name))
        except (OSError, TypeError, KeyError, ValueError) as exc:
            if name in self.source_results and self.source_results[name]["state"] == "verified":
                self.source_results[name]["state"] = "invalid_schema"
            detail = str(exc) if isinstance(exc, DataError) else "字段或记录校验失败。"
            self.errors[name] = f"{name}：{detail}"
            return empty

    def reference(self, name, key):
        if name not in self.source_results:
            self._read(name, lambda path: path, None)
        return {**self.source_results[name], "key": key}

    @cached_property
    def calendar(self):
        def read(path):
            frame = _csv(path, ["date"], dates=["date"])
            _keys(frame, ("date",))
            return pd.DatetimeIndex(frame.date).sort_values()
        empty = pd.DatetimeIndex([], dtype="datetime64[ns]")
        early = self._read("early_calendar", read, empty)
        recent = self._read("calendar", read, empty)
        if len(early) and len(recent):
            low, high = max(early.min(), recent.min()), min(early.max(), recent.max())
            if not early[(early >= low) & (early <= high)].equals(recent[(recent >= low) & (recent <= high)]):
                self.errors["calendar"] = "两份交易日历的重叠区间不一致，暂停交易日对齐。"
                return empty
        result = early.union(recent)
        return result[result <= self.analysis_through] if self.analysis_through is not None else result

    def _index_file(self, name, *, official=False):
        def read(path):
            columns = ["date", "close", "source", "amount_100m"] if official else ["date", "close"]
            index = _csv(path, columns, text=["source"] if official else [], dates=["date"])
            _keys(index, ("date",))
            if (index.close.isna() | index.close.le(0) | ~np.isfinite(index.close)).any():
                raise ValueError("指数价格无效")
            if official:
                if not index.source.str.match(r"^csindex_(backfill|official)").fillna(False).all():
                    raise ValueError("指数来源类型无效")
                if (index.amount_100m.lt(0) | np.isinf(index.amount_100m)).any():
                    raise ValueError("指数成交额无效")
            return index[index.date.le(self.analysis_through)] if self.analysis_through is not None else index
        return self._read(name, read, pd.DataFrame())

    @cached_property
    def benchmark(self):
        return self._index_file("benchmark")

    @cached_property
    def official(self):
        return self._index_file("official", official=True)

    def _optical(self, calendar, windows):
        def member_read(path):
            m = _csv(path, ["stkcd", "in_date", "out_date"], text=["stkcd"], dates=["in_date", "out_date"])
            m = m.rename(columns={"stkcd": "code"}).sort_values(["code", "in_date"])
            _keys(m, ("code", "in_date"))
            end = m.out_date.fillna(pd.Timestamp.max.normalize())
            if (end.le(m.in_date) | m.in_date.lt(end.groupby(m.code).shift())).any():
                raise ValueError("无效或重叠的历史成员区间")
            return m

        def price_read(path):
            s = _csv(path, ["Stkcd", "Trddt", *PRICE_COLUMNS], text=["Stkcd"], dates=["Trddt"])
            s = s.rename(columns={"Stkcd": "code", "Trddt": "date"})
            _keys(s, ("date", "code"))
            s["exchange"] = _exchanges(s)
            s["market_state"] = np.where(s.Dnshrtrd.gt(0), "traded", "untraded_or_unknown")
            return s

        def activity_read(path):
            columns = [*OPTICAL_GUBA, *(key for key in GUBA_COLUMNS if key not in OPTICAL_GUBA.values())]
            g = _csv(path, ["date", "code", *columns, "member_at_cutoff"], text=["code"], dates=["date"])
            g = g.rename(columns=OPTICAL_GUBA)
            _keys(g, ("date", "code"))
            if not g.member_at_cutoff.isin([True, False]).all():
                raise ValueError("截止成员标记无效")
            _validate_activity(g)
            return g.loc[g.member_at_cutoff, ["date", "code", *GUBA_COLUMNS]]

        members = self._read("members", member_read, pd.DataFrame())
        prices = self._read("opt_prices", price_read, pd.DataFrame())
        activity = self._read("opt_activity", activity_read, pd.DataFrame())
        if members.empty or not len(calendar):
            return pd.DataFrame(columns=COMPANY_COLUMNS)
        days = _window_dates(calendar, windows)
        slices = [pd.DataFrame({"date": days[(days >= row.in_date) & (pd.isna(row.out_date) | (days < row.out_date))],
                                "code": row.code}) for row in members.itertuples()]
        panel = pd.concat(slices, ignore_index=True)
        if panel.empty:
            return pd.DataFrame(columns=COMPANY_COLUMNS)
        if not prices.empty:
            prices = _price_history(prices[prices.date.isin(calendar)], calendar, calculate_return=True)
            mapping = prices.drop_duplicates("code").set_index("code").exchange
            panel["exchange"] = panel.code.map(mapping)
            if panel.exchange.isna().any():
                self.errors["opt_prices"] = "部分成员缺少市场类型映射，暂停光通信公司计算。"
                return pd.DataFrame(columns=COMPANY_COLUMNS)
            panel = panel.merge(prices.drop(columns="exchange"), on=["date", "code"], how="left", validate="one_to_one")
        else:
            # The prices snapshot also owns the code-to-exchange mapping.
            self.errors["opt_prices"] = "证券市场映射不可用，暂停光通信公司计算。"
            return pd.DataFrame(columns=COMPANY_COLUMNS)
        if activity.empty:
            panel = panel.assign(**dict.fromkeys(GUBA_COLUMNS, np.nan))
        else:
            panel = panel.merge(activity, on=["date", "code"], how="left", validate="one_to_one")
        panel["market_state"] = panel.market_state.fillna("no_ohlcv_trade_status_unknown")
        return _normalize(panel)

    @cached_property
    def sw_panel(self):
        def listing_read(path):
            listing = _csv(path, ["code", "type"], text=["code", "type"])
            listing = listing.loc[listing.type.eq("1") & listing.code.str.fullmatch(r"(?:sh|sz)\.[0-9]{6}"), "code"]
            require_unique = listing.str[3:]
            if require_unique.duplicated().any():
                raise ValueError("证券名录中的六位代码对应多个市场")
            return pd.Series(listing.str[:2].str.upper().to_numpy(), index=require_unique)

        def read(path):
            p = pd.read_parquet(path, engine="pyarrow", columns=list(PANEL_COLUMNS))
            p["date"] = _dates(p.date)
            _keys(p, ("date", "code"))
            if not p.sector.isin(["280000", "330000", "480000"]).all() or not p.era.isin(["early", "recent"]).all():
                raise ValueError("行业或时期键未登记")
            directory = (self._read("coverage_security_directory", listing_read, None)
                         if "coverage_security_directory" in self.sources else None)
            p["exchange"] = _exchanges(p, directory)
            if p.exchange.eq("BJ").any() or not p.market_state.isin(
                ["traded", "no_ohlcv_trade_status_unknown", "suspension_confirmed"]
            ).all():
                raise ValueError("行业面板的市场或交易状态无效")
            p["return_1"] = p.stock_return_1.where(p.market_state.eq("traded"))
            _validate_activity(p)
            return p
        return self._read("panel", read, pd.DataFrame())

    def _sw(self, spec, calendar):
        if self.sw_panel.empty or not len(calendar):
            return pd.DataFrame(columns=COMPANY_COLUMNS)
        days = _window_dates(calendar, spec.member_windows)
        sector = self.sw_panel.loc[self.sw_panel.sector.eq(spec.universe_code) & self.sw_panel.date.isin(days)]
        if sector.empty:
            return pd.DataFrame(columns=COMPANY_COLUMNS)
        return _normalize(_price_history(sector.drop(columns=["source_book", "source_row"]), calendar,
                                         calculate_return=False))

    def get(self, industry_id):
        if industry_id not in self.industries:
            raise ValueError("行业未登记。")
        if industry_id in self.frames:
            return self.frames[industry_id]
        spec = self.industries[industry_id]
        calendar = self.calendar
        index = self.official if spec.official_index else pd.DataFrame()
        warnings = []
        official_calendar_dates = None
        if len(calendar) and not index.empty and "calendar" not in self.errors:
            fringe = index.date[~index.date.between(calendar.min(), calendar.max())]
            if len(fringe):
                official_calendar_dates = pd.DatetimeIndex(fringe)
                calendar = calendar.union(official_calendar_dates)
        try:
            companies = (self._optical(self.calendar, spec.member_windows) if spec.adapter == "csi"
                         else self._sw(spec, self.calendar))
        except (OSError, TypeError, KeyError, ValueError):
            self.errors["members" if spec.adapter == "csi" else "panel"] = "公司快照的数据键或值无效。"
            companies = pd.DataFrame(columns=COMPANY_COLUMNS)
        source_fields = {"official": "date", "benchmark": "date", "calendar": "date", "early_calendar": "date",
                         "members": "stkcd,in_date,out_date", "opt_prices": "Stkcd,Trddt",
                         "opt_activity": "date,code", "panel": "date,code,sector",
                         "opt_trace": "date,code → source row", "early_trace": "date,code → source row",
                         "recent_trace": "date,code → source row",
                         "price_inventory": "era,workbook（对应面板 era,source_book）",
                         "coverage_index": "版本、指数代码、交易日与重叠对账",
                         "coverage_company": "公司日补充区间、行情复核与原始来源",
                         "coverage_guba_2023": "date,code,book_origin,book_id,excel_row",
                         "coverage_security_directory": "交易所前缀与六位证券代码"}
        benchmark = self.benchmark
        sources = {key: self.reference(key, source_fields[key]) for key in spec.sources}
        warnings.extend(self.errors[key] for key in spec.sources if key in self.errors)
        warnings.extend(f"{key} 追溯源未通过校验。" for key, ref in sources.items()
                        if key not in self.errors and ref["state"] != "verified")
        warnings.extend(f"{key} 最新快照未找到，使用已校验的早期版本。"
                        for key, ref in sources.items() if ref.get("fallback_used"))
        data = IndustryData(spec, calendar, companies, _market_series(index, calendar),
                            _market_series(benchmark, calendar), sources, warnings, official_calendar_dates)
        self.frames[industry_id] = data
        return data

    def inventory(self):
        return [{"industry": item.spec.id, "name": item.spec.name,
                 "company_windows": item.spec.member_windows, "company_rows": len(item.companies),
                 "official_index_days": int(item.official.close.notna().sum()),
                 "benchmark_days": int(item.benchmark.close.notna().sum()), "warnings": item.warnings}
                for item in (self.get(key) for key in self.industries)]
