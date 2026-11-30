"""Point-in-time features and market-calendar labels for the 20-day state experiment."""
import numpy as np
import pandas as pd

STATE = ["heat", "direction", "directional_share"]
CONTROL = ["relative_5", "relative_20", "volatility_20", "coverage"]
STATES = [f"{heat}_{tone}" for heat in ("ordinary", "hot") for tone in ("bearish", "normal", "bullish")]


def sentiment_features(rows, calendar, config, include_post_rates=False):
    """Current five days and a disjoint trailing history on the full calendar."""
    columns = ["posts", "pos", "neg", "hours", "expected_hours"]
    recent, history = config["state_days"], config["history_days"]
    results = []
    for code, observed in rows.groupby("code", sort=True):
        frame = observed.set_index("date")[columns].reindex(calendar)
        counts = frame[["posts", "pos", "neg", "hours"]].where(frame.hours.gt(0))
        totals = counts.rolling(recent, min_periods=config["minimum_state_days"]).sum()
        rate = counts.posts / counts.hours
        signed = (counts.pos-counts.neg) / counts.posts.replace(0, np.nan)
        previous_rate = rate.shift(recent).rolling(history, min_periods=config["minimum_history_days"]).median()
        previous_signed = signed.shift(recent).rolling(history, min_periods=config["minimum_history_days"]).median()
        posts = totals.posts.where(totals.posts.ge(config["minimum_posts"]))
        coverage = frame.hours.rolling(recent, min_periods=config["minimum_state_days"]).sum()
        coverage /= frame.expected_hours.rolling(recent, min_periods=config["minimum_state_days"]).sum()
        result = pd.DataFrame({
            "date": calendar, "code": code, "coverage": coverage.to_numpy(),
            "heat": (np.log1p(totals.posts.where(posts.notna()) / totals.hours) - np.log1p(previous_rate)).to_numpy(),
            "direction": ((totals.pos-totals.neg)/posts - previous_signed).to_numpy(),
            "directional_share": ((totals.pos+totals.neg)/posts).to_numpy(),
        })
        if include_post_rates:
            current_rate = totals.posts / totals.hours
            result["post_rate_change"] = (current_rate-previous_rate).to_numpy()
            result["current_net"] = ((totals.pos-totals.neg)/posts).to_numpy()
        results.append(result)
    return pd.concat(results, ignore_index=True)


def compound(daily, periods):
    return (1 + daily).rolling(periods, min_periods=periods).apply(np.prod, raw=True) - 1


def outcome_fields(price, daily, benchmark, horizon):
    """Price and benchmark share a calendar. Forward benchmark starts at t+1."""
    result = pd.DataFrame(index=price.index)
    for days in (5, 20):
        result[f"relative_{days}"] = price.pct_change(days, fill_method=None) - compound(benchmark, days)
    result["volatility_20"] = daily.rolling(20).std()
    result["asset_forward"] = price.shift(-horizon) / price - 1
    result["benchmark_forward"] = compound(benchmark, horizon).shift(-horizon)
    result["target"] = result.asset_forward - result.benchmark_forward
    result["label_end"] = price.index.to_series().shift(-horizon)
    return result


def active_grid(intervals, calendar):
    """Expand dated membership, with inclusive entry and exclusive exit."""
    pieces = []
    for row in intervals.itertuples(index=False):
        applicable = calendar[calendar >= row.in_date]
        if pd.notna(row.out_date):
            applicable = applicable[applicable < row.out_date]
        if len(applicable):
            pieces.append(pd.DataFrame({"date": applicable, "code": row.code, "sector": row.sector}))
    result = pd.concat(pieces, ignore_index=True)
    if result.duplicated(["date","code"]).any():
        raise ValueError("Nonunique historical membership")
    return result


def peer_returns(stats, dates, calendar, minimum_coverage):
    """Daily equal-weight return after removing the target from its peers."""
    own = dates.set_index("date").daily.reindex(calendar)
    present = pd.Series(calendar.isin(dates.date),index=calendar)
    count = stats["count"]-own.notna().astype(int)
    expected = stats["size"]-present.astype(int)
    return ((stats["sum"]-own.fillna(0))/count).where(
        count.gt(0) & count.ge(minimum_coverage*expected)
    )


def build_panel(calendar, members, sentiment, prices, optical_members, optical_sentiment,
                optical_close, market_close, config, collect_paths=None):
    horizon = config["horizon"]
    member_min = config["minimum_member_coverage"]
    stock = prices.copy()
    stock["price"] = stock.Adjprcnd.where(stock.Dnshrtrd.gt(0))
    stock["daily"] = stock.Dretnd.where(stock.Dnshrtrd.gt(0) & stock.Dretnd.gt(-1))
    historical = active_grid(members, calendar)
    optical = active_grid(optical_members, calendar)
    active = historical.merge(optical[["date","code"]], how="left", on=["date","code"], indicator=True)
    active = active.loc[active._merge.eq("left_only"), ["date","code","sector"]]
    observed = active.merge(stock[["date","code","daily"]], how="left", validate="one_to_one")
    by_sector = observed.groupby(["sector","date"]).daily.agg(["sum","count","size"])
    company_features = sentiment_features(sentiment, calendar, config)
    optical_features = sentiment_features(optical_sentiment, calendar, config)
    state = pd.concat([active.merge(company_features, how="left", validate="one_to_one"),
                       optical.merge(optical_features, how="left", validate="one_to_one")], ignore_index=True)
    state["available"] = state[STATE].notna().all(axis=1)
    valid = state.loc[state.available].groupby(["sector","date"])[STATE].mean()
    coverage = state.groupby(["sector","date"]).available.mean()
    industry_features = valid.join(coverage.rename("coverage")).reset_index()
    industry_features = industry_features[industry_features.coverage.ge(member_min)]

    stock_by_code = {code: rows.set_index("date") for code, rows in stock.groupby("code")}
    company_parts, industry_parts = [], []
    market_return = market_close.reindex(calendar).pct_change(fill_method=None)
    for sector, sector_stats in by_sector.groupby(level=0, sort=True):
        stats = sector_stats.droplevel(0).reindex(calendar)
        sector_return = (stats["sum"]/stats["count"]).where(stats["count"].ge(member_min*stats["size"]))
        # Industry constituent returns begin on the first covered day. Rebase their price index there.
        cumulative = (1 + sector_return).cumprod()
        sector_price = cumulative.where(sector_return.notna())
        fields = outcome_fields(sector_price, sector_return, market_return, horizon)
        for days in (5, 20):
            fields[f"relative_{days}"] = compound(sector_return, days) - compound(market_return, days)
        fields["asset_forward"] = compound(sector_return, horizon).shift(-horizon)
        fields["target"] = fields.asset_forward - fields.benchmark_forward
        if collect_paths is not None:
            collect_paths("industry", sector, sector, sector_price, market_return, sector_return)
        industry_parts.append(fields.assign(sector=sector).reset_index())
        for code, dates in observed.loc[observed.sector.eq(sector)].groupby("code"):
            if code not in stock_by_code:
                continue
            series = stock_by_code[code].reindex(calendar)
            peers = peer_returns(stats,dates,calendar,member_min)
            if collect_paths is not None:
                collect_paths("company", sector, code, series.price, peers)
            company_parts.append(outcome_fields(series.price, series.daily, peers, horizon)
                                 .loc[dates.date].assign(code=code, sector=sector).reset_index())
    optical_price = optical_close.reindex(calendar)
    optical_daily = optical_price.pct_change(fill_method=None)
    if collect_paths is not None:
        collect_paths("industry", "931723", "931723", optical_price, market_return)
    industry_parts.append(outcome_fields(optical_price, optical_daily, market_return, horizon)
                          .assign(sector="931723").reset_index())
    company = pd.concat(company_parts, ignore_index=True).merge(
        state.loc[state.sector.ne("931723"), ["code","date","sector",*STATE,"coverage","available"]],
        on=["code","date","sector"], how="left", validate="one_to_one",
    )
    industry = pd.concat(industry_parts, ignore_index=True).merge(
        industry_features, on=["date","sector"], how="left", validate="one_to_one",
    ).assign(code=lambda f: f.sector)
    industry["available"] = industry[STATE].notna().all(axis=1)
    for frame in (company, industry):
        if frame.duplicated(["date","code"]).any():
            raise ValueError("Duplicate output entity date")
        frame["eligible"] = frame.available & frame[[*STATE,*CONTROL,"target"]].notna().all(axis=1)
        frame.sort_values(["date","sector","code"], inplace=True)
    return company, industry
