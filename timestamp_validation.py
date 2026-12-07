import pandas as pd


_MISSING_TOKENS = {"", "nan", "none", "nat", "null", "n/a", "na"}
_UNKNOWN_TZ_TOKENS = {"", "nan", "none", "unknown"}
_NON_TIMESTAMP_WORDS = {"now", "today", "yesterday", "tomorrow"}
_FAST_NAIVE_FORMATS = (
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%dT%H:%M:%S",
    "%d.%m.%Y. %H:%M:%S",
)


def _parse_single_timestamp(raw: str):
    """Parse a raw timestamp string without accepting relative date words."""
    if raw.lower() in _NON_TIMESTAMP_WORDS:
        return None

    for fmt in ("%d.%m.%Y. %H:%M:%S",):
        try:
            return pd.to_datetime(raw, format=fmt, errors="raise")
        except (ValueError, TypeError):
            pass

    try:
        ts = pd.Timestamp(raw)
        if pd.isna(ts):
            return None
        return ts
    except (ValueError, TypeError, OverflowError):
        return None


def validate_timestamps(df):
    """
    Validate timestamps without guessing unknown timezones.

    timestamp_local: Parsed original clock time.
    timestamp_utc: UTC-normalized timestamp when timezone is known.
    timestamp_status: Validation result.
    timezone_check: Note when an embedded offset differs from timezone column.
    """
    out = df.copy()

    if out.empty:
        out["timestamp_local"] = pd.Series(dtype="object")
        out["timestamp_utc"] = pd.Series(dtype="datetime64[ns, UTC]")
        out["timestamp_status"] = pd.Series(dtype="object")
        out["timezone_check"] = pd.Series(dtype="object")
        return out

    n = len(out)
    raw_series = (
        out["timestamp_original"].fillna("").astype(str).str.strip()
        if "timestamp_original" in out.columns
        else pd.Series("", index=out.index)
    )
    tz_series = (
        out["timezone"].fillna("").astype(str).str.strip()
        if "timezone" in out.columns
        else pd.Series("", index=out.index)
    )

    raw_lower = raw_series.str.lower()
    tz_lower = tz_series.str.lower()

    missing_mask = raw_lower.isin(_MISSING_TOKENS)
    non_ts_word_mask = raw_lower.isin(_NON_TIMESTAMP_WORDS)
    parseable_candidate = ~(missing_mask | non_ts_word_mask)

    local_values = [pd.NaT] * n
    utc_series = pd.Series(pd.NaT, index=out.index, dtype="datetime64[ns, UTC]")
    statuses = ["Invalid timestamp"] * n
    tz_checks = [""] * n

    for pos in range(n):
        if missing_mask.iat[pos]:
            statuses[pos] = "Missing timestamp"

    # Vectorized fast path for common naive timestamp formats
    naive_parsed = pd.Series(pd.NaT, index=out.index, dtype="datetime64[ns]")
    remaining_mask = parseable_candidate.copy()

    for fmt in _FAST_NAIVE_FORMATS:
        if not remaining_mask.any():
            break
        parsed_batch = pd.to_datetime(
            raw_series[remaining_mask],
            format=fmt,
            errors="coerce",
        )
        matched = parsed_batch.notna()
        if matched.any():
            matched_idx = matched.index[matched]
            naive_parsed.loc[matched_idx] = parsed_batch.loc[matched_idx]
            remaining_mask.loc[matched_idx] = False

    # Store fast-path naive timestamps into local_values
    naive_matched_mask = naive_parsed.notna()
    if naive_matched_mask.any():
        # Convert matched naive series to Python/pandas Timestamps cleanly
        matched_positions = [out.index.get_loc(idx) for idx in out.index[naive_matched_mask]]
        naive_ts_list = naive_parsed.loc[naive_matched_mask].tolist()
        for pos, ts_val in zip(matched_positions, naive_ts_list):
            local_values[pos] = ts_val

        # Handle unknown timezone on fast-path naive rows
        unk_naive_mask = naive_matched_mask & tz_lower.isin(_UNKNOWN_TZ_TOKENS)
        for idx in out.index[unk_naive_mask]:
            statuses[out.index.get_loc(idx)] = "Timezone unknown"

        # Group by unique known timezone for vectorized localization + UTC conversion
        known_naive_mask = naive_matched_mask & ~tz_lower.isin(_UNKNOWN_TZ_TOKENS)
        if known_naive_mask.any():
            for tz_val, group_idx in out.index[known_naive_mask].to_series().groupby(
                tz_series.loc[known_naive_mask]
            ).groups.items():
                try:
                    localized = naive_parsed.loc[group_idx].dt.tz_localize(tz_val)
                    converted = localized.dt.tz_convert("UTC")
                    utc_series.loc[group_idx] = converted
                    for idx in group_idx:
                        statuses[out.index.get_loc(idx)] = "OK"
                except Exception:
                    # Fallback row-by-row if a group contains e.g. invalid tz or DST ambiguity
                    for idx in group_idx:
                        pos = out.index.get_loc(idx)
                        ts_val = local_values[pos]
                        try:
                            loc_one = ts_val.tz_localize(tz_val)
                            utc_series.iat[pos] = loc_one.tz_convert("UTC")
                            statuses[pos] = "OK"
                        except Exception:
                            statuses[pos] = "Invalid/unsupported timezone"

    # Fallback row-by-row only for rows that didn't match fast naive formats
    if remaining_mask.any():
        for idx in out.index[remaining_mask]:
            pos = out.index.get_loc(idx)
            raw = raw_series.iat[pos]
            tz = tz_series.iat[pos]
            tz_l = tz_lower.iat[pos]

            ts = _parse_single_timestamp(raw)
            if ts is None:
                statuses[pos] = "Invalid timestamp"
                continue

            local_values[pos] = ts

            if tz_l in _UNKNOWN_TZ_TOKENS:
                statuses[pos] = "Timezone unknown"
                if ts.tzinfo is not None:
                    tz_checks[pos] = (
                        "Timestamp has embedded timezone while timezone column is unknown"
                    )
                continue

            try:
                if ts.tzinfo is None:
                    localized = ts.tz_localize(tz)
                else:
                    localized = ts.tz_convert(tz)
                    if ts.utcoffset() != localized.utcoffset():
                        tz_checks[pos] = (
                            "Embedded offset differs from timezone column; converted to supplied timezone"
                        )

                utc_series.iat[pos] = localized.tz_convert("UTC")
                statuses[pos] = "OK"
            except Exception:
                statuses[pos] = "Invalid/unsupported timezone"

    out["timestamp_local"] = pd.Series(local_values, index=out.index, dtype="object")
    out["timestamp_utc"] = utc_series
    out["timestamp_status"] = statuses
    out["timezone_check"] = tz_checks

    return out
