
import pandas as pd


_MISSING_TOKENS = {"", "nan", "none", "nat", "null", "n/a", "na"}
_UNKNOWN_TZ_TOKENS = {"", "nan", "none", "unknown"}
_NON_TIMESTAMP_WORDS = {"now", "today", "yesterday", "tomorrow"}


def _parse_single_timestamp(raw: str):
    """Parse a raw timestamp string without accepting relative date words."""
    if raw.lower() in _NON_TIMESTAMP_WORDS:
        return None

    try:
        return pd.to_datetime(
            raw,
            format="%d.%m.%Y. %H:%M:%S",
            errors="raise",
        )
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

    statuses = []
    local_values = []
    utc_values = []
    tz_checks = []

    for _, row in out.iterrows():
        raw_val = row.get("timestamp_original", "")
        raw = "" if pd.isna(raw_val) else str(raw_val).strip()

        tz_val = row.get("timezone", "")
        tz = "" if pd.isna(tz_val) else str(tz_val).strip()

        # Check missing timestamps
        if raw.lower() in _MISSING_TOKENS:
            statuses.append("Missing timestamp")
            local_values.append(pd.NaT)
            utc_values.append(pd.NaT)
            tz_checks.append("")
            continue

        # Parse timestamp
        ts = _parse_single_timestamp(raw)
        if ts is None:
            statuses.append("Invalid timestamp")
            local_values.append(pd.NaT)
            utc_values.append(pd.NaT)
            tz_checks.append("")
            continue

        # Preserve the parsed original clock time
        local_values.append(ts)

        # Unknown timezone: do not guess UTC unless timestamp itself carries tzinfo?
        # Per forensic rules, if supplied timezone is unknown/blank, do not assume UTC.
        if tz.lower() in _UNKNOWN_TZ_TOKENS:
            statuses.append("Timezone unknown")
            utc_values.append(pd.NaT)
            tz_checks.append(
                "Timestamp has embedded timezone while timezone column is unknown"
                if ts.tzinfo is not None
                else ""
            )
            continue

        # Convert using the supplied timezone
        try:
            if ts.tzinfo is None:
                localized = ts.tz_localize(tz)
                tz_checks.append("")
            else:
                localized = ts.tz_convert(tz)
                if ts.utcoffset() != localized.utcoffset():
                    tz_checks.append(
                        "Embedded offset differs from timezone column; converted to supplied timezone"
                    )
                else:
                    tz_checks.append("")

            utc_values.append(localized.tz_convert("UTC"))
            statuses.append("OK")

        except Exception:
            statuses.append("Invalid/unsupported timezone")
            utc_values.append(pd.NaT)
            tz_checks.append("")

    out["timestamp_local"] = local_values
    out["timestamp_utc"] = pd.to_datetime(utc_values, utc=True)
    out["timestamp_status"] = statuses
    out["timezone_check"] = tz_checks

    return out
