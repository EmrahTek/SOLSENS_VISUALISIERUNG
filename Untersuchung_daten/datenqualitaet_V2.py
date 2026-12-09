"""Solsens: Datenqualität. Calculations only; no GUI or plots."""
import csv
import numpy as np
import pandas as pd

CHANNELS = [f"ch{i:02d}" for i in range(17)]
ZERO_CHANNELS = [f"z{i:02d}" for i in range(17)]
AUX_COLUMNS = ["t_zenit_cC", "t_s45_cC", "t_s90_cC", "t_n90_cC", "t_acc_cC",
               "t_mcu_cC", "v_akku_mv", "acc_x_mg", "acc_y_mg", "acc_z_mg",
               "lade_stat", "i2c_fehler", "verloren"]
INTERVAL = 10  # seconds
WINDOW = 60  # samples per noise/response window


def read_csv(file_path):
    """Load the original measurements without modifying the file."""
    with open(file_path, encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file, strict=True)
        header = next(reader, [])
        if not header or len(header) != len(set(header)):
            raise ValueError("Ungültige CSV-Kopfzeile.")
        for line_number, row in enumerate(reader, start=2):
            if row and len(row) != len(header):
                raise ValueError(f"CSV-Zeile {line_number}: falsche Feldanzahl.")
    return pd.read_csv(file_path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def check_timestamps(raw):
    """Remove ambiguous times and report coverage of the nominal time grid."""
    if "time_utc" not in raw:
        raise ValueError("Spalte time_utc fehlt.")
    data = raw.copy()
    times = pd.to_datetime(data["time_utc"], format="%Y-%m-%dT%H:%M:%SZ",
                           utc=True, errors="coerce")
    data["time_utc"] = times
    valid = data.dropna(subset=["time_utc"])
    if valid.empty:
        raise ValueError("Keine gültigen Zeitstempel.")
    unique = valid.drop_duplicates()
    conflicts = unique["time_utc"].duplicated(keep=False)
    timestamps = pd.DatetimeIndex(valid["time_utc"].unique()).sort_values()
    start, end = timestamps[0], timestamps[-1]
    duration = end - start
    expected = int(duration.total_seconds() // INTERVAL) + 1
    grid = timestamps[(timestamps - start).total_seconds() % INTERVAL == 0]
    clean = unique.loc[~conflicts].set_index("time_utc").sort_index()
    clean = clean.loc[clean.index.isin(grid)]
    intervals = grid.to_series().diff().dt.total_seconds()
    summary = {
        "Messbeginn": start.tz_convert("Europe/Zurich"),
        "Messende": end.tz_convert("Europe/Zurich"), "Messdauer": duration,
        "Kalendertage_mit_Daten": timestamps.tz_convert("Europe/Zurich").normalize().nunique(),
        "CSV_Zeilen": len(raw), "CSV_Spalten": len(raw.columns),
        "Sollzyklen": expected, "Fehlende_Zyklen": expected - len(grid),
        "Zeitabdeckung_pct": 100 * len(grid) / expected,
        "Verwendbare_Zyklen": len(clean), "Ungültige_Zeitstempel": times.isna().sum(),
        "Identische_Duplikate": len(valid) - len(unique),
        "Widersprüchliche_Zeitpunkte": unique.loc[conflicts, "time_utc"].nunique(),
        "Ausserhalb_Zeitraster": len(timestamps) - len(grid),
        "Rückwärtslaufende_Zeitstempel": times.diff().dt.total_seconds().lt(0).sum(),
        "Max_Intervall_s": intervals.max(), "Median_Intervall_s": intervals.median(),
    }
    return clean, summary


def validate_values(data, columns, minimum=None, maximum=None):
    """Missing and invalid values are different; keep valid negative signals."""
    fields = data.reindex(columns=columns).replace(r"^\s*$", np.nan, regex=True)
    values = fields.apply(pd.to_numeric, errors="coerce").astype(float)
    missing = fields.isna()
    finite = np.isfinite(values)
    invalid = ~missing & (~finite | values.where(finite).mod(1).ne(0))
    if minimum is not None:
        invalid |= values.lt(minimum)
    if maximum is not None:
        invalid |= values.gt(maximum)
    return values.mask(missing | invalid), missing, invalid


def channel_statistics(values):
    return pd.DataFrame({"Messwerte": values.count(), "Minimum_LSB": values.min(),
                         "Maximum_LSB": values.max(), "Mittelwert_LSB": values.mean(),
                         "Median_LSB": values.median(), "Streuung_LSB": values.std(),
                         "Q05_LSB": values.quantile(.05), "Q95_LSB": values.quantile(.95)})


def continuous_segments(index):
    return index.to_series().diff().dt.total_seconds().ne(INTERVAL).cumsum()


def complete_windows(values):
    """Group complete 10-minute windows, never across a gap."""
    segment = continuous_segments(values.index)
    window = segment.groupby(segment).cumcount() // WINDOW
    groups = values.groupby([segment.rename("Segment"), window.rename("Fenster")])
    full = groups.size().eq(WINDOW)
    valid = groups.count().loc[full].eq(WINDOW)
    return groups, full, valid


def pooled_noise(values):
    groups, full, valid = complete_windows(values)
    deviations = groups.std().loc[full].where(valid)
    count = deviations.count()
    noise = np.sqrt(deviations.pow(2).mean()).where(count >= 6)
    return noise, count


def analyze_dark_signal(pv, elevation):
    """Astronomical night is not a controlled dark measurement."""
    night = pv.loc[elevation.le(-18)]
    noise, count = pooled_noise(night)
    return pd.DataFrame({"Nachtwerte": night.count(), "Dunkelmittel_LSB": night.mean(),
                         "Dunkelstreuung_LSB": noise, "Dunkelfenster": count})


def analyze_zero_signal(zero, known_faults):
    noise, count = pooled_noise(zero)
    reference = noise.loc[~known_faults.any()].dropna()
    score = pd.Series(np.nan, index=zero.columns)
    if len(reference) >= 8:
        median = reference.median()
        mad = (reference - median).abs().median()
        if mad > 0:
            score = .6745 * (noise - median) / mad
    return pd.DataFrame({"Nullmedian_LSB": zero.median(), "Nullstreuung_LSB": noise,
                         "Nullfenster": count, "Nullstreuung_Z_Score": score,
                         "Nullstreuung_auffällig": score.gt(3.5)})


def detect_hampel(signal):
    """One continuous segment; centered window, no replacement."""
    rolling = signal.rolling(13, center=True)
    median = rolling.median()
    def median_absolute_deviation(window):
        return np.median(np.abs(window - np.median(window)))

    mad = rolling.apply(median_absolute_deviation, raw=True)
    limit = (3 * 1.4826 * mad).clip(lower=3)
    return (signal - median).abs().gt(limit), limit.notna()


def detect_flatlines(signal):
    """One continuous segment; at least 60 identical valid samples."""
    run = (~(signal.notna() & signal.eq(signal.shift()))).cumsum()
    return signal.notna() & signal.groupby(run).transform("size").ge(60)


def analyze_channel_problems(pv):
    hampel = pd.DataFrame(False, index=pv.index, columns=pv.columns)
    assessed = hampel.copy()
    flatline = hampel.copy()
    for _, segment in pv.groupby(continuous_segments(pv.index)):
        for channel in pv.columns:
            flags, available = detect_hampel(segment[channel])
            hampel.loc[segment.index, channel] = flags
            assessed.loc[segment.index, channel] = available
            flatline.loc[segment.index, channel] = detect_flatlines(segment[channel])
    return hampel, assessed, flatline


def mark_known_faults(pv, fault_periods=()):
    """Entries: (channel, start UTC inclusive, end UTC exclusive)."""
    known = pd.DataFrame(False, index=pv.index, columns=pv.columns)
    for channel, start, end in fault_periods:
        start, end = pd.to_datetime(start, utc=True), pd.to_datetime(end, utc=True)
        if channel not in pv or pd.isna(start) or pd.isna(end) or end <= start:
            raise ValueError("Ungültiger Fehlerzeitraum oder Kanal.")
        known.loc[(pv.index >= start) & (pv.index < end), channel] = True
    return known


def analyze_data_quality(file_path, solar_position=None, fault_periods=(),
                         latitude=None, longitude=None):
    """Main entry point. Solar data optional; never assume a measurement site."""
    raw = read_csv(file_path)
    clean, system = check_timestamps(raw)
    if clean.empty:
        raise ValueError("Keine verwendbaren Messzyklen.")
    required = ["time_utc"] + CHANNELS + ZERO_CHANNELS + AUX_COLUMNS
    system["Fehlende_Pflichtspalten"] = [column for column in required if column not in raw]
    pv, missing, invalid = validate_values(clean, CHANNELS, -65535, 65535)
    zero, zero_missing, zero_invalid = validate_values(clean, ZERO_CHANNELS, -32768, 32767)
    zero.columns = zero_missing.columns = zero_invalid.columns = CHANNELS
    known = mark_known_faults(pv, fault_periods)
    auxiliary, aux_missing, aux_invalid = validate_values(clean, AUX_COLUMNS)
    aux_invalid["lade_stat"] |= auxiliary["lade_stat"].notna() & ~auxiliary["lade_stat"].isin([0, 1])
    for column in ["i2c_fehler", "verloren"]:
        aux_invalid[column] |= auxiliary[column].lt(0)
    auxiliary = auxiliary.mask(aux_invalid)
    system.update({"PV_fehlend": missing.sum().sum(), "PV_ungültig": invalid.sum().sum(),
                   "Null_fehlend": zero_missing.sum().sum(), "Null_ungültig": zero_invalid.sum().sum(),
                   "Zusatzfelder_fehlend": aux_missing.sum().sum(),
                   "Zusatzfelder_ungültig": aux_invalid.sum().sum(),
                   "Max_I2C_Fehlerzähler": auxiliary["i2c_fehler"].max(),
                   "Max_Pufferverlustzähler": auxiliary["verloren"].max()})
    if solar_position is None and latitude is not None and longitude is not None:
        import pvlib
        solar_position = pvlib.solarposition.get_solarposition(pv.index, latitude, longitude)
    elevation = pd.Series(np.nan, index=pv.index)
    if solar_position is not None:
        elevation = pd.to_numeric(solar_position["elevation"], errors="coerce").reindex(pv.index)
        elevation = elevation.where(elevation.between(-90, 90))
    system["Nachtzyklen"] = elevation.le(-18).sum()
    system["Zyklen_mit_Sonnenhöhe"] = elevation.notna().sum()
    dark = analyze_dark_signal(pv, elevation)
    zero_summary = analyze_zero_signal(zero, known)
    hampel, assessed, flatline = analyze_channel_problems(pv)
    flatline_day = flatline.where(elevation.ge(0), axis=0, other=False)
    analysis_mask = pv.notna() & ~known  # Warnings alone do not exclude measurements.
    channels = pd.DataFrame(index=CHANNELS)
    channels["PV_fehlend"] = missing.sum()
    channels["PV_ungültig"] = invalid.sum()
    channels["PV_Abdeckung_pct"] = 100 * pv.count() / system["Sollzyklen"]
    channels["Null_fehlend_oder_ungültig"] = (zero_missing | zero_invalid).sum()
    channels["Hampel_Warnungen"] = hampel.sum()
    channels["Hampel_bewertbar"] = assessed.sum()
    channels["Flatline_Tag"] = flatline_day.sum()
    channels["Dokumentierter_Defekt"] = known.any()
    channels = channels.join(dark).join(zero_summary)
    # Separate warnings and incomplete assessment; no global quality score.
    for channel in CHANNELS:
        row = channels.loc[channel]
        if row["Dokumentierter_Defekt"]:
            status = "Defekt dokumentiert"
        elif row["PV_Abdeckung_pct"] < 100 or row["Null_fehlend_oder_ungültig"] > 0:
            status = "Daten unvollständig oder ungültig"
        elif row["Nullstreuung_auffällig"] or row["Hampel_Warnungen"] > 0 or row["Flatline_Tag"] > 0:
            status = "Signalhinweis"
        elif pd.isna(row["Dunkelstreuung_LSB"]) or pd.isna(row["Nullstreuung_Z_Score"]) or row["Hampel_bewertbar"] == 0:
            status = "Teilweise nicht bewertbar"
        else:
            status = "Keine erkannte Auffälligkeit"
        channels.loc[channel, "Diagnose"] = status
    return {"system": system, "channels": channels, "statistics": channel_statistics(pv),
            "dark": dark, "zero_summary": zero_summary, "pv_data": pv, "zero_data": zero,
            "analysis_mask": analysis_mask, "flags": {"missing": missing, "invalid": invalid,
            "hampel": hampel, "hampel_assessed": assessed, "flatline": flatline,
            "known_fault": known, "zero_missing": zero_missing, "zero_invalid": zero_invalid}}
