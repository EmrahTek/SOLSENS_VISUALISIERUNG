"""Solsens – Datenqualität (Bachelorprojekt).

Only calculations, no GUI, no plots and no automatic file exports.
All PV and zero signals are in LSB. Raw measurements remain unchanged.
Requires pandas and numpy. pvlib is optional for the solar position.
"""

import csv
import numpy as np
import pandas as pd


# Measurement system and adjustable diagnostic thresholds
PV_CHANNELS = [f"ch{number:02d}" for number in range(17)]
ZERO_CHANNELS = [f"z{number:02d}" for number in range(17)]
AUX_COLUMNS = [
    "t_zenit_cC", "t_s45_cC", "t_s90_cC", "t_n90_cC",
    "t_acc_cC", "t_mcu_cC", "v_akku_mv", "acc_x_mg",
    "acc_y_mg", "acc_z_mg", "lade_stat", "i2c_fehler", "verloren"
]
REQUIRED_COLUMNS = ["time_utc"] + PV_CHANNELS + ZERO_CHANNELS + AUX_COLUMNS
SAMPLE_INTERVAL = 10                 # seconds
WINDOW_SAMPLES = 60                 # nominal 10-minute block
MIN_NOISE_WINDOWS = 6
IRRADIANCE_PER_LSB = 15.625e-6 / 10 / 0.0252 * 1000  # nominal only
HAMPEL_WINDOW = 13
HAMPEL_FACTOR = 3.0
HAMPEL_MIN_LSB = 3.0
FLATLINE_SAMPLES = 60
REFERENCE_BRIGHTNESS = 1600          # LSB, not calibrated irradiance
REFERENCE_RANGE = 200                # LSB
MIN_PROJECTION = 0.25
LOW_SIGNAL = 20                      # LSB
LOW_DYNAMICS = 10                    # LSB
RESPONSE_RATIO = 0.05
MIN_REFERENCE_CHANNELS = 2
PERSISTENT_WINDOWS = 2


def sensor_metadata():
    """Return nominal sensor directions (not a verification of the wiring)."""
    directions = ["N", "NO", "O", "SO", "S", "SW", "W", "NW"]
    table = pd.DataFrame(index=PV_CHANNELS)
    table["Richtung"] = ["Zenit"] + directions + directions
    table["Neigung_deg"] = [0] + [45] * 8 + [90] * 8
    table["Azimut_deg"] = [np.nan] + list(range(0, 360, 45)) * 2
    return table


def read_csv(file_path):
    """Load the original CSV. Reject malformed rows instead of shifting fields."""
    with open(file_path, encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file, strict=True)
        header = next(reader, [])
        if not header or len(header) != len(set(header)):
            raise ValueError("CSV-Kopfzeile fehlt oder enthält doppelte Spalten.")
        for line_number, row in enumerate(reader, start=2):
            if row and len(row) != len(header):
                raise ValueError(f"CSV-Zeile {line_number}: falsche Feldanzahl.")
    return pd.read_csv(file_path, dtype=str, keep_default_na=False,
                       encoding="utf-8-sig")


# 1. Measurement campaign and time quality

def check_timestamps(raw_data):
    """Return unique usable UTC rows and a dictionary of time-quality metrics."""
    if raw_data.empty or "time_utc" not in raw_data:
        raise ValueError("Keine Messdaten oder keine Spalte time_utc.")

    data = raw_data.copy()
    timestamps = pd.to_datetime(data["time_utc"], utc=True,
                                format="%Y-%m-%dT%H:%M:%SZ", errors="coerce")
    valid_rows = data.loc[timestamps.notna()].copy()
    valid_rows["time_utc"] = timestamps.dropna()
    if valid_rows.empty:
        raise ValueError("Keine gültigen UTC-Zeitstempel.")

    # Identical retries may be removed; conflicting measurements may not.
    unique_rows = valid_rows.drop_duplicates()
    conflicts = unique_rows["time_utc"].duplicated(keep=False)
    conflict_times = unique_rows.loc[conflicts, "time_utc"].unique()
    all_times = pd.DatetimeIndex(valid_rows["time_utc"].unique()).sort_values()
    start = all_times[0]
    end = all_times[-1]
    duration = end - start
    expected_cycles = int(duration.total_seconds() // SAMPLE_INTERVAL) + 1
    grid = (all_times - start).total_seconds() % SAMPLE_INTERVAL == 0
    grid_times = all_times[grid]

    clean_data = unique_rows.loc[~conflicts].set_index("time_utc").sort_index()
    clean_data = clean_data.loc[clean_data.index.isin(grid_times)]
    intervals = grid_times.to_series().diff().dt.total_seconds()
    local_times = all_times.tz_convert("Europe/Zurich")

    summary = {
        "Messbeginn": start.tz_convert("Europe/Zurich"),
        "Messende": end.tz_convert("Europe/Zurich"),
        "Messdauer": duration,
        "Kalendertage_mit_Daten": local_times.normalize().nunique(),
        "CSV_Zeilen": len(raw_data),
        "CSV_Spalten": len(raw_data.columns),
        "Sollzyklen": expected_cycles,
        "Fehlende_Zyklen": expected_cycles - len(grid_times),
        "Zeitabdeckung_pct": 100 * len(grid_times) / expected_cycles,
        "Verwendbare_Zyklen": len(clean_data),
        "Ungültige_Zeitstempel": int(timestamps.isna().sum()),
        "Identische_Duplikate": len(valid_rows) - len(unique_rows),
        "Widersprüchliche_Zeitpunkte": len(conflict_times),
        "Ausserhalb_Zeitraster": int((~grid).sum()),
        "Rückwärtslaufende_Zeitstempel": int(timestamps.diff().dt.total_seconds().lt(0).sum()),
        "Median_Intervall_s": intervals.median(),
        "Max_Intervall_s": intervals.max(),
    }
    return clean_data, summary


# 2. Completeness and numerical validity

def validate_values(data, columns, minimum=None, maximum=None):
    """Separate missing and invalid values; keep valid negative PV signals."""
    fields = data.reindex(columns=columns)
    numbers = fields.apply(pd.to_numeric, errors="coerce").astype(float)
    missing = fields.isna() | fields.replace(r"^\s*$", np.nan, regex=True).isna()
    finite = np.isfinite(numbers)
    invalid = ~missing & (~finite | numbers.where(finite).mod(1).ne(0))
    if minimum is not None:
        invalid = invalid | (finite & numbers.lt(minimum))
    if maximum is not None:
        invalid = invalid | (finite & numbers.gt(maximum))
    return numbers.mask(missing | invalid).astype(float), missing, invalid


def check_auxiliary_data(data):
    """Check required auxiliary fields; J4 (t_frei_cC) is optional."""
    values, missing, invalid = validate_values(data, AUX_COLUMNS)
    invalid["lade_stat"] |= values["lade_stat"].notna() & ~values["lade_stat"].isin([0, 1])
    for column in ["i2c_fehler", "verloren"]:
        invalid[column] |= values[column].lt(0)
    values = values.mask(invalid)
    return {
        "Zusatzfelder_fehlend": int(missing.sum().sum()),
        "Zusatzfelder_ungültig": int(invalid.sum().sum()),
        # Counters since reset, NOT total errors in the entire campaign.
        "Max_I2C_Fehlerzähler": values["i2c_fehler"].max(),
        "Max_Pufferverlustzähler": values["verloren"].max(),
    }


# 3. Descriptive channel statistics

def channel_statistics(pv_data):
    """Describe measured signals, including channels with documented faults."""
    return pd.DataFrame({
        "Messwerte": pv_data.count(),
        "Minimum_LSB": pv_data.min(),
        "Maximum_LSB": pv_data.max(),
        "Mittelwert_LSB": pv_data.mean(),
        "Median_LSB": pv_data.median(),
        "Standardabweichung_LSB": pv_data.std(),
        "Q05_LSB": pv_data.quantile(0.05),
        "Q95_LSB": pv_data.quantile(0.95),
        "Negative_Werte": pv_data.lt(0).sum(),
    })


# 4. Darkness and noise

def calculate_solar_position(timestamps, latitude, longitude):
    """Optional helper; requires pvlib. Coordinates must be supplied by the user."""
    import pvlib
    position = pvlib.solarposition.get_solarposition(timestamps, latitude, longitude)
    return position[["elevation", "azimuth"]]


def continuous_segments(timestamps):
    """Start a new segment after each interruption in the 10-second grid."""
    intervals = timestamps.to_series().diff().dt.total_seconds()
    return intervals.ne(SAMPLE_INTERVAL).cumsum()


def window_labels(timestamps):
    """Non-overlapping windows, without crossing measurement gaps."""
    labels = pd.DataFrame(index=timestamps)
    labels["Segment"] = continuous_segments(timestamps)
    position = labels.groupby("Segment").cumcount()
    labels["Fenster"] = position // WINDOW_SAMPLES
    return labels


def window_statistics(values, labels):
    """Calculate statistics only for complete 60-sample windows."""
    groups = values.join(labels).groupby(["Segment", "Fenster"])
    full_windows = groups.size().eq(WINDOW_SAMPLES)
    full_index = full_windows[full_windows].index
    channels = groups[list(values.columns)]
    valid = channels.count().reindex(full_index).eq(WINDOW_SAMPLES)
    result = {}
    result["valid"] = valid
    result["std"] = channels.std().reindex(full_index).where(valid)
    result["median"] = channels.median().reindex(full_index).where(valid)
    result["min"] = channels.min().reindex(full_index).where(valid)
    result["range"] = (channels.max() - channels.min()).reindex(full_index).where(valid)
    return result


def pooled_noise(values):
    """RMS of the sample standard deviations of equally sized complete windows."""
    windows = window_statistics(values, window_labels(values.index))
    count = windows["std"].count()
    noise = np.sqrt(windows["std"].pow(2).mean())
    return noise.where(count >= MIN_NOISE_WINDOWS), count


def analyze_dark_signal(pv_data, solar_elevation):
    """Astronomical night is not a controlled dark laboratory measurement."""
    night = solar_elevation.reindex(pv_data.index).le(-18)
    dark_data = pv_data.loc[night]
    noise, count = pooled_noise(dark_data)
    return pd.DataFrame({
        "Nachtwerte": dark_data.count(),
        "Dunkelmittel_LSB": dark_data.mean(),
        "Dunkelstreuung_LSB": noise,
        "Dunkelfenster": count,
        "Rauschäquivalent_W_m2": noise * IRRADIANCE_PER_LSB,
    })


# 5. Electronic zero signal (OFF measurement, not residual PV offset)

def analyze_zero_signal(zero_data, known_faults):
    """Compare pooled zero-signal noise with the other channels."""
    noise, count = pooled_noise(zero_data)
    # Exclude channels with documented faults from the reference population.
    reference = noise.loc[~known_faults.any()].dropna()
    score = pd.Series(np.nan, index=zero_data.columns)
    if len(reference) >= 8:
        median = reference.median()
        mad = (reference - median).abs().median()
        if mad > 0:
            score = 0.6745 * (noise - median) / mad
    return pd.DataFrame({
        "Nullmedian_LSB": zero_data.median(),
        "Nullstreuung_LSB": noise,
        "Nullfenster": count,
        "Nullstreuung_Z_Score": score,
        "Nullstreuung_auffällig": score.gt(3.5),
    })


# 6. Channel problems

def detect_hampel(signal):
    """Flag local outliers in one continuous series; no replacement of values."""
    rolling = signal.rolling(HAMPEL_WINDOW, center=True)
    median = rolling.median()

    def median_absolute_deviation(window):
        return np.median(np.abs(window - np.median(window)))

    mad = rolling.apply(median_absolute_deviation, raw=True)
    threshold = (HAMPEL_FACTOR * 1.4826 * mad).clip(lower=HAMPEL_MIN_LSB)
    assessed = threshold.notna()
    flags = (signal - median).abs().gt(threshold)
    return flags, assessed


def detect_flatlines(signal):
    """Mark every sample in a constant run of at least 60 valid samples."""
    same_value = signal.notna() & signal.eq(signal.shift())
    run_number = (~same_value).cumsum()
    run_length = signal.groupby(run_number).transform("size")
    return signal.notna() & run_length.ge(FLATLINE_SAMPLES)


def analyze_temporal_signals(pv_data):
    """Run the two temporal checks separately in every continuous segment."""
    hampel = pd.DataFrame(False, index=pv_data.index, columns=pv_data.columns)
    assessed = hampel.copy()
    flatline = hampel.copy()
    segments = continuous_segments(pv_data.index)
    for _, segment in pv_data.groupby(segments):
        for channel in pv_data.columns:
            signal = segment[channel]
            flags, available = detect_hampel(signal)
            hampel.loc[segment.index, channel] = flags
            assessed.loc[segment.index, channel] = available
            flatline.loc[segment.index, channel] = detect_flatlines(signal)
    return hampel, assessed, flatline


def direct_projection(solar_position):
    """Cosine of incidence angle, clipped to the illuminated front side."""
    elevation = np.deg2rad(solar_position["elevation"])
    azimuth = np.deg2rad(solar_position["azimuth"])
    metadata = sensor_metadata()
    projection = pd.DataFrame(index=solar_position.index)
    for channel in PV_CHANNELS:
        tilt = np.deg2rad(metadata.loc[channel, "Neigung_deg"])
        direction = metadata.loc[channel, "Azimut_deg"]
        if channel == "ch00":
            factor = np.sin(elevation)
        else:
            factor = (np.sin(elevation) * np.cos(tilt)
                      + np.cos(elevation) * np.sin(tilt)
                      * np.cos(azimuth - np.deg2rad(direction)))
        projection[channel] = factor.clip(lower=0, upper=1)
    return projection


def neighbor_channels(channel):
    """Same tilt, at most 90 degrees of azimuth difference; exclude the target."""
    metadata = sensor_metadata()
    if channel == "ch00":
        return PV_CHANNELS[1:9]
    neighbors = []
    tilt = metadata.loc[channel, "Neigung_deg"]
    azimuth = metadata.loc[channel, "Azimut_deg"]
    for other in PV_CHANNELS[1:]:
        if other == channel or metadata.loc[other, "Neigung_deg"] != tilt:
            continue
        difference = abs(metadata.loc[other, "Azimut_deg"] - azimuth)
        distance = min(difference, 360 - difference)
        if distance <= 90:
            neighbors.append(other)
    return neighbors


def persistent_warnings(flags):
    """Mark runs of at least two consecutive warning windows in one segment."""
    segments = pd.Series(flags.index.get_level_values("Segment"), index=flags.index)
    windows = pd.Series(flags.index.get_level_values("Fenster"), index=flags.index)
    consecutive = segments.eq(segments.shift()) & windows.diff().eq(1)
    same_run = flags & flags.shift(fill_value=False) & consecutive
    run_number = (~same_run).cumsum()
    return flags & flags.groupby(run_number).transform("sum").ge(PERSISTENT_WINDOWS)


def analyze_signal_response(pv_data, solar_position, known_faults):
    """Exploratory optical check; assumes level, north-aligned device.

    Only bright, geometrically suitable neighbors are references. A low or
    nearly constant response may also result from shading, not a defect.
    """
    labels = window_labels(pv_data.index)
    stats = window_statistics(pv_data, labels)
    projection = window_statistics(direct_projection(solar_position), labels)
    index = stats["median"].index
    daylight = solar_position["elevation"].ge(0).rename("Tag")
    day_windows = daylight.to_frame().join(labels).groupby(["Segment", "Fenster"])["Tag"].all().reindex(index)
    faults = known_faults.join(labels).groupby(["Segment", "Fenster"])[PV_CHANNELS].any().reindex(index)
    absolute_q95 = pv_data.abs().join(labels).groupby(["Segment", "Fenster"])[PV_CHANNELS].quantile(0.95).reindex(index)
    assessed = pd.DataFrame(False, index=index, columns=PV_CHANNELS)
    low = assessed.copy()
    dynamic = assessed.copy()
    dynamic_assessed = assessed.copy()

    for channel in PV_CHANNELS:
        references = neighbor_channels(channel)
        suitable = (stats["valid"][references]
                    & projection["min"][references].ge(MIN_PROJECTION)
                    & stats["median"][references].ge(REFERENCE_BRIGHTNESS)
                    & ~faults[references])
        enough = suitable.sum(axis=1).ge(MIN_REFERENCE_CHANNELS)
        assessed[channel] = (day_windows & stats["valid"][channel]
                             & projection["min"][channel].ge(MIN_PROJECTION) & enough)
        low[channel] = assessed[channel] & absolute_q95[channel].le(LOW_SIGNAL)
        reference_ranges = stats["range"][references].where(suitable)
        reference_range = reference_ranges.median(axis=1)
        dynamic_assessed[channel] = (assessed[channel]
                                     & reference_range.ge(REFERENCE_RANGE)
                                     & reference_ranges.ge(REFERENCE_RANGE).sum(axis=1).ge(MIN_REFERENCE_CHANNELS))
        ratio = stats["range"][channel] / reference_range.where(reference_range > 0)
        dynamic[channel] = (dynamic_assessed[channel]
                            & stats["range"][channel].le(LOW_DYNAMICS)
                            & ratio.le(RESPONSE_RATIO))

    persistent = low.copy()
    for channel in PV_CHANNELS:
        persistent[channel] = (persistent_warnings(low[channel])
                               | persistent_warnings(dynamic[channel]))
    # Map window context to original timestamps, not individual proven errors.
    context = persistent.reindex(pd.MultiIndex.from_frame(labels), fill_value=False)
    context.index = pv_data.index
    return assessed, dynamic_assessed, low, dynamic, persistent, context


# 7. Documented faults, diagnostic summary and analysis mask

def mark_known_faults(pv_data, fault_periods=()):
    """Each entry: (channel, start UTC inclusive, end UTC exclusive).
    No pilot fault is automatically applied to a new CSV.
    """
    flags = pd.DataFrame(False, index=pv_data.index, columns=pv_data.columns)
    for channel, start, end in fault_periods:
        if channel not in flags.columns:
            raise ValueError(f"Unbekannter Fehlerkanal: {channel}")
        start = pd.to_datetime(start, utc=True)
        end = pd.to_datetime(end, utc=True)
        if pd.isna(start) or pd.isna(end) or end <= start:
            raise ValueError("Ungültiger Fehlerzeitraum.")
        flags.loc[(flags.index >= start) & (flags.index < end), channel] = True
    return flags


def analyze_data_quality(file_path, solar_position=None, orientation_confirmed=False,
                         fault_periods=(), latitude=None, longitude=None):
    """Main entry point. Returns ordinary data objects for later GUI use.

    Solar position is optional (UTC-indexed elevation/azimuth in degrees).
    If coordinates are given instead, pvlib calculates it. The optical check
    is disabled unless orientation_confirmed is True (level and north-aligned).
    """
    raw = read_csv(file_path)
    clean, system = check_timestamps(raw)
    if clean.empty:
        raise ValueError("Keine eindeutigen Messzyklen im 10-Sekunden-Raster.")
    system["Fehlende_Pflichtspalten"] = [c for c in REQUIRED_COLUMNS if c not in raw]
    system.update(check_auxiliary_data(clean))
    pv, missing, invalid = validate_values(clean, PV_CHANNELS, -65535, 65535)
    zero, zero_missing, zero_invalid = validate_values(clean, ZERO_CHANNELS, -32768, 32767)
    # Use matching PV channel names for the electronic diagnostic tables.
    zero.columns = PV_CHANNELS
    zero_missing.columns = PV_CHANNELS
    zero_invalid.columns = PV_CHANNELS
    known = mark_known_faults(pv, fault_periods)
    system["PV_fehlend"] = int(missing.sum().sum())
    system["PV_ungültig"] = int(invalid.sum().sum())
    system["Null_fehlend"] = int(zero_missing.sum().sum())
    system["Null_ungültig"] = int(zero_invalid.sum().sum())

    if solar_position is None and latitude is not None and longitude is not None:
        solar_position = calculate_solar_position(pv.index, latitude, longitude)
    if solar_position is None:
        solar_position = pd.DataFrame(np.nan, index=pv.index, columns=["elevation", "azimuth"])
    # Invalid or unavailable solar information must not create a diagnosis.
    if not solar_position.index.is_unique:
        raise ValueError("Sonnenposition: Zeitstempel müssen eindeutig sein.")
    solar_position = solar_position[["elevation", "azimuth"]].reindex(pv.index).copy()
    solar_position = solar_position.apply(pd.to_numeric, errors="coerce")
    elevation = solar_position["elevation"]
    azimuth = solar_position["azimuth"]
    solar_position["elevation"] = elevation.where(elevation.between(-90, 90))
    solar_position["azimuth"] = azimuth.where(azimuth.between(0, 360))
    if not orientation_confirmed:
        # Darkness still uses solar elevation; only spatial assessment is disabled.
        optical_position = solar_position.copy()
        optical_position["elevation"] = np.nan
        optical_position["azimuth"] = np.nan
    else:
        optical_position = solar_position

    system["Nachtzyklen"] = int(solar_position["elevation"].le(-18).sum())
    system["Zyklen_mit_Sonnenhöhe"] = int(solar_position["elevation"].notna().sum())
    system["Ausrichtung_bestätigt"] = bool(orientation_confirmed)
    statistics = channel_statistics(pv)
    dark = analyze_dark_signal(pv, solar_position["elevation"])
    zero_summary = analyze_zero_signal(zero, known)
    hampel, hampel_assessed, flatline = analyze_temporal_signals(pv)
    daylight = solar_position["elevation"].ge(0)
    flatline_day = flatline.where(daylight, axis=0, other=False)
    response, dynamic_assessed, low, dynamic, persistent, optical_context = analyze_signal_response(pv, optical_position, known)

    # This mask is a minimum data-quality check, not a calibration approval.
    # Warnings are NOT automatically deleted. Only invalid and documented faulty
    # measurements are excluded. Time conflicts were already excluded at import.
    analysis_mask = pv.notna() & ~known
    review_mask = analysis_mask & ~optical_context
    channels = sensor_metadata()
    channels["PV_fehlend"] = missing.sum()
    channels["PV_ungültig"] = invalid.sum()
    channels["Null_fehlend_oder_ungültig"] = (zero_missing | zero_invalid).sum()
    channels["PV_Abdeckung_pct"] = 100 * pv.count() / system["Sollzyklen"]
    channels["Hampel_Warnungen"] = hampel.sum()
    channels["Hampel_bewertbar"] = hampel_assessed.sum()
    channels["Flatline_Tag"] = flatline_day.sum()
    channels["Optik_bewertbare_Fenster"] = response.sum()
    channels["Optik_Dynamik_bewertbar"] = dynamic_assessed.sum()
    channels["Optik_persistente_Fenster"] = persistent.sum()
    channels["Dokumentierter_Defekt"] = known.any()
    channels["Nutzbar_pct"] = 100 * analysis_mask.sum() / system["Sollzyklen"]
    channels = channels.join(dark).join(zero_summary)
    channels["Diagnose"] = "Keine erkannte Auffälligkeit"

    for channel in PV_CHANNELS:
        row = channels.loc[channel]
        # A short headline for the GUI; the individual findings remain available.
        if row["Dokumentierter_Defekt"]:
            status = "Defekt dokumentiert"
        elif pv[channel].count() == 0 or row["PV_ungültig"] > 0 or row["PV_fehlend"] > 0:
            status = "PV-Datenproblem"
        elif row["Optik_persistente_Fenster"] > 0:
            status = "Optischer Prüfbedarf"
        elif row["Nullstreuung_auffällig"] or row["Null_fehlend_oder_ungültig"] > 0:
            status = "Nullsignal-Prüfbedarf"
        elif row["Flatline_Tag"] > 0 or low[channel].any() or dynamic[channel].any():
            status = "Signalhinweis"
        elif (row["Optik_bewertbare_Fenster"] == 0 or row["Optik_Dynamik_bewertbar"] == 0
              or row["Hampel_bewertbar"] == 0 or pd.isna(row["Dunkelstreuung_LSB"])
              or pd.isna(row["Nullstreuung_Z_Score"])):
            status = "Teilweise nicht bewertbar"
        elif row["Hampel_Warnungen"] > 0:
            status = "Lokale Signalhinweise"
        else:
            status = "Keine erkannte Auffälligkeit"
        channels.loc[channel, "Diagnose"] = status

    return {
        "system": system,
        "channels": channels,
        "statistics": statistics,
        "dark": dark,
        "zero_summary": zero_summary,
        "pv_data": pv,
        "zero_data": zero,
        "flags": {"missing": missing, "invalid": invalid, "hampel": hampel,
                  "hampel_assessed": hampel_assessed, "flatline": flatline,
                  "flatline_day": flatline_day, "known_fault": known,
                  "optical_context": optical_context, "zero_missing": zero_missing,
                  "zero_invalid": zero_invalid},
        "optical_windows": {"assessed": response, "dynamic_assessed": dynamic_assessed,
                            "low_signal": low, "low_dynamics": dynamic, "persistent": persistent},
        "analysis_mask": analysis_mask,
        "review_mask": review_mask,
    }
