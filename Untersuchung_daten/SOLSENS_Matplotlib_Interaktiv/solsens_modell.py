"""Pilotdaten und Hybridmodell aus SOLSENS 13. Winkel in Grad, Bestrahlungsstärke in W/m²."""
from pathlib import Path
from importlib.util import find_spec
import numpy as np
import pandas as pd
from pvlib.solarposition import get_solarposition
from pvlib.irradiance import get_extra_radiation

pilotname = "20261128_Altstattan_StGallen.CSV"
#pilotname = "/home/emrahtek/Schreibtisch/CodeLab/SOLSENS_VISUALISIERUNG/Rohdaten/20261201_Landquart_Weiherstrasse_SYNTHETISCH_7Tage.CSV"
# Für andere Messläufe Pfad und Standort anpassen.
basis = Path(__file__).resolve().parent
pfade = [basis / pilotname, basis / "Rohdaten" / pilotname]
csv_pfad = next((pfad for pfad in pfade if pfad.is_file()), pfade[0])
breite, laenge = 47.383, 9.550
zeitzone = "Europe/Zurich"
kanaele = [f"ch{i:02d}" for i in range(17)]
richtungen = ["N", "NO", "O", "SO", "S", "SW", "W", "NW"]
azimut = np.array([0] + list(range(0, 360, 45)) * 2)
neigung = np.array([0] + [45] * 8 + [90] * 8)
faktor = 15.625e-6 / 10 / 25.2e-3 * 1000   # W/m² je LSB
fehlerzeiten = ()
if csv_pfad.name in (pilotname, "13-" + pilotname):
    fehlerzeiten = (("ch03", "2026-11-27T23:00:00Z", "2026-11-29T23:00:00Z"),)

def lade_counts(pfad, fehlerzeiten):
    """Geprüfte Differenzwerte. Falls vorhanden, hat das Projektmodul Vorrang."""
    if not pfad.is_file():
        raise FileNotFoundError(f"Bitte CSV neben das Notebook legen oder csv_pfad anpassen: {pfad}")
    if find_spec("datenqualitaet_V2") is not None:
        from datenqualitaet_V2 import analyze_data_quality
        bericht = analyze_data_quality(pfad, fault_periods=fehlerzeiten)
        print("Qualitätsmaske aus datenqualitaet_V2")
        return bericht["pv_data"].where(bericht["analysis_mask"]).reindex(columns=kanaele).sort_index()

    # Eigenständiger Import nach Notebook 05: identische Wiederholungen entfernen.
    roh = pd.read_csv(pfad)
    roh["time_utc"] = pd.to_datetime(roh["time_utc"], utc=True, errors="raise")
    roh = roh.drop_duplicates().set_index("time_utc").sort_index()
    if roh.empty or roh.index.hasnans or roh.index.has_duplicates:
        raise ValueError("Zeitachse leer, unvollständig oder mit widersprüchlichen Duplikaten.")
    takte = pd.date_range(roh.index.min(), roh.index.max(), freq="10s")
    if not roh.index.isin(takte).all():
        raise ValueError("Messzeiten ausserhalb des 10-s-Takts. Zeitbasis prüfen.")
    counts = roh.reindex(columns=kanaele).apply(pd.to_numeric, errors="coerce")
    counts = counts.where(counts.abs() <= 65535)
    for kanal, beginn, ende in fehlerzeiten:
        counts.loc[(counts.index >= beginn) & (counts.index < ende), kanal] = np.nan
    print("Qualitätsregeln aus Notebook 05 | Aufgezeichnete Zyklen:", len(roh),
          "| Fehlende Zyklen:", len(takte) - len(roh))
    return counts   # Fehlende Zyklen tragen bei der Fensterzählung keine Stimme bei.


albedo = 0.20

def poa_faktoren(alpha, beta, z, sonnenazimut):
    """Koeffizienten vor DNI und DHI nach Einsetzen der horizontalen Bilanz."""
    a, b = np.radians(alpha), np.radians(beta)
    zenit = np.radians(z)
    cos_z = max(0., np.cos(zenit))
    direkt = np.maximum(0, np.cos(b) * cos_z
                        + np.sin(b) * np.sin(zenit) * np.cos(a - np.radians(sonnenazimut)))
    boden = albedo * (1 - np.cos(b)) / 2
    return direkt + boden * cos_z, (1 + np.cos(b)) / 2 + boden


def fouriermatrix(alpha):
    a = np.radians(np.atleast_1d(alpha))
    return np.column_stack([np.ones_like(a), np.cos(a), np.sin(a), np.cos(2*a), np.sin(2*a)])


def passe_modell_an(werte, z, sonnenazimut, dni_extra):
    """Ein Fit pro Zeitfenster, ausschliesslich aus gleichzeitig gültigen Messungen."""
    gut = np.isfinite(werte)
    if not gut[0] or any(gut[neigung == ring].sum() < 6 for ring in (45, 90)):
        return None
    f1, f2 = poa_faktoren(azimut, neigung, z, sonnenazimut)
    # Kandidatenreihenfolge und Grenzen wie in Notebook 13.
    dni, dhi = np.meshgrid(np.arange(0, dni_extra, 10.), np.arange(0, 1501, 10.))
    fehler = np.zeros_like(dni)
    for j in np.flatnonzero(gut):
        fehler += (dni * f1[j] + dhi * f2[j] - werte[j]) ** 2
    i = np.argmin(fehler)
    dni, dhi = dni.flat[i], dhi.flat[i]
    residuen = werte - (dni * f1 + dhi * f2)
    koeff = {}
    for ring in (45, 90):
        auswahl = gut & (neigung == ring)
        matrix = fouriermatrix(azimut[auswahl])
        p, _, rang, _ = np.linalg.lstsq(matrix, residuen[auswahl], rcond=None)
        if rang < 5:
            return None
        koeff[ring] = p
    return dict(dni=dni, dhi=dhi, z=z, sonnenazimut=sonnenazimut,
                r0=residuen[0], koeff=koeff)


def modellwerte(modell, alpha, beta):
    """Liefert POA, Residuenkorrektur und unbeschnittene Summe in W/m²."""
    a, b = np.broadcast_arrays(np.asarray(alpha, float) % 360, np.asarray(beta, float))
    if not (np.isfinite(a).all() and ((b >= 0) & (b <= 90)).all()):
        raise ValueError("Winkel prüfen. Zulässig sind endliche Azimute und Neigungen von 0 bis 90°.")
    f1, f2 = poa_faktoren(a, b, modell["z"], modell["sonnenazimut"])
    poa = modell["dni"] * f1 + modell["dhi"] * f2
    matrix = fouriermatrix(a.ravel())
    r45, r90 = [(matrix @ modell["koeff"][ring]).reshape(a.shape) for ring in (45, 90)]
    w = (b - 45) / 45
    korrektur = np.where(b <= 45, modell["r0"] + b/45 * (r45 - modell["r0"]),
                         r45 + w * (r90 - r45))
    return poa, korrektur, poa + korrektur


def tagesdaten(messtag="2026-11-29"):
    counts = lade_counts(csv_pfad, fehlerzeiten)
    messung = (counts * faktor).tz_convert("UTC")
    sonne_roh = get_solarposition(messung.index, breite, laenge)
    tag = sonne_roh["elevation"] >= 0
    tageswerte = messung.where(tag, axis=0).resample("5min")
    fenster = tageswerte.mean().where(tageswerte.count() >= 24)
    fenster = fenster.loc[tag.resample("5min").sum() == 30]
    fenster.index = (fenster.index + pd.Timedelta("150s")).tz_convert(zeitzone)
    sonne = get_solarposition(fenster.index, breite, laenge)
    fenster = fenster.loc[sonne["elevation"] >= 0]
    if not fenster.notna().any().any():
        raise ValueError("Keine auswertbaren Tagesmessungen mit der geforderten Abdeckung.")
    sonne = sonne.loc[fenster.index]
    zeiten = fenster.index
    print(f"{len(zeiten)} Tagesfenster · {fenster.notna().any().sum()} von 17 Kanälen mit Messwerten")
    print(f"Nominaler Umrechnungsfaktor: {faktor:.8f} W/m² je LSB")

    alpha_gitter, beta_gitter = np.meshgrid(np.arange(0, 360, 5), np.arange(0, 91, 5))
    modelle = []
    rohfelder = np.full((len(zeiten), *alpha_gitter.shape), np.nan)
    extra = np.asarray(get_extra_radiation(zeiten))
    for i, t in enumerate(zeiten):
        modell = passe_modell_an(fenster.loc[t].to_numpy(), sonne.at[t, "apparent_zenith"],
                                 sonne.at[t, "azimuth"], extra[i])
        modelle.append(modell)
        if modell is not None:
            rohfelder[i] = modellwerte(modell, alpha_gitter, beta_gitter)[2]
            np.testing.assert_allclose(rohfelder[i, 0], fenster.at[t, "ch00"], atol=1e-9)
            np.testing.assert_allclose(modellwerte(modell, 0, [0, 45, 90])[2],
                                       modellwerte(modell, 360, [0, 45, 90])[2])

    anzeigefelder = np.maximum(0, rohfelder)
    modell_ok = np.array([m is not None for m in modelle])

    tag_ok = (zeiten.strftime("%Y-%m-%d") == messtag) & modell_ok
    if not tag_ok.any():
        raise ValueError("Keine gemeinsamen Mess- und Modellfenster am gewählten Tag.")
    werte = anzeigefelder[tag_ok]
    referenz = fenster.loc[tag_ok,"ch00"].to_numpy()
    # Alle Orientierungen haben dieselbe Zeitabdeckung. Kein Überbrücken fehlender Fenster.
    summen = np.cumsum(werte, axis=0) * (5 / 60 / 1000)
    referenzsumme = np.cumsum(referenz) * (5 / 60 / 1000)
    return zeiten[tag_ok], werte, summen, referenz, referenzsumme
