"""
Aufgabe 2 - Explorative Analyse der ZfP-Daten von Zahnraedern
=============================================================

Ziel: Aus den Ultraschall-Messsignalen von fuenf Zahnraedern (Z01-Z05) pro Signal
einen Merkmalvektor berechnen, diesen mit der Hauptkomponentenanalyse (PCA) auf
zwei Dimensionen reduzieren und die Datenpunkte in Streudiagrammen darstellen -
einmal nach Probe eingefaerbt und einmal nach Zustand (0 = beschaedigt, 1 = gut).

Ablauf (folgt dem Vorgehen aus der Vorlesung "KI in der Materialdiagnostik"):
  1. Signale laden und im Dataframe ablegen (Konventionen aus Aufgabe 1, Punkt 2).
  2. Primaere Merkmalanalyse: pro Signal einen Merkmalvektor berechnen.
  3. Sekundaeranalyse: Merkmale standardisieren und per PCA die Dimension reduzieren.
  4. Jeden Datenpunkt im 2D-Diagramm darstellen (Beschriftung Z01-Z05).
  5. Jeden Datenpunkt im 2D-Diagramm darstellen (Beschriftung 0 / 1).
  6. Ergebnisse fuer die Diskussion in der Konsole zusammenfassen.
"""

from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import soundfile as sf
import matplotlib.pyplot as plt
from scipy.signal import stft
from scipy.stats import kurtosis, skew
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# ---------------------------------------------------------------------------
# Pfade
# ---------------------------------------------------------------------------
# Wir suchen die Daten automatisch im Unterordner "data" neben dem Skript.
# So laeuft das Skript egal, aus welchem Verzeichnis es gestartet wird.
DATA_DIR = Path(__file__).parent / "data"
FIGURES_DIR = Path(__file__).parent / "figures"
FIGURES_DIR.mkdir(exist_ok=True)   # Bilderordner anlegen, falls noch nicht vorhanden

# ---------------------------------------------------------------------------
# STFT-Parameter (identisch zu Aufgabe 1, damit die Auswertung vergleichbar bleibt)
# ---------------------------------------------------------------------------
# Das Hann-Fenster blendet die Raender jedes Abschnitts weich aus und verhindert
# damit kuenstliche Frequenzen durch harte Schnittkanten (Spectral Leakage).
WINDOW = "hann"

# 2048 Abtastwerte entsprechen bei fs ~ 1.04 MHz etwa 2 ms pro Fenster.
# Das ist ein guter Kompromiss: Frequenzaufloesung ~509 Hz und gleichzeitig fein
# genug auf der Zeitachse, um das Abklingen des Signals zu erfassen.
WINDOW_LENGTH = 2048
WINDOW_HOP = WINDOW_LENGTH // 4        # 75 % Ueberlappung -> glatte Zeitachse

# ---------------------------------------------------------------------------
# Konstanten fuer die Merkmalberechnung
# ---------------------------------------------------------------------------
EPS = 1e-12                            # winziger Wert, verhindert log(0)
DECAY_THRESHOLD_DB = -20.0             # Schwelle fuer die Nachklingzeit (Abfall um 20 dB)

# Frequenzbaender (in Hz), in denen wir den Energieanteil messen.
# Der Anregungs-Chirp reicht bis rund 200 kHz, darum vier Baender bis 260 kHz.
FREQUENCY_BANDS_HZ = [(0, 50e3), (50e3, 100e3), (100e3, 150e3), (150e3, 260e3)]

# Bekannte Empfaengerkanaele (zwei Empfaenger laut README).
RECEIVERS = ["Ch1", "Ch2"]

# ---------------------------------------------------------------------------
# Zustands-Kennzeichnung der Proben (Ground Truth)
# ---------------------------------------------------------------------------
# 1 = Zahnrad in Ordnung, 0 = Zahnrad beschaedigt.
#
# Z01 (gut) und Z05 (defekt) sind aus Aufgabe 1 bekannt und dort ueber die
# Ultraschall-Daempfung eindeutig belegt worden. Z02, Z03 und Z04 liegen im
# Merkmalraum klar bei Z01 (gleiche Energie, gleiche Nachklingzeit, gleicher
# spektraler Schwerpunkt) und werden deshalb als intakt eingestuft. Z05 faellt
# als einziges Rad deutlich heraus. Falls vom Betreuer andere Klassen vorgegeben
# werden, kann man sie hier einfach anpassen.
DAMAGE_STATE: Dict[str, int] = {
    "Z01": 1,   # gut  (Referenz aus Aufgabe 1)
    "Z02": 1,   # gut
    "Z03": 1,   # gut
    "Z04": 1,   # gut
    "Z05": 0,   # beschaedigt (Referenz aus Aufgabe 1)
}
STATE_LABEL = {0: "beschaedigt", 1: "gut"}

# ---------------------------------------------------------------------------
# 1. Daten laden
# ---------------------------------------------------------------------------
def metadata_from_filename(filename: str) -> dict:
    """
    Zerlegt den Dateinamen an den Unterstrichen und holt die Metadaten heraus.
    Aufbau (wie in Aufgabe 1): <spec>_<pos>_RC2_75k_<mID>_<time>_<rID>_14_<sID>.wav
    Beispiel: Z01_Pos00_RC2_75k_0000_1307031427_00000_14_Ch1.wav
    """
    spec, _pos, _exc1, _exc2, mID, time, rID, _ch, sID = filename.replace(".wav", "").split("_")
    return {"spec": spec, "mID": mID, "time": time, "rID": rID, "sID": sID}

def load_signal_row(wav_path: Path) -> dict:
    """
    Liest eine einzelne wav-Datei ein, berechnet die Kurzzeit-FFT (STFT) und
    legt alles in einer Zeile (Dictionary) ab. Die Spalten folgen Aufgabe 1:
    'fn', 'sig', 'spec', 'mID', 'time', 'rID', 'sID' und 'stft'.
    """
    signal, sample_rate = sf.read(wav_path)
    freqs, times, spectrum = stft(
        signal, fs=sample_rate,
        window=WINDOW, nperseg=WINDOW_LENGTH, noverlap=WINDOW_LENGTH - WINDOW_HOP,
    )
    row = metadata_from_filename(wav_path.name)
    row["fn"] = wav_path.name
    row["sig"] = signal
    row["fs"] = sample_rate
    # Bei 440 Signalen wird das STFT-Spektrum als complex64 gespeichert.
    # Das halbiert den Speicherbedarf und reicht fuer die Auswertung voellig aus.
    row["stft"] = {"f": freqs, "t": times, "Z": spectrum.astype(np.complex64)}
    return row

# ---------------------------------------------------------------------------
# 2. Merkmalanalyse
# ---------------------------------------------------------------------------
# Pro Signal berechnen wir einen Merkmalvektor aus drei Gruppen:
#   - Zeitbereich   (Amplitude, Form des Signals)
#   - Frequenzbereich (Lage und Verteilung der Energie im Spektrum)
#   - Daempfung     (wie schnell klingt das Signal ab?)
# Die Klarnamen dienen spaeter zur Beschriftung der Diagramme.
FEATURE_LABELS: Dict[str, str] = {
    "rms":               "Effektivwert (RMS)",
    "scheitelwert":      "Scheitelwert",
    "scheitelfaktor":    "Scheitelfaktor",
    "woelbung":          "Woelbung (Kurtosis)",
    "schiefe":           "Schiefe",
    "nulldurchgangsrate": "Nulldurchgangsrate",
    "log_energie":       "log. Gesamtenergie",
    "schwerpunkt_khz":   "spektraler Schwerpunkt",
    "bandbreite_khz":    "spektrale Bandbreite",
    "abfallfreq_khz":    "spektrale Abfallfrequenz",
    "flachheit":         "spektrale Flachheit",
    "dom_frequenz_khz":  "dominante Frequenz",
    "band_0_50":         "Energieanteil 0-50 kHz",
    "band_50_100":       "Energieanteil 50-100 kHz",
    "band_100_150":      "Energieanteil 100-150 kHz",
    "band_150_260":      "Energieanteil 150-260 kHz",
    "mittl_leistung_db": "mittlere Leistung [dB]",
    "nachklingzeit_ms":  "Nachklingzeit (-20 dB)",
    "abklingsteigung":   "Abklingsteigung",
}
FEATURE_KEYS: List[str] = list(FEATURE_LABELS.keys())

def extract_features(row: dict) -> Dict[str, float]:
    """
    Berechnet den Merkmalvektor fuer ein Signal. Wir nutzen das bereits
    gespeicherte STFT-Spektrum wieder, statt es noch einmal zu berechnen.
    """
    x = np.asarray(row["sig"], dtype=np.float64)
    fs = row["fs"]
    f = row["stft"]["f"]
    t = row["stft"]["t"]
    Z = row["stft"]["Z"].astype(np.complex64)
    # --- Zeitbereich -------------------------------------------------------
    rms = float(np.sqrt(np.mean(x ** 2) + EPS))      # Effektivwert
    peak = float(np.max(np.abs(x)) + EPS)            # groesster Ausschlag
    crest = peak / rms                               # Scheitelfaktor (spitz vs. gleichmaessig)
    woelbung = float(kurtosis(x))                    # 4. Moment: Spitzigkeit der Verteilung
    schiefe = float(skew(x))                         # 3. Moment: Asymmetrie
    zcr = float(np.mean(np.abs(np.diff(np.sign(x)))) / 2)  # Nulldurchgangsrate
    log_energie = float(np.log10(np.sum(x ** 2) + EPS))    # Gesamtenergie (logarithmisch)
    # --- Frequenzbereich (aus dem mittleren Leistungsspektrum) -------------
    power = np.abs(Z) ** 2                            # Leistungs-Spektrogramm
    mean_power_spectrum = power.mean(axis=1) + EPS    # ueber die Zeit gemittelt
    p_norm = mean_power_spectrum / mean_power_spectrum.sum()
    schwerpunkt = float(np.sum(f * p_norm))                       # spektraler Schwerpunkt
    bandbreite = float(np.sqrt(np.sum(((f - schwerpunkt) ** 2) * p_norm)))  # Streuung um den Schwerpunkt
    abfallfreq = float(f[np.searchsorted(np.cumsum(p_norm), 0.85)])         # 85 %-Abfallfrequenz
    flachheit = float(np.exp(np.mean(np.log(mean_power_spectrum))) / np.mean(mean_power_spectrum))
    dom_frequenz = float(f[np.argmax(mean_power_spectrum)])       # staerkste Frequenz
    mittl_leistung_db = float(10 * np.log10(power.mean() + EPS))  # mittlere Leistung in dB
    # Energieanteil in den vier Frequenzbaendern
    band_anteile = []
    for low, high in FREQUENCY_BANDS_HZ:
        mask = (f >= low) & (f < high)
        band_anteile.append(float(mean_power_spectrum[mask].sum() / mean_power_spectrum.sum()))
    # --- Daempfung / Abklingverhalten --------------------------------------
    # Energie pro Zeitfenster -> daraus die Einhuellende des Abklingens.
    frame_energy = power.sum(axis=0) + EPS
    frame_energy_db = 10 * np.log10(frame_energy / frame_energy.max())
    peak_index = int(np.argmax(frame_energy))
    # Nachklingzeit: Zeit vom Maximum bis das Signal um 20 dB abgefallen ist.
    below = np.where(frame_energy_db[peak_index:] < DECAY_THRESHOLD_DB)[0]
    if below.size:
        nachklingzeit_ms = float((t[peak_index + below[0]] - t[peak_index]) * 1e3)
    else:
        nachklingzeit_ms = float((t[-1] - t[peak_index]) * 1e3)
    # Abklingsteigung: Geradensteigung des log. Energieverlaufs nach dem Maximum.
    segment = frame_energy_db[peak_index:]
    segment_t = t[peak_index:] * 1e3
    abklingsteigung = float(np.polyfit(segment_t, segment, 1)[0]) if segment.size > 2 else 0.0
    return {
        "rms": rms,
        "scheitelwert": peak,
        "scheitelfaktor": crest,
        "woelbung": woelbung,
        "schiefe": schiefe,
        "nulldurchgangsrate": zcr,
        "log_energie": log_energie,
        "schwerpunkt_khz": schwerpunkt / 1e3,
        "bandbreite_khz": bandbreite / 1e3,
        "abfallfreq_khz": abfallfreq / 1e3,
        "flachheit": flachheit,
        "dom_frequenz_khz": dom_frequenz / 1e3,
        "band_0_50": band_anteile[0],
        "band_50_100": band_anteile[1],
        "band_100_150": band_anteile[2],
        "band_150_260": band_anteile[3],
        "mittl_leistung_db": mittl_leistung_db,
        "nachklingzeit_ms": nachklingzeit_ms,
        "abklingsteigung": abklingsteigung,
    }

# ---------------------------------------------------------------------------
# 3. Sekundaeranalyse: Standardisierung + PCA
# ---------------------------------------------------------------------------
def run_pca(df: pd.DataFrame) -> Tuple[np.ndarray, PCA]:
    """
    Standardisiert die Merkmale (Mittelwert 0, Standardabweichung 1) und fuehrt
    die Hauptkomponentenanalyse durch. Die Standardisierung ist wichtig, weil die
    Merkmale sehr unterschiedliche Einheiten und Wertebereiche haben - sonst
    wuerden grosse Zahlen (z. B. Frequenzen) die PCA dominieren.
    """
    X = df[FEATURE_KEYS].to_numpy(dtype=np.float64)
    X_standardisiert = StandardScaler().fit_transform(X)
    pca = PCA()
    scores = pca.fit_transform(X_standardisiert)
    return scores, pca

# ---------------------------------------------------------------------------
# 4. + 5. Visualisierung
# ---------------------------------------------------------------------------
# Feste Farben, damit die Proben in allen Diagrammen gleich aussehen.
SPECIMEN_COLORS = {
    "Z01": "#1f77b4", "Z02": "#2ca02c", "Z03": "#9467bd",
    "Z04": "#ff7f0e", "Z05": "#d62728",
}
STATE_COLORS = {1: "#2a9d8f", 0: "#e63946"}   # gut = gruen, beschaedigt = rot

def _axis_labels(pca: PCA) -> Tuple[str, str]:
    """Erzeugt Achsenbeschriftungen inkl. erklaerter Varianz in Prozent."""
    pc1 = pca.explained_variance_ratio_[0] * 100
    pc2 = pca.explained_variance_ratio_[1] * 100
    return f"Hauptkomponente 1 ({pc1:.1f} %)", f"Hauptkomponente 2 ({pc2:.1f} %)"

def plot_scree(pca: PCA) -> None:
    """Zeigt, wie viel Varianz jede Hauptkomponente erklaert (Hilfe fuer die Diskussion)."""
    ratio = pca.explained_variance_ratio_[:10]
    komponenten = np.arange(1, len(ratio) + 1)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(komponenten, ratio * 100, color="#4c72b0", alpha=0.85, label="einzeln")
    ax.plot(komponenten, np.cumsum(ratio) * 100, "o-", color="#c44e52", label="kumuliert")
    ax.set_xlabel("Hauptkomponente")
    ax.set_ylabel("erklaerte Varianz [%]")
    ax.set_title("Erklaerte Varianz der Hauptkomponenten")
    ax.set_xticks(komponenten)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "pca_erklaerte_varianz.png", dpi=130)
    plt.close(fig)

def plot_pca_by_specimen(df: pd.DataFrame, scores: np.ndarray, pca: PCA) -> None:
    """Streudiagramm: jeder Punkt ein Signal, eingefaerbt nach Probe Z01-Z05."""
    xlabel, ylabel = _axis_labels(pca)
    fig, ax = plt.subplots(figsize=(9, 7))
    for spec in sorted(df["spec"].unique()):
        mask = (df["spec"] == spec).to_numpy()
        ax.scatter(scores[mask, 0], scores[mask, 1],
                   s=28, alpha=0.7, color=SPECIMEN_COLORS.get(spec, "gray"),
                   edgecolor="white", linewidth=0.3, label=spec)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title("PCA der Signal-Merkmale - nach Probe")
    ax.grid(True, alpha=0.3)
    ax.legend(title="Probe", loc="best")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "pca_proben.png", dpi=130)
    plt.close(fig)

def plot_pca_by_state(df: pd.DataFrame, scores: np.ndarray, pca: PCA) -> None:
    """Streudiagramm: jeder Punkt ein Signal, eingefaerbt nach Zustand 0/1."""
    xlabel, ylabel = _axis_labels(pca)
    fig, ax = plt.subplots(figsize=(9, 7))

    for state in [1, 0]:   # erst gut, dann beschaedigt
        mask = (df["zustand"] == state).to_numpy()
        ax.scatter(scores[mask, 0], scores[mask, 1],
                   s=28, alpha=0.7, color=STATE_COLORS[state],
                   edgecolor="white", linewidth=0.3,
                   label=f"{state} = {STATE_LABEL[state]}")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title("PCA der Signal-Merkmale - nach Zustand (0 = beschaedigt, 1 = gut)")
    ax.grid(True, alpha=0.3)
    ax.legend(title="Zustand", loc="best")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "pca_zustand.png", dpi=130)
    plt.close(fig)

def plot_loadings(pca: PCA) -> None:
    """
    Zeigt, welche Merkmale die ersten beiden Hauptkomponenten am staerksten
    praegen. Gut fuer die Diskussion: man sieht, welche physikalischen Groessen
    die Proben trennen.
    """
    load1 = pca.components_[0]
    load2 = pca.components_[1]
    labels = [FEATURE_LABELS[k] for k in FEATURE_KEYS]
    y = np.arange(len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(13, 7), sharey=True)
    for ax, load, title in zip(axes, [load1, load2], ["Hauptkomponente 1", "Hauptkomponente 2"]):
        colors = ["#4c72b0" if v >= 0 else "#c44e52" for v in load]
        ax.barh(y, load, color=colors, alpha=0.85)
        ax.set_title(f"Merkmalbeitrag - {title}")
        ax.set_xlabel("Gewicht (Ladung)")
        ax.axvline(0, color="black", linewidth=0.6)
        ax.grid(True, axis="x", alpha=0.3)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "pca_merkmalbeitrag.png", dpi=130)
    plt.close(fig)

# ---------------------------------------------------------------------------
# Hauptprogramm
# ---------------------------------------------------------------------------
def main() -> None:
    # 1. Alle Signale einlesen und Dataframe aufbauen
    wav_files = sorted(DATA_DIR.rglob("*.wav"))
    if not wav_files:
        raise FileNotFoundError(
            f"Keine wav-Dateien unter {DATA_DIR} gefunden. "
            f"Bitte die Ordner Z01 ... Z05 in den Ordner 'data' legen."
        )
    print(f"Lade {len(wav_files)} Signale aus {DATA_DIR} ...")
    df = pd.DataFrame([load_signal_row(w) for w in wav_files])
    # 2. Merkmalanalyse: pro Signal den Merkmalvektor berechnen und anhaengen
    features = pd.DataFrame([extract_features(row) for _, row in df.iterrows()])
    df = pd.concat([df.reset_index(drop=True), features], axis=1)
    # Zustand (0/1) aus der Tabelle oben zuordnen
    df["zustand"] = df["spec"].map(DAMAGE_STATE)
    print("\n--- Uebersicht der geladenen Signale (erste Zeilen) ---")
    print(df[["fn", "spec", "mID", "rID", "sID", "zustand"]].head(8).to_string(index=False))
    print(f"\nSignale je Probe: {df['spec'].value_counts().sort_index().to_dict()}")
    # 3. Standardisierung + PCA
    scores, pca = run_pca(df)
    print("\n--- PCA ---")
    print("erklaerte Varianz je Komponente (%):",
          np.round(pca.explained_variance_ratio_[:5] * 100, 1))
    print("kumuliert (%):",
          np.round(np.cumsum(pca.explained_variance_ratio_[:5]) * 100, 1))
    # 4. + 5. Diagramme erzeugen
    plot_scree(pca)
    plot_pca_by_specimen(df, scores, pca)
    plot_pca_by_state(df, scores, pca)
    plot_loadings(pca)
    print(f"\nDiagramme gespeichert in: {FIGURES_DIR}")
    # 6. Kurze Zusammenfassung fuer die Diskussion
    df["_pc1"] = scores[:, 0]
    df["_pc2"] = scores[:, 1]
    print("\n--- Lage der Proben im PCA-Raum (Mittelwerte) ---")
    for spec in sorted(df["spec"].unique()):
        sub = df[df["spec"] == spec]
        print(f"  {spec} ({STATE_LABEL[DAMAGE_STATE[spec]]:11s}): "
              f"PC1 = {sub['_pc1'].mean():6.2f}, PC2 = {sub['_pc2'].mean():6.2f}, "
              f"Nachklingzeit = {sub['nachklingzeit_ms'].mean():5.1f} ms, "
              f"mittl. Leistung = {sub['mittl_leistung_db'].mean():6.1f} dB")

if __name__ == "__main__":
    main()