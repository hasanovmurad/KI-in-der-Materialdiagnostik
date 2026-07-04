from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf
import matplotlib.pyplot as plt
from scipy.signal import stft
from typing import Tuple # Wichtig fuer aeltere Python-Versionen (z.B. 3.8)

# Automatische Pfadfindung: Sucht den Ordner "data2026SoSe" genau dort, wo dieses Skript liegt.
# Das verhindert Fehler, falls jemand das Skript von einem anderen Ort aus startet.
DATA_DIR = Path(__file__).parent / "data2026SoSe"
FIGURES_DIR = Path(__file__).parent / "figures"
FIGURES_DIR.mkdir(exist_ok=True) # Erstellt den Ordner fuer die Bilder, falls er nicht existiert

# --- STFT-Parameter (WICHTIG FUER PRAESENTATION) ---
# Das Hann-Fenster blendet die Raender des Signal-Abschnitts weich aus, 
# um kuenstliche "Knicke" und damit falsche Frequenzen zu vermeiden (Spectral Leakage).
WINDOW = "hann"

# 2048 Samples entsprechen bei ~1.04 MHz Abtastrate etwa 1.97 ms Dauer.
# Das ist der perfekte Kompromiss: 
# - Frequenzaufloesung: fs / 2048 = ~508 Hz (fein genug fuer 1-200 kHz)
# - Zeitaufloesung: ~2 ms (schnell genug, um das Abklingen zu beobachten)
WINDOW_LENGTH = 2048

# Wir schieben das Fenster nur um 512 Samples weiter (also 75% des alten Fensters werden wiederverwendet).
# Das sorgt dafuer, dass das Bild (Spektrogramm) auf der Zeitachse sehr weich und lueckenlos wird.
WINDOW_HOP = WINDOW_LENGTH // 4   

# --- Konstanten ---
EPS = 1e-12   # Ein winziger Wert. Verhindert log(0), was das Skript zum Absturz bringen wuerde.
DYNAMIC_RANGE_DB = 60   # Wir schauen uns nur die obersten 60 dB an, der Rest ist Rauschen.

RECEIVERS = ["Ch1", "Ch2"]
SENSOR_LABEL = {"Wav3": "Wav3 (Sendesignal)", "Ch1": "Empfaenger Ch1", "Ch2": "Empfaenger Ch2"}
FREQ_MAX_KHZ = 250   # Obergrenze fuer die y-Achse der Plots


def metadata_from_filename(filename: str) -> dict:
    """
    Zerschneidet den Dateinamen anhand der Unterstriche und extrahiert die wichtigen Metadaten.
    Beispiel: Z01_Pos01_Crp1k_200k_001_time_00000_14_Ch1.wav
    """
    spec, _pos, _exc1, _exc2, mID, time, rID, _ch, sID = filename.replace(".wav", "").split("_")
    return {"spec": spec, "mID": mID, "time": time, "rID": rID, "sID": sID}


def load_signal_row(wav_path: Path) -> dict:
    """
    Liest eine einzelne Audio-Datei ein, fuehrt die Fourier-Transformation (STFT) durch 
    und packt alles (Rohdaten, Spektrum, Metadaten) in ein sauberes Dictionary (eine Zeile).
    """
    signal, sample_rate = sf.read(wav_path)
    
    # stft berechnet die 2D-Matrix des Schalls (Zeit vs. Frequenz)
    freqs, times, spectrum = stft(signal, fs=sample_rate,
                                  window=WINDOW, nperseg=WINDOW_LENGTH, noverlap=WINDOW_LENGTH - WINDOW_HOP)
    
    row = metadata_from_filename(wav_path.name)
    row["fn"] = wav_path.name
    row["sig"] = signal
    row["fs"] = sample_rate
    row["stft"] = {"f": freqs, "t": times, "Z": spectrum}
    return row


def plot_spectrograms_for_specimen(df: pd.DataFrame, specimen: str, vmin_db: float, vmax_db: float) -> None:
    """
    Zeichnet die 2D-Heatmaps. Wichtig: vmin_db und vmax_db zwingen alle Plots dazu, 
    die exakt gleiche Farbskala zu verwenden. Nur so ist Z01 mit Z05 objektiv vergleichbar!
    """
    sub = df[df["spec"] == specimen]
    rec_ids = sorted(sub["rID"].unique())
    sensor_ids = RECEIVERS

    fig, axes = plt.subplots(len(rec_ids), len(sensor_ids), figsize=(14, 6), sharex=True, sharey=True)
    mesh = None
    for i, rec_id in enumerate(rec_ids):
        for j, sensor_id in enumerate(sensor_ids):
            row = sub[(sub["rID"] == rec_id) & (sub["sID"] == sensor_id)].iloc[0]
            f, t, Z = row["stft"]["f"], row["stft"]["t"], row["stft"]["Z"]
            
            # Umrechnung der komplexen STFT-Werte in Dezibel (dB). 
            # Faktor 20 wird verwendet, da wir hier Amplituden (Schalldruck/Spannung) betrachten.
            magnitude_db = 20 * np.log10(np.abs(Z) + EPS)

            ax = axes[i, j]
            mesh = ax.pcolormesh(t * 1e3, f / 1e3, magnitude_db,
                                 shading="auto", cmap="magma", vmin=vmin_db, vmax=vmax_db)
            ax.set_ylim(0, FREQ_MAX_KHZ)
            ax.set_title(f"{SENSOR_LABEL[sensor_id]} – Aufnahme {int(rec_id)+1}", fontsize=9)
            if i == len(rec_ids) - 1:
                ax.set_xlabel("t [ms]")
            if j == 0:
                ax.set_ylabel("f [kHz]")

    fig.suptitle(f"Spektrogramme – Probe {specimen}")
    fig.tight_layout(rect=[0, 0, 0.93, 1])
    cbar_ax = fig.add_axes([0.945, 0.1, 0.012, 0.8])
    fig.colorbar(mesh, cax=cbar_ax, label="Magnitude [dB]")
    fig.savefig(FIGURES_DIR / f"spektrogramme_{specimen}.png", dpi=120)


def global_db_range(df: pd.DataFrame) -> Tuple[float, float]:
    """
    Sucht den absolut lautesten Wert uebers ganze Experiment, um eine faire, 
    einheitliche Farbskala fuer alle Plots zu definieren.
    """
    receivers = df[df["sID"].isin(["Ch1", "Ch2"])]
    vmax = max(20 * np.log10(np.abs(entry["Z"]) + EPS).max() for entry in receivers["stft"])
    return vmax - DYNAMIC_RANGE_DB, vmax


def plot_time_signals(df: pd.DataFrame) -> None:
    """Zeichnet die klassischen 1D-Wellenformen, um die Nachklingzeit zu zeigen."""
    specimens = sorted(df["spec"].unique())
    fig, axes = plt.subplots(len(specimens), 1, figsize=(12, 5), sharex=True, sharey=True)
    for ax, specimen in zip(axes, specimens):
        row = df[(df["spec"] == specimen) & (df["sID"] == "Ch1") & (df["rID"] == "00000")].iloc[0]
        time_ms = np.arange(len(row["sig"])) / row["fs"] * 1e3
        ax.plot(time_ms, row["sig"], lw=0.5)
        ax.set_title(f"Probe {specimen} – Empfaenger Ch1, Aufnahme 1")
        ax.set_ylabel("Amplitude [-]")
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel("t [ms]")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "zeitsignale_ch1.png", dpi=120)


def plot_excitation_signals(df: pd.DataFrame) -> None:
    """Plottet den Input (Wav3), um zu beweisen, dass die Testbedingungen identisch waren."""
    sub = df[(df["sID"] == "Wav3") & (df["rID"] == "00000")].sort_values("spec")
    fig, axes = plt.subplots(len(sub), 1, figsize=(12, 4), sharex=True, sharey=True)
    for ax, (_, row) in zip(axes, sub.iterrows()):
        time_ms = np.arange(len(row["sig"])) / row["fs"] * 1e3
        ax.plot(time_ms, row["sig"], lw=0.5)
        ax.set_title(f"Probe {row['spec']} – Wav3 (Sendesignal)")
        ax.set_ylabel("Amplitude [-]")
        ax.set_xlim(0, 5)   # Wir zoomen stark rein, da der Chirp extrem kurz ist
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel("t [ms]")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "sendesignal_wav3.png", dpi=120)


def mean_power_db(stft_entries) -> float:
    """
    Berechnet die durchschnittliche Energie des gesamten Signals.
    Hier wird quadriert (** 2) und mit 10 multipliziert, weil Leistung (Power) gemessen wird.
    """
    powers = [np.mean(np.abs(entry["Z"]) ** 2) for entry in stft_entries]
    return 10 * np.log10(np.mean(powers))


# === HAUPTPROGRAMM ===

# 1. Daten laden und strukturiert ablegen
rows = [load_signal_row(wav) for wav in sorted(DATA_DIR.rglob("*.wav"))]
df = pd.DataFrame(rows)
print("--- Geladene Signale ---")
print(df[["fn", "spec", "mID", "rID", "sID"]].to_string(index=False))

# 2. Visuelle Analyse (Plots erstellen und speichern)
vmin_db, vmax_db = global_db_range(df)
for specimen in sorted(df["spec"].unique()):
    plot_spectrograms_for_specimen(df, specimen, vmin_db, vmax_db)

plot_time_signals(df)
plot_excitation_signals(df)

# 3. Mathematische Analyse (Energie-Auswertung in der Konsole)
print("\nMittlere spektrale Leistung (dB) – Empfaenger Ch1, Ch2:")
for specimen in sorted(df["spec"].unique()):
    for sensor_id in ["Ch1", "Ch2"]:
        sub = df[(df["spec"] == specimen) & (df["sID"] == sensor_id)]
        print(f"  {specimen} {sensor_id}: {mean_power_db(sub['stft']):6.2f} dB")

# Zeigt alle generierten Diagramme am Ende an
plt.show()