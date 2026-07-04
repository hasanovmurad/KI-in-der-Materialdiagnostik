# Seminaraufgabe 1 – Ergebnisse & Präsentationsleitfaden

## 1. Setup & Datengrundlage
- **Datensatz:** 2 Proben (Z01, Z05), je 2 Aufnahmen, 3 Kanäle (Ch1, Ch2 Empfänger, Wav3 Sendesignal).
- **Anregung:** Ultraschall-Chirp 1–200 kHz.
- **Abtastrate (fs):** ≈ 1.04 MHz, Dauer pro Signal: ~100 ms.
- **Methodik:** Automatisierte Verarbeitung der `.wav` Dateien in ein Pandas-Dataframe zur strukturierten Signalanalyse und Spektrogramm-Erstellung.

## 2. Parameter-Wahl für die STFT (Wichtig für Fachdiskussion)
Um aussagekräftige Spektrogramme zu erzeugen, wurden folgende Parameter bewusst gewählt:
* **Fensterfunktion (Hann-Fenster):** Blendet die Ränder der Signalabschnitte weich aus. Dies verhindert "Spectral Leakage" 
(künstliche Frequenzartefakte durch harte Schnittkanten im Signal).
* **Fensterlänge (nperseg = 2048):** Ein idealer Trade-off. Bei fs = 1.04 MHz entsprechen 2048 Samples einer Zeitauflösung von **~1.97 ms**. 
Dies liefert eine Frequenzauflösung von **~508 Hz**. Da das Signal 100 ms dauert, sind 2 ms schnelle "Schnappschüsse" perfekt, um das Abklingen sauber 
zu dokumentieren.
* **Overlap (75% / 512 Samples Hop-Size):** Durch die hohe Überlappung wird das Spektrogramm auf der Zeitachse "flüssig". 
Es stellt sicher, dass kurze, transiente (vorübergehende) Energieänderungen im Material nicht zwischen zwei Rechenfenstern verloren gehen.

## 3. Vorabkontrolle (Die Kontrollvariable)
Zunächst wurde Wav3 (Sendesignal) analysiert (`figures/sendesignal_wav3.png`). 
**Ergebnis:** Das Eingangssignal ist für Z01 und Z05 in Form, Dauer (~0.2 ms Chirp) und Amplitude absolut deckungsgleich. 
**Fazit:** Jegliche beobachteten Unterschiede an den Empfängern stammen definitiv aus der inneren Struktur der Proben und nicht aus Schwankungen des Messaufbaus.

## 4. Beobachtungen & Messwerte
| Probe | Mittl. Leistung Ch1 | Mittl. Leistung Ch2 | Nachklingzeit (Zeitsignal) |
|-------|---------------------|---------------------|----------------------------|
| **Z01** | −62.7 dB            | −61.1 dB            | ~60 ms                     |
| **Z05** | −65.9 dB            | −64.1 dB            | ~30 ms                     |

* **Energieverlust:** Z05 zeigt konstant eine um **~3 dB** geringere Empfangsenergie als Z01.
* **Spektrogramm-Vergleich:** Da im Skript eine absolute, globale Farbskala für alle Plots erzwungen wurde (`global_db_range`), 
ist der optische Vergleich beweiskräftig. Bei Z05 bricht die Energie (besonders unter 50 kHz) massiv und abrupt ab, während Z01 ein langes "Nachleuchten" zeigt.
* **Zeitbereich:** Die Signaleinhüllende im 1D-Plot (`zeitsignale_ch1.png`) bestätigt das schnelle Sterben des Signals bei Z05.

## 5. Physikalische Interpretation & Entscheidung
**Entscheidung: Z05 ist das defekte Zahnrad, Z01 ist in Ordnung.**

**Wissenschaftliche Begründung:**
1. **Halbierung der Leistung:** Ein Abfall von 3 dB auf der logarithmischen Skala bedeutet physikalisch eine exakte **Halbierung der akustischen Signalleistung**.
 Ein derart massiver Verlust ist kein Rauschen, sondern deutet auf eine massive Störung der Wellenausbreitung hin.
2. **Materialdämpfung durch Defekte:** Ein intaktes Metallgitter (Z01) leitet Ultraschall hervorragend, wodurch die Welle im Bauteil lange hin- und herwandert 
(geringe Dämpfung, lange Nachklingzeit von 60 ms). 
3. **Das Riss-Verhalten:** Ein Riss, Lunker oder Fertigungsfehler in Z05 wirkt als mechanische Barriere. Die Ultraschallwelle wird an der Fehlstelle gestreut und 
durch innere Reibung absorbiert (hohe Dämpfung). Dies erklärt zweifelsfrei, warum das Signal bei Z05 bereits nach 30 ms "tot" ist 
und weniger Energie die Sensoren erreicht.