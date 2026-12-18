<div align="center" markdown="1">

<img src="notebooks/assets/logos/MoorGrunFE_Logo_High_Res.png" alt="MoorGrünFE" width="160"/>

# MoorGrünFE auf CODE-DE-Lab

**Fernerkundungs-Workflows für das Moormonitoring**<br>
*Bodenfeuchte, Evapotranspiration und Grundwasserdynamik von Moorgrünland aus Copernicus- und
Landsat-Daten, direkt in der Cloud verarbeitet.*

</div>

> **English summary.** Cloud workflows from the MoorGrünFE project (ZALF, funded by BfN) for
> monitoring peatland grassland on the German Earth-observation platform CODE-DE-Lab. Two worked
> examples for the Paulinenaue site: Sentinel-2 OPTRAM soil moisture compared with groundwater
> levels, and actual evapotranspiration (Landsat, CLMS) alongside groundwater levels. The
> notebooks are in German. Groundwater data are not included. Code: MIT licence; notebooks,
> figures and text: CC BY 4.0 (third-party material excluded, see `LICENSE`).

## Ziel

Im Vorhaben MoorGrünFE wurden ausgewählte Verarbeitungsschritte auf die nationale
Erdbeobachtungsplattform [CODE-DE-Lab](https://code-de.org) übertragen, damit Behörden und
andere Anwender sie nutzen können. Die Satellitendaten werden dort verarbeitet, wo sie
gespeichert sind; ein Download entfällt. Die Workflows sind modular aufgebaut und als
Ausgangspunkt für eigene Untersuchungsgebiete gedacht.

## Anwendungsbeispiele

| Beispiel | Status | Ansehen | Notebook |
|---|---|---|---|
| Sentinel-2 OPTRAM: oberflächennahe Bodenfeuchte vs. Grundwasserflurabstand, Paulinenaue (2015–2026) | ✅ geprüft | [HTML](https://krausechristopher.github.io/moorgruenfe-code-de-lab-public/notebooks/Sentinel-2_OPTRAM_Paulinenaue_Beispiel.html) | [.ipynb](notebooks/Sentinel-2_OPTRAM_Paulinenaue_Beispiel.ipynb) |
| Evapotranspiration (Landsat, CLMS) und Grundwasserflurabstand, Paulinenaue | ✅ geprüft | [HTML](https://krausechristopher.github.io/moorgruenfe-code-de-lab-public/notebooks/ETa_vs_WTD_Paulinenaue_Beispiel.html) | [.ipynb](notebooks/ETa_vs_WTD_Paulinenaue_Beispiel.ipynb) |
| Sentinel-1 | 🛠️ Notebook in Vorbereitung | – | – |

## Inhalt

```
src/moorgruenfe/      Python-Paket: Szenensuche (STAC), Lesen aus EODATA, Szenen-Cache,
                      Wolkenmaske, Indizes, OPTRAM-Trapez, Workflows und Abbildungen
notebooks/            Anwendungsbeispiele (.ipynb) und ihre HTML-Exporte
notebooks/assets/     Logo und Schemata
pixi.toml, pixi.lock  Umgebung (linux-64, Python 3.14)
pyproject.toml        Paketdefinition
LICENSE               Lizenzen (MIT, CC BY 4.0) und Drittinhalte
```

## Installation

Voraussetzung: [pixi](https://pixi.sh) auf Linux (x86-64), z. B. auf einer CODE-DE-Lab-VM.

```bash
git clone https://github.com/krausechristopher/moorgruenfe-code-de-lab-public.git
cd moorgruenfe-code-de-lab-public
pixi install --locked      # Umgebung aus dem Lockfile, Paket als editable install
pixi run jupyter lab
```

Per SSH klonen:

```bash
git clone git@github.com:krausechristopher/moorgruenfe-code-de-lab-public.git
```

## Daten

Die Notebooks lassen sich ohne eigene Daten ansehen, aber nicht neu ausführen.

| Daten | Quelle | Im Repository |
|---|---|---|
| Sentinel-2 L2A | CDSE-STAC-Suche, Lesen aus dem EODATA-Archiv (Mount `/eodata` oder S3) | nein |
| CLMS ETa (300 m, Dekaden) | EODATA-Archiv | nein |
| Landsat ETa | USGS-Bestellung (ESPA), Ausschnitte für das Gebiet | nein |
| Grundwasserflurabstand (WTD) Paulinenaue | ZALF, nicht öffentlich | nein |
| Gebietsgrenzen, OPTRAM-Parametertabellen | eigene Ableitungen | nein |

Für den EODATA-Zugriff über S3 wird ein Profil `eodata` in `~/.aws/credentials` erwartet.
Die Notebooks erwarten eigene Daten unter `/data/work/moorgruenfe/data`, Caches liegen unter
`/data/scratch`.

## Zitieren

Bitte über [`CITATION.cff`](CITATION.cff) zitieren (auf GitHub: „Cite this repository“).

Autorinnen und Autoren: Christopher Krause, Lena Krupp, Simon Seyfried, Claas Nendel,
Gohar Ghazaryan (Leibniz-Zentrum für Agrarlandschaftsforschung (ZALF) e. V.).

## Lizenz

Rechteinhaber: Leibniz-Zentrum für Agrarlandschaftsforschung (ZALF) e. V. Details in [`LICENSE`](LICENSE).

- Code (`src/`, `scripts/`): [MIT-Lizenz](https://opensource.org/license/mit)
- Notebooks, HTML-Exporte, Abbildungen und Texte: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.de)
- Ausgenommen, mit eigenen Bedingungen: Copernicus-Daten, GADM-Grenzen (nur nicht-kommerzielle
  Nutzung), die Schemata nach Ghazaryan et al. (2024) und das MoorGrünFE-Logo.

*License: code under MIT; notebooks, HTML exports, figures and text under CC BY 4.0; third-party
material excluded (see `LICENSE`).*

## Förderung

Diese Veröffentlichung entstand im Vorhaben „MoorGrünFE“ (FKZ 3522NK0300; Laufzeit
01.11.2022 bis 31.08.2026) und wurde gefördert durch das Bundesamt für Naturschutz (BfN) mit
Mitteln des Bundesministeriums für Umwelt, Klimaschutz, Naturschutz und nukleare Sicherheit
(BMUKN) im Aktionsprogramm Natürlicher Klimaschutz aufgrund eines Beschlusses des Deutschen
Bundestages.

## Kontakt

Leibniz-Zentrum für Agrarlandschaftsforschung (ZALF) e. V., Programmbereich 4
„Simulations- und Datenwissenschaften“, Eberswalder Straße 84, 15374 Müncheberg

- Vorhaben: Gohar Ghazaryan, gohar.ghazaryan@zalf.de
- CODE-DE-Lab und Code: Christopher Krause, christopher.krause@zalf.de
