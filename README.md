Code and source data for the Malhotra et al 2026 paper "Targeted cannabinoid receptor knockdown enhances the efficacy of GABAergic inhibition for closed-loop optogenetic seizure control"

Also available: [10.5281/zenodo.24662756](https://zenodo.org/records/24662756)

Related Dandiset: [DANDI:002101](https://dandiarchive.org/dandiset/002101/)

## Contents

| Folder | Contents |
| --- | --- |
| `Figures/Figure1` … `Figure5` | One folder per result shown in the figure (see below) |
| `Figures/FigureS5/Figure_network_model_dt_0p1` | Network model of Fig. S5: code, configuration and outputs (see its `README.md`) |
| `Figures/publication.json` | Each result with its figure, panel, script and statistics |
| `LNCM-lib` | Copy of the analysis library [LNCM-lib](https://github.com/bdudok/LNCM-lib) (commit `cb736d0`), without its git history, with `use_baserow` off (see [Running the scripts](#running-the-scripts)) |

## Results

Each result folder (`Figures/<figure>/<result>/`) contains:

| File | Contents |
| --- | --- |
| `<result>.html` | Report: figures, data tables, statistics and sessions on one page |
| `manifest.json` | Script, commits of the code, parameters, statistical tests, list of the contents |
| `figures/` | Panels as PNG and SVG |
| `data/` | Tables behind the panels |
| `stats/` | Statistics output |
| `inputs/` | Tables the analysis reads besides the sessions (if any) |
| `script/` | The analysis script (and plot script) as it was run |
| `sessions.feather`, `mice.feather` | Sessions and animals used |

| Figure | Panel | Result |
| --- | --- | --- |
| 1 | E | `Sncg2P_SeizureAverageBySessionQC` |
| 1 | F | `Sncg2P_SeizureResponseQC` |
| 1 | G | `Sncg2P_SpikeRateSortedQC` (curves), `Sncg2P_SpikeRateSortedMixedQC` (slopes) |
| 2 | E | `ClosedLoop_SzDuration_Sncg` |
| 3 | D | `ECB_IHK_example_BL6-47_171_550` |
| 3 | E, F | `ECB_IHK_GECO_eCB_xcorr` |
| 4 | B | `CB1immuno_ratio_boxplot` |
| 4 | C–E | `CRISPR_WIN_oeIPSP` |
| 5 | C | `ClosedLoop_CB1immuno_ratio_boxplot` |
| 5 | E | `ClosedLoop_SzDuration_Sncg_Cnr1` |
| 5 | H | `ClosedLoop_SzDuration_Dlx_Rosa` |
| 5 | K | `ClosedLoop_SzDuration_Dlx_Cnr1` |
| 5 | M | `ClosedLoop_EffectSizeModels` |

## Running the scripts

The scripts import only LNCM-lib and installed packages. To rerun a result:

1. Download the NWB files of the paper's sessions.
2. Open the analysis script in the result's `script/` folder (not the `_plot` script).
3. Add `use_nwb=r'<folder of the NWB files>'` to its `AnalysisResult(...)` call.
4. Run the script.

The new result is saved in `<result>/rerun/Results/<result>`. Results without imaging sessions (Fig. 2, 4B, 5) need step 3 too; any folder can be given. Install the environment as described in `LNCM-lib/installation.md` (Python 3.11, built with uv from `LNCM-lib/pyproject.toml` and `uv.lock`). The LNCM-lib commit each result was made with is in its `manifest.json`; it can differ from the copy here.

In the lab, the results read the sex, strain, date of birth and first surgery of the animals (`mice.feather`) from the lab database (Baserow), which can be reached only from the BCM network. In the copy here, `use_baserow` is `false` in `LNCM-lib/envs/site_config.json`, so a rerun doesn't contact the database: the animal fields that are not in `sessions.feather` are left empty in the rerun's `mice.feather`. The statistics don't use them, and the saved `mice.feather` files in this repo have them.

## Opening a session

To work with a session outside the scripts, unpack its NWB file into a processed session folder and open it with `ImagingSession`:

```python
from NWB_converter.NWBImagingSession import NWBImagingSession
from Proc2P.Analysis.ImagingSession import ImagingSession

NWBImagingSession.unpack(r'<NWB file>', r'<output folder>', '<session prefix>')
session = ImagingSession(r'<output folder>', '<session prefix>', tag='<ROI set>')
```

The session prefix and the ROI sets of each session are listed in `sessions.feather` and `manifest.json` (`session_log`) of the results that use it.
