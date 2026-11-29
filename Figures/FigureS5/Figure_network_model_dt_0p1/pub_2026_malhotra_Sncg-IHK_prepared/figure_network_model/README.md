# Figure network model — original dt = 0.1

This package contains only the six mean-PYR weight heatmaps discussed for Figure panels D–I. The time step is fixed at **0.1**. The original indexed stimulus, five-sample delay, noise placement and 100-sample average are preserved.

| Panel | Network | Condition | Status |
|---|---|---|---|
| D | Control | NO Stim | Runnable; CCK baseline inferred from source comments |
| E | Control | CCK/CB₁ BC Stim | Runnable |
| F | Control | PV IN Stim | Requires original stimulated PV input |
| G | Seizure | NO Stim | Runnable; CCK baseline inferred from source comments |
| H | Seizure | CCK/CB₁ BC Stim | Runnable |
| I | Seizure | PV IN Stim | Requires original stimulated PV input |

## Run

From this directory:

```bash
python -m pip install -e '.[fast,notebook]'
figure-network-model --panels D E G H --output outputs/figure_dt_0p1
```

Alternatively open `notebooks/figure_panels.ipynb`. It runs and displays only the original dt=0.1 panels. Output directories must be new; existing results are preserved.

To include all six panels, enter confirmed F/I `i_pv` values in `configs/figure_panels.json`, then omit `--panels`. CLI overrides are also available as `--control-pv-stim-input` and `--seizure-pv-stim-input`. No stimulation values are guessed.

## Outputs

Each panel produces one PNG, one SVG and an NPZ containing the mean-PYR map, connection weights, sample times, seed and dt. `manifest.json` records the full configuration. Colour limits are 5.5–7.2 for Control and 10–24 for Seizure; numerical data retain values outside those colour limits. The y-axis spans 0–0.12 and each plot has one colourbar.

The original random seed was not recorded. A documented seed makes these runs reproducible, but exact historical noise cannot be replayed. The NO Stim CCK baseline is inferred and should be confirmed against the Figure source.

## Files

- `model.py`: original three-population equations, with BiC omitted because its connections are zero for these panels.
- `simulation.py`, `plotting.py`, `cli.py`: run, save and plot selected panels.
- `configs/figure_panels.json`: Figure inputs and weight ranges.
- `notebooks/figure_panels.ipynb`: Figure workflow.
- [Protocol](docs/protocol.md), [source provenance](docs/source_provenance.json), [validation](docs/validation.md).

Retain the repository's existing license when integrating this package.

## Recovered original PV stimulation plots

`reference_figures/Control_PVStim_Network.svg` and `reference_figures/Seizure_PVStim_Network.svg` are recovered original exports for F/I. They are provided unchanged as references; their underlying numeric maps and original stimulation inputs were not recovered. The notebook displays these originals alongside the four reproducible panels.
