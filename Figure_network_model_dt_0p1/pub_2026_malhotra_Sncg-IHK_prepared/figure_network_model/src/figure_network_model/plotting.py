"""Mean-PYR Figure heatmaps at the original dt=0.1 only."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def _axes_labels(ax):
    ax.set_xlabel(r'|$w_{PV\rightarrow CCK}$|')
    ax.set_ylabel(r'|$w_{CCK\rightarrow PYR}$|')
    ax.set_ylim(0, .12)
    ax.set_yticks(np.arange(0, .1201, .02))
    ax.tick_params(axis='x', labelrotation=45)


def export_panel(panel, settings, activity, x, y, directory):
    """Export one original dt=0.1 Figure heatmap with one colourbar."""
    plt.rcParams.update({'font.family': 'DejaVu Sans'})
    directory = Path(directory)
    mode, condition = settings['mode'], settings['condition']
    low, high = (5.5, 7.2) if mode == 'Control' else (10, 25)
    fig, ax = plt.subplots(figsize=(6, 5.2), layout='constrained')
    mesh = ax.pcolormesh(np.abs(x), np.abs(y), activity.T, cmap='viridis', vmin=low, vmax=high, shading='auto')
    ax.set_title(f'{panel}  {mode} — {condition}\ndt = 0.1')
    _axes_labels(ax)
    colorbar = fig.colorbar(mesh, ax=ax, label='Mean PYR activity')
    colorbar.set_ticks([5.5, 6, 6.5, 7, 7.2] if mode == 'Control' else [10, 15, 20, 25])
    for suffix in ('png', 'svg'):
        fig.savefig(directory / f'panel_{panel}_heatmap.{suffix}', dpi=140)
    plt.close(fig)
