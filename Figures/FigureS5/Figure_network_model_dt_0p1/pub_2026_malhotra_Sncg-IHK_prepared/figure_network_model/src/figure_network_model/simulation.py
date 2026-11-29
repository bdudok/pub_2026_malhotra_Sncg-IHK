"""Generate only the selected original dt=0.1 Figure panels."""
import json
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
from .model import sweep, REFERENCE_DT, REFERENCE_SAMPLES


def load_config(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def run(config, panels, output_dir):
    """Validate Figure inputs, preserve existing results, and export each panel."""
    if not panels or len(set(panels)) != len(panels):
        raise ValueError('Choose distinct Figure panels.')
    for panel in panels:
        if panel not in config['panels']:
            raise ValueError(f'Unknown panel: {panel}')
        for name in ('i_pyr', 'i_cck', 'i_pv'):
            value = config['panels'][panel].get(name)
            if value is None or not np.isfinite(value):
                raise ValueError(f'Panel {panel} requires its original {name}; no value is guessed.')
    size = config['grid_size']
    if not isinstance(size, int) or size < 2:
        raise ValueError('grid_size must be an integer of at least two.')
    x = np.linspace(*config['weights_pv_cck'], size)
    y = np.linspace(*config['weights_cck_pyr'], size)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Connection ranges must be finite.')
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    from .plotting import export_panel
    for panel in panels:
        settings = config['panels'][panel]
        activity = sweep(x, y, settings['i_pyr'], settings['i_cck'], settings['i_pv'], config['seed'])
        if not np.isfinite(activity).all():
            raise ValueError(f'Nonfinite results for panel {panel}')
        np.savez_compressed(output_dir / f'panel_{panel}_data.npz', mean_pyr_activity=activity,
                            dt=REFERENCE_DT, weights_pv_cck=x, weights_cck_pyr=y,
                            observation_times=np.arange(REFERENCE_SAMPLES)*REFERENCE_DT, seed=config['seed'])
        export_panel(panel, settings, activity, x, y, output_dir)
        print(f'Panel {panel} saved', flush=True)
    manifest = {'dt': REFERENCE_DT, 'samples': REFERENCE_SAMPLES, 'panels': panels,
                'configuration': config, 'created_utc': datetime.now(timezone.utc).isoformat()}
    (output_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return output_dir
