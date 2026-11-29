"""Command-line entry points for original dt=0.1 Figure reproduction."""
import argparse
from pathlib import Path
from .simulation import load_config, run


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/figure_panels.json'))
    parser.add_argument('--panels', nargs='+', choices=list('DEFGHI'), default=list('DEFGHI'))
    parser.add_argument('--output', type=Path, required=True, help='New output directory; existing directories are preserved.')
    parser.add_argument('--grid-size', type=int, help='Default 50; smaller values are for smoke checks only.')
    parser.add_argument('--control-pv-stim-input', type=float, help='Confirmed original i_pv for panel F.')
    parser.add_argument('--seizure-pv-stim-input', type=float, help='Confirmed original i_pv for panel I.')
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        if args.grid_size is not None:
            config['grid_size'] = args.grid_size
        for panel, value in (('F', args.control_pv_stim_input), ('I', args.seizure_pv_stim_input)):
            if value is not None:
                config['panels'][panel]['i_pv'] = value
                config['panels'][panel]['input_provenance'] = 'PV input supplied explicitly by caller; confirm against Figure source.'
        run(config, args.panels, args.output)
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        parser.error(str(error))
    print(f'Results saved: {args.output.resolve()}')


if __name__ == '__main__':
    main()
