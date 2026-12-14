"""Run the Base or Complete geolocation demo through trajectory decoding."""

import argparse
import json
from pathlib import Path

import yaml

from pangeo_fish.demo import DemoConfig, DemoRun, describe_choices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, help="Base or Complete YAML settings (see notebooks/)"
    )
    parser.add_argument(
        "--list-choices",
        action="store_true",
        help="print every setting that is a choice, with its allowed values, and exit",
    )
    parser.add_argument(
        "--output-root", help="override scratch_root from the YAML file"
    )
    parser.add_argument(
        "--summary", type=Path, help="write a JSON summary of the decoded tracks"
    )
    parser.add_argument(
        "--report",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="write the figures and the video of the run in its files folder "
        "(<project>-files/<tag>/<experiment>); overrides report in the YAML file",
    )
    args = parser.parse_args()
    if args.list_choices:
        print(describe_choices())
        return
    if args.config is None:
        parser.error("--config is required (or use --list-choices)")

    try:
        settings = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        if not isinstance(settings, dict):
            raise ValueError("The YAML must contain a mapping of demo settings")
        config = DemoConfig(**settings)
        if args.output_root is not None:
            config.scratch_root = args.output_root
        if args.report is not None:
            config.report = args.report
        demo = DemoRun(config)
    except (OSError, TypeError, ValueError, ImportError, yaml.YAMLError) as error:
        parser.error(str(error))

    # Dask's threaded scheduler runs inside the process allocated by Slurm or CI.
    import dask

    with dask.config.set(scheduler="threads"):
        root, trajectories = demo.run()
    tracks = {str(track.id): len(track.df) for track in trajectories.trajectories}
    shortest = min(tracks.values(), default=0)
    if set(tracks) != set(config.track_modes) or shortest < config.min_track_points:
        raise RuntimeError(
            f"Expected decoded trajectories for {config.track_modes!r}, "
            f"each with at least {config.min_track_points} points"
        )
    summary = {
        "variant": config.variant,
        "tag_name": config.tag_name,
        "run": root,
        "tracks": tracks,
    }
    if demo.report_folder:
        summary["report"] = demo.report_folder
    if args.summary:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Decoded {config.tag_name}: {tracks} in {root}", flush=True)
    if demo.report_folder:
        print(f"Figures and video in {demo.report_folder}", flush=True)


if __name__ == "__main__":
    main()
