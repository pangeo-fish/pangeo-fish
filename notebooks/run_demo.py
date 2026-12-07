"""Run the Base or Complete geolocation demo through trajectory decoding."""

import argparse
import json
from pathlib import Path

import yaml

from pangeo_fish.demo import DemoConfig, DemoRun


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", required=True, type=Path, help="Base or Complete YAML settings"
    )
    parser.add_argument(
        "--output-root", help="override scratch_root from the YAML file"
    )
    parser.add_argument(
        "--summary", type=Path, help="write a JSON summary of the decoded tracks"
    )
    args = parser.parse_args()

    try:
        settings = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        if not isinstance(settings, dict):
            raise ValueError("The YAML must contain a mapping of demo settings")
        config = DemoConfig(**settings)
        if args.output_root is not None:
            config.scratch_root = args.output_root
        demo = DemoRun(config)
    except (OSError, TypeError, ValueError, ImportError, yaml.YAMLError) as error:
        parser.error(str(error))

    # Dask's threaded scheduler runs inside the process allocated by Slurm or CI.
    import dask

    with dask.config.set(scheduler="threads"):
        root, trajectories = demo.run()
    tracks = {str(track.id): len(track.df) for track in trajectories.trajectories}
    if set(tracks) != set(config.track_modes) or min(tracks.values(), default=0) < 2:
        raise RuntimeError(f"Expected decoded trajectories for {config.track_modes!r}")
    summary = {
        "variant": config.variant,
        "tag_name": config.tag_name,
        "run": root,
        "tracks": tracks,
    }
    if args.summary:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Decoded {config.tag_name}: {tracks} in {root}", flush=True)


if __name__ == "__main__":
    main()
