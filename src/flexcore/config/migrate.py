"""Upgrade a saved spec to the current schema version.

Loading a spec already runs every migration it needs
(:data:`~flexcore.config.io.MIGRATIONS`); this writes the result back out, so a
config file can be upgraded once instead of on every load::

    python -m flexcore.config.migrate old.json              # print the upgraded spec
    python -m flexcore.config.migrate old.json -o new.json  # write it to a file
    python -m flexcore.config.migrate old.json -o old.json  # upgrade in place
"""

import argparse
import sys

from flexcore.config.io import dump_spec, dumps_spec, load_spec
from flexcore.exceptions import FlexConfigError


def main(argv=None) -> int:
    """Run the migration command.

    Args:
        argv: Command-line arguments without the program name; ``None`` reads
            ``sys.argv``.

    Returns:
        ``0`` on success, ``1`` if the spec can't be loaded or upgraded.
    """
    parser = argparse.ArgumentParser(
        prog="python -m flexcore.config.migrate",
        description="Upgrade a flex-pse spec to the current schema version. Each "
        "migration applied is reported as a warning on stderr.",
    )
    parser.add_argument(
        "source", help="The spec: a .json file, a .zip archive or a config folder."
    )
    parser.add_argument(
        "-o",
        "--output",
        help="Write the upgraded spec here, a .json file or a config folder; it "
        "may be the source itself. Relative paths inside the spec are kept as "
        "written, so keep the output beside the source. Default: print to stdout.",
    )
    args = parser.parse_args(argv)
    try:
        spec = load_spec(args.source)
        if args.output is None:
            sys.stdout.write(dumps_spec(spec) + "\n")
        else:
            dump_spec(spec, args.output)
    except FlexConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
