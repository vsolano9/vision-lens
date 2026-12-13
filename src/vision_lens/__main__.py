"""`vision-lens serve` runs the MCP server, `vision-lens fetch-models` installs the text model, every other command is
the command line (`vision-lens look shot.png`)."""
import sys


def main(argv=None):
    args = sys.argv[1:] if argv is None else list(argv)
    if args[:1] == ["serve"]:
        if len(args) > 1:
            sys.exit("usage: vision-lens serve  (stdio MCP server; settings come from VISION_LENS_* environment variables)")
        from .server import main as serve
        return serve()
    if args[:1] == ["fetch-models"]:
        from .fetch_models import main as fetch
        sys.exit(fetch(args[1:]))
    if args[:1] in (["--version"], ["-V"]):
        from . import __version__
        print(f"vision-lens {__version__}")
        return None
    from .lens import main as cli
    return cli(args)


if __name__ == "__main__":
    main()
