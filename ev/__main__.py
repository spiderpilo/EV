"""`python -m ev` — starts EV; `python -m ev coding ...` runs the coding-agent harness;
`python -m ev terminal` is typed chat (same as the EV-terminal command)."""
import sys


def _run() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "coding":
        # Imported lazily: the harness must not pull in torch/audio/vision.
        from ev.coding.cli import main
        return main(sys.argv[2:])

    if len(sys.argv) > 1 and sys.argv[1] == "terminal":
        from ev.terminal import main
        del sys.argv[1]
        return main()

    from ev.main import main
    main()
    return 0


if __name__ == "__main__":
    raise SystemExit(_run())
