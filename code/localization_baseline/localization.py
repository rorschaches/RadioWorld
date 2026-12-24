"""Run the RadioWorld localization baseline. See the task README for GZS inputs."""
if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from run_all import main
    main("localization")
