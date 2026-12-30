"""Launch GAP on a single GPU."""
if __package__:
    from .serve_gpus import main
else:
    from serve_gpus import main


if __name__ == "__main__":
    raise SystemExit(main("single_gpu"))
