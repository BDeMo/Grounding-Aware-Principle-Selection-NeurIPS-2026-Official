"""Launch GAP on multiple GPUs within a host."""
if __package__:
    from .serve_gpus import main
else:
    from serve_gpus import main


if __name__ == "__main__":
    raise SystemExit(main("multi_gpu"))
