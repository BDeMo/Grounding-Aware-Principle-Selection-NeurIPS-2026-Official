"""Shared launch logic for single_gpu.py, multi_gpu.py and multi_node.py."""
import argparse
import ipaddress
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from run.replicas import parse_urls


def gpu_indices(selection):
    indices = [s.strip() for s in selection.split(",")]
    if not all(re.fullmatch(r"0|[1-9][0-9]*", s) for s in indices):
        raise ValueError("--gpus requires comma-separated nonnegative GPU indices")
    if len(set(indices)) != len(indices):
        raise ValueError("GPU indices must be distinct")
    return indices


def devices(indices):
    """Index into a scheduler's existing allocation instead of overriding it."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        return indices
    allowed = [s.strip() for s in visible.split(",")]
    token = r"0|[1-9][0-9]*|(?:GPU|MIG)-[0-9a-fA-F-]+|MIG-GPU-[0-9a-fA-F-]+/\d+/\d+"
    if not all(re.fullmatch(token, s) for s in allowed) or len(set(allowed)) != len(allowed):
        raise ValueError("CUDA_VISIBLE_DEVICES is empty, disabled, or invalid")
    if any(int(i) >= len(allowed) for i in indices):
        raise ValueError("--gpus exceeds the visible allocation in CUDA_VISIBLE_DEVICES")
    return [allowed[int(i)] for i in indices]


def command(model, host, port):
    return [
        "vllm", "serve", model, "--served-model-name", os.environ.get("QWEN_MODEL", "Qwen3-VL-8B-Instruct").strip(),
        "--host", host, "--port", str(port), "--max-model-len", "32768",
        "--max-num-seqs", "48", "--gpu-memory-utilization", "0.74",
        "--limit-mm-per-prompt", '{"image":1,"video":0}',
        "--enforce-eager", "--enable-prefix-caching",
    ]


def stop_groups(children):
    # Each replica leads its own session. Its engine workers may outlive the server.
    def send(child, sig):
        try:
            os.killpg(child.pid, sig)
            return True
        except ProcessLookupError:
            return False

    pending = [child for child in children if send(child, signal.SIGTERM)]
    deadline = time.monotonic() + 10
    while pending and time.monotonic() < deadline:
        time.sleep(0.1)
        pending = [c for c in pending if c.poll() is None or send(c, 0)]
    for child in pending:
        send(child, signal.SIGKILL)
    for child in children:
        child.wait()


def supervise(replicas):
    stopping = 0

    def request_stop(signum, _frame):
        nonlocal stopping
        stopping = signum

    children = []
    previous = {s: signal.signal(s, request_stop) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        for gpu, cmd in replicas:
            if stopping:
                break
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
            children.append(subprocess.Popen(cmd, env=env, start_new_session=True))
        while not stopping:
            for child in children:
                code = child.poll()
                if code is not None:
                    print(f"Replica {child.pid} exited with status {code}", file=sys.stderr)
                    return code or 1
            time.sleep(0.25)
        return 128 + stopping
    finally:
        stop_groups(children)
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def private_host(value):
    address = ipaddress.ip_address(value)
    if not any(address in ipaddress.ip_network(net) for net in
               ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "fc00::/7")):
        raise ValueError("--host must be a private LAN address (RFC 1918 or IPv6 ULA)")
    return str(address)


def launch(mode, args, extra):
    if mode == "multi_node" and args.action != "serve":
        if len(args.urls) != 1:
            raise ValueError("Pass all vLLM roots in a single --urls argument")
        urls = parse_urls(args.urls[0])
        if len(urls) < 2:
            raise ValueError("--urls requires at least two distinct vLLM endpoints")
    else:
        indices = gpu_indices(args.gpus)
        if mode == "single_gpu" and len(indices) != 1:
            raise ValueError("single_gpu requires exactly one GPU")
        if mode == "multi_gpu" and len(indices) < 2:
            raise ValueError("multi_gpu requires at least two GPUs")
        if not 1 <= args.base_port <= 65536 - len(indices):
            raise ValueError("All replica ports must be in 1..65535")
        ports = range(args.base_port, args.base_port + len(indices))
        host = private_host(args.host) if mode == "multi_node" else "127.0.0.1"
        authority = f"[{host}]" if ":" in host else host
        urls = [f"http://{authority}:{p}" for p in ports]
    if args.action == "serve":
        if mode == "multi_node":
            print("Restrict vLLM ports to trusted clients on your private network.", file=sys.stderr)
        replicas = [(gpu, command(args.model, host, port))
                    for gpu, port in zip(devices(indices), ports)]
        return serve(replicas, urls, args.dry_run)

    env = {"QWEN_URLS": ",".join(urls), "QWEN_BASE": urls[0], "QWEN_URL": urls[0]}
    if args.action in ("api", "predict") and args.route_mode is not None:
        env["GAP_ROUTE_MODE"] = args.route_mode
    if args.action == "predict":
        cmd = [sys.executable, "predict.py", *extra]
    else:
        app, port = ("gap", "8030") if args.action == "api" else ("proxy_qwen_sam", "8020")
        cmd = [sys.executable, "-m", "uvicorn", f"run.{app}:app", "--host", "127.0.0.1", "--port", port]
    if args.dry_run:
        print(*(f"{k}={shlex.quote(v)}" for k, v in env.items()), shlex.join(cmd))
        return 0
    os.chdir(ROOT)
    os.execve(sys.executable, cmd, {**os.environ, **env})


def serve(replicas, urls, dry_run):
    for gpu, cmd in replicas:
        print(f"CUDA_VISIBLE_DEVICES={gpu} {shlex.join(cmd)}")
    print("export QWEN_URLS=" + shlex.quote(",".join(urls)), flush=True)
    if dry_run:
        return 0
    if os.name != "posix":
        raise ValueError("Serving requires a POSIX host with vLLM")
    return supervise(replicas)


def main(mode, argv=None):
    parser = argparse.ArgumentParser(description=f"GAP launcher ({mode})", allow_abbrev=False)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("serve", "predict", "api", "proxy"):
        sub = commands.add_parser(action, allow_abbrev=False)
        sub.add_argument("--dry-run", action="store_true", help="Print commands without running them")
        if mode == "multi_node" and action != "serve":
            sub.add_argument("--urls", required=True, action="append",
                             help="Comma-separated vLLM roots, including SSH tunnels")
        else:
            default = "0,1" if mode == "multi_gpu" else "0"
            sub.add_argument("--gpus", default=default, help=f"Visible GPU indices (default: {default})")
            sub.add_argument("--base-port", type=int, default=8001)
        if action == "serve":
            sub.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct", help="Model ID or local path")
            if mode == "multi_node":
                sub.add_argument("--host", required=True, help="Private LAN IP, restricted to trusted clients")
        if action in ("api", "predict"):
            sub.add_argument("--route-mode", choices=("joint", "parallel"),
                             default=os.environ.get("GAP_ROUTE_MODE"),
                             help="One response per principle or concurrent requests per route "
                                  "(default: GAP_ROUTE_MODE, otherwise joint)")
        if action == "predict":
            sub.epilog = "Additional arguments such as --bench POPE --seed 42 go to predict.py."
    args, extra = parser.parse_known_args(argv)
    if args.action != "predict" and extra:
        parser.error("unrecognized arguments: " + " ".join(extra))
    reserved = {"--u", "--ur", "--url", "--urls", "--host", "--gpus", "--base-port", "--model", "--route-mode"}
    if any(arg.split("=", 1)[0] in reserved for arg in extra):
        parser.error("Do not override the launcher's deployment options in predict.py")
    try:
        return launch(mode, args, extra)
    except ValueError as exc:
        parser.error(str(exc))
    except OSError as exc:
        parser.exit(1, f"Unable to launch {args.action}: {exc}\n")
