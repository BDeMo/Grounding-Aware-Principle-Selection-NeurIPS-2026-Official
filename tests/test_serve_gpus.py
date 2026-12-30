import io
import os
import signal
import subprocess
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import Mock, call, patch

from scripts import serve_gpus as launcher


class LauncherTests(unittest.TestCase):
    def test_entry_points(self):
        tunnels = "http://127.0.0.1:9001,http://127.0.0.1:9002"
        for mode, options, roots in [
            ("single_gpu", [], "http://127.0.0.1:8001"),
            ("multi_gpu", [], "http://127.0.0.1:8001,http://127.0.0.1:8002"),
            ("multi_node", ["--urls", tunnels], tunnels),
        ]:
            script = launcher.ROOT / "scripts" / (mode + ".py")
            result = subprocess.run(
                [sys.executable, "-B", str(script), "predict", *options,
                 "--bench", "POPE", "--seed", "43", "--dry-run"],
                cwd=launcher.ROOT.parent, text=True, capture_output=True, check=True,
            )
            self.assertIn(f"QWEN_URLS={roots} QWEN_BASE={roots.split(',')[0]} ", result.stdout)
            self.assertIn("predict.py --bench POPE --seed 43", result.stdout)

    def test_client_exec(self):
        for action, expected in [
            ("predict", ["predict.py", "--bench", "POPE", "--limit", "2"]),
            ("api", ["-m", "uvicorn", "run.gap:app", "--host", "127.0.0.1", "--port", "8030"]),
            ("proxy", ["-m", "uvicorn", "run.proxy_qwen_sam:app", "--host", "127.0.0.1", "--port", "8020"]),
        ]:
            extra = expected[1:] if action == "predict" else []
            with patch.dict(os.environ, QWEN_URLS="stale", QWEN_BASE="wrong", CUDA_VISIBLE_DEVICES=""), \
                    patch.object(os, "execve") as execute, patch.object(os, "chdir") as chdir:
                launcher.main("multi_gpu", [action, "--gpus", "2,4", "--base-port", "8120", *extra])
            chdir.assert_called_once_with(launcher.ROOT)
            executable, cmd, env = execute.call_args.args
            self.assertEqual(executable, sys.executable)
            self.assertEqual(cmd, [sys.executable, *expected])
            self.assertEqual(env["QWEN_URLS"], "http://127.0.0.1:8120,http://127.0.0.1:8121")
            self.assertEqual(env["QWEN_BASE"], "http://127.0.0.1:8120")

    def test_route_modes(self):
        for mode in ("single_gpu", "multi_gpu", "multi_node"):
            options = ["--urls", "http://a,http://b"] if mode == "multi_node" else []
            for action in ("api", "predict"):
                extra = ["--bench", "POPE"] if action == "predict" else []
                for route_mode in ("joint", "parallel"):
                    argv = [action, *options, *extra, "--route-mode", route_mode]
                    output = io.StringIO()
                    with self.subTest(mode=mode, action=action, route_mode=route_mode), \
                            patch.dict(os.environ, GAP_ROUTE_MODE="stale"), \
                            patch.object(os, "execve") as execute, patch.object(os, "chdir"), \
                            redirect_stdout(output):
                        launcher.main(mode, [*argv, "--dry-run"])
                        execute.assert_not_called()
                        self.assertIn(f"GAP_ROUTE_MODE={route_mode} ", output.getvalue())
                        launcher.main(mode, argv)
                        _, cmd, env = execute.call_args.args
                        self.assertEqual(env["GAP_ROUTE_MODE"], route_mode)
                        self.assertNotIn("--route-mode", cmd)
                        self.assertEqual(os.environ["GAP_ROUTE_MODE"], "stale")

    def test_inherited_route_mode(self):
        for inherited in ({}, {"GAP_ROUTE_MODE": "parallel"}):
            with patch.dict(os.environ, inherited, clear=True), patch.object(os, "execve") as execute, \
                    patch.object(os, "chdir"):
                launcher.main("single_gpu", ["predict", "--bench", "POPE"])
                env = execute.call_args.args[2]
                self.assertEqual(env.get("GAP_ROUTE_MODE"), inherited.get("GAP_ROUTE_MODE"))

    def test_invalid_route_mode(self):
        for action, value in [("api", "bad"), ("predict", "bad"), ("proxy", "parallel"), ("serve", "joint")]:
            with self.subTest(action=action), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                launcher.main("single_gpu", [action, "--route-mode", value, "--dry-run"])
            self.assertEqual(error.exception.code, 2)

    def test_invalid_topologies(self):
        for mode, options in [
            ("single_gpu", "serve --gpus 0,1"),
            ("multi_gpu", "api --gpus 2"),
            ("single_gpu", "predict --url http://127.0.0.1:9000"),
            ("single_gpu", "predict --urls=http://a,http://b"),
            ("multi_gpu", "predict --ur=http://a"),
            ("multi_node", "predict --urls http://a,http://b --url http://a"),
            ("multi_node", "predict --urls http://a,http://b --urls http://c,http://d"),
            ("multi_node", "predict --urls http://a,http://b --gpus 1,2"),
            ("multi_node", "proxy --urls http://a"),
            ("multi_node", "api --urls http://a,http://a/"),
            ("multi_node", "serve"),
            ("multi_node", "serve --host 0.0.0.0"),
            ("multi_node", "serve --host ::1"),
            ("multi_node", "serve --host 127.0.0.1"),
            ("multi_node", "serve --host 8.8.8.8"),
        ]:
            with self.subTest(mode=mode, options=options), redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit) as error:
                launcher.main(mode, [*options.split(), "--dry-run"])
            self.assertEqual(error.exception.code, 2)

    def test_node_dry_run(self):
        output, warnings = io.StringIO(), io.StringIO()
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="5"), \
                redirect_stdout(output), redirect_stderr(warnings):
            launcher.main("multi_node", ["serve", "--host", "10.0.0.11", "--model", "/model", "--dry-run"])
        self.assertIn("CUDA_VISIBLE_DEVICES=5 vllm serve /model ", output.getvalue())
        self.assertIn("--host 10.0.0.11 --port 8001 ", output.getvalue())
        self.assertIn("export QWEN_URLS=http://10.0.0.11:8001", output.getvalue())
        self.assertIn("trusted clients", warnings.getvalue())

    def test_dry_run_respects_allocation(self):
        output = io.StringIO()
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="4,7,9"), redirect_stdout(output), \
                patch.object(launcher.subprocess, "Popen") as start:
            result = launcher.main("multi_gpu", ["serve", "--gpus", "2,0", "--base-port", "8123", "--dry-run"])
            start.assert_not_called()
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "4,7,9")
        self.assertEqual(result, 0)
        first, second, urls = output.getvalue().splitlines()
        self.assertTrue(first.startswith("CUDA_VISIBLE_DEVICES=9 vllm serve Qwen/Qwen3-VL-8B-Instruct "))
        self.assertIn("--host 127.0.0.1 --port 8123 ", first)
        self.assertIn("CUDA_VISIBLE_DEVICES=4 ", second)
        self.assertIn("--port 8124 ", second)
        self.assertEqual(urls, "export QWEN_URLS=http://127.0.0.1:8123,http://127.0.0.1:8124")

    def test_invalid_allocation_and_ports(self):
        for selection, visible, port in [
            ("", "0", 8001), ("0,0", "0", 8001), ("0,,1", "0,1", 8001),
            ("1", "7", 8001), ("0", "", 8001), ("0", "-1", 8001),
            ("0", "0", 0), ("0,1", "0,1", 65535),
        ]:
            with self.subTest(selection=selection, visible=visible, port=port), \
                    patch.dict(os.environ, CUDA_VISIBLE_DEVICES=visible), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    mode = "multi_gpu" if "," in selection else "single_gpu"
                    launcher.main(mode, ["serve", "--gpus", selection, "--base-port", str(port), "--dry-run"])
                self.assertEqual(error.exception.code, 2)

    def test_visible_devices(self):
        with patch.dict(os.environ, clear=True):
            self.assertEqual(launcher.devices(launcher.gpu_indices("3, 1")), ["3", "1"])
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="GPU-fafe,MIG-13bc"):
            self.assertEqual(launcher.devices(["1"]), ["MIG-13bc"])

    def test_failed_start_stops_only_started_group(self):
        first = Mock(pid=501)
        with patch.object(launcher.subprocess, "Popen", side_effect=[first, OSError("failed")]) as start, \
                patch.object(os, "killpg", create=True, side_effect=[None, ProcessLookupError]) as send, \
                patch.object(launcher.time, "sleep"):
            with self.assertRaisesRegex(OSError, "failed"):
                launcher.supervise([("5", ["vllm"]), ("7", ["vllm"])])
        self.assertTrue(start.call_args_list[0].kwargs["start_new_session"])
        self.assertEqual(start.call_args_list[0].kwargs["env"]["CUDA_VISIBLE_DEVICES"], "5")
        self.assertEqual(start.call_args_list[1].kwargs["env"]["CUDA_VISIBLE_DEVICES"], "7")
        self.assertEqual(send.call_args_list, [call(501, signal.SIGTERM), call(501, 0)])
        first.wait.assert_called_once()

    def test_replica_exit_stops_siblings(self):
        first, second = Mock(pid=501), Mock(pid=502)
        first.poll.return_value = 3
        with patch.object(launcher.subprocess, "Popen", side_effect=[first, second]), \
                patch.object(launcher, "stop_groups") as stop, redirect_stderr(io.StringIO()):
            self.assertEqual(launcher.supervise([("0", ["vllm"]), ("1", ["vllm"])]), 3)
        stop.assert_called_once_with([first, second])

    def test_sigterm_during_start(self):
        child = Mock(pid=501)
        previous = signal.getsignal(signal.SIGTERM)

        def interrupted(*args, **kwargs):
            signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
            return child

        with patch.object(launcher.subprocess, "Popen", side_effect=interrupted) as start, \
                patch.object(launcher, "stop_groups") as stop:
            self.assertEqual(launcher.supervise([("0", ["vllm"]), ("1", ["vllm"])]),
                             128 + signal.SIGTERM)
        start.assert_called_once()
        stop.assert_called_once_with([child])
        self.assertIs(signal.getsignal(signal.SIGTERM), previous)
