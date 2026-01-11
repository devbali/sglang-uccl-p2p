#!/usr/bin/env python3

import argparse
import random
import os
import shlex
import signal
import socket
import subprocess
import sys
import time

try:
    import requests
except Exception:
    requests = None

def popen(cmd, env):
    print("\n$", " ".join(cmd), flush=True)
    return subprocess.Popen(cmd, env=env)

MODEL_PATH = "meta-llama/Llama-3.1-8B-Instruct"
SERVER_BIND_HOST = "0.0.0.0"
PREFILL_IP = None
DECODE_IP = None
ROUTER_IP = None
PREFILL_PORT = 30000
DECODE_PORT = 30001
ROUTER_PORT = 8000
IB_DEVICE = "mlx5_roce0"
DISAGGREGATION_BACKEND = "mooncake"  # "mooncake" or "uccl"
PREFILL_GPU_ID = 0
DECODE_BASE_GPU_ID = 1
MOONCAKE_FORCE_RDMA = True
MOONCAKE_DEVICE_NAME = "mlx5_1"
MOONCAKE_IB_DEVICE = "mlx5_1"
MOONCAKE_GID_INDEX = "3"
UCCL_SOCKET_IFNAME = None
UCCL_IB_HCA = "mlx5_1"
UCCL_NUM_ENGINES = 1
UCCL_IB_GID_INDEX = None
MAX_TOTAL_TOKENS = 4096
MAX_PREFILL_TOKENS = 4096
CHUNKED_PREFILL_SIZE = 1024
MEM_FRACTION_STATIC = 0.3
DTYPE = "bfloat16"
ENABLE_AITER = True
GRAMMAR_BACKEND = "none"
ATTENTION_BACKEND = "torch_native"
DISABLE_CUDA_GRAPH = True
SKIP_SERVER_WARMUP = True
STARTUP_SLEEP = 0.0
ROUTER_MINI_LB = True
SKIP_SAMPLE_REQUESTS = False
SAMPLE_MAX_NEW_TOKENS = 16
SAMPLE_COUNT = 800
SAMPLE_PROMPT_LENS = [32, 64, 128, 256, 512, 1024, 2048, 4096]
SAMPLE_PROMPT_COUNTS = [100, 100, 100, 100, 100, 100, 100, 100]
SAMPLE_TIMEOUT_SECS = 60.0
SAMPLE_HEALTH_TIMEOUT_SECS = 120.0
WARMUP_TIMEOUT_SECS = 180.0
WARMUP_MAX_ATTEMPTS = 0
WARMUP_SLEEP_SECS = 2.0
WARMUP_PROMPT = "Warm up the model quickly."
PREBUILD_AITER = True
SKIP_BACKEND_HEALTH_CHECKS = False
END_AFTER_SAMPLES = True

_env_backend = os.getenv("SGLANG_PD_BACKEND")
if _env_backend in ("mooncake", "uccl"):
    DISAGGREGATION_BACKEND = _env_backend
_env_use_aiter = os.getenv("SGLANG_USE_AITER")
if _env_use_aiter is not None:
    ENABLE_AITER = _env_use_aiter.strip().lower() in ("1", "true", "yes")
_env_uccl_ifname = os.getenv("UCCL_SOCKET_IFNAME")
if _env_uccl_ifname:
    UCCL_SOCKET_IFNAME = _env_uccl_ifname

def start_prefill_server(env):
    if DISAGGREGATION_BACKEND not in ("mooncake", "uccl"):
        raise ValueError(
            f"Unsupported DISAGGREGATION_BACKEND: {DISAGGREGATION_BACKEND}"
        )
    dtype = "bfloat16" if DTYPE in ("bf16", "bfloat16") else "float16"
    ib_device = IB_DEVICE
    if DISAGGREGATION_BACKEND == "mooncake" and MOONCAKE_FORCE_RDMA:
        ib_device = MOONCAKE_IB_DEVICE or IB_DEVICE
    prefill_cmd = [
        sys.executable, "-m", "sglang.launch_server",
        "--model-path", MODEL_PATH,
        "--dtype", dtype,
        "--grammar-backend", GRAMMAR_BACKEND,
        "--attention-backend", ATTENTION_BACKEND,
        "--disaggregation-mode", "prefill",
        "--host", SERVER_BIND_HOST, "--port", str(PREFILL_PORT),
        "--disaggregation-ib-device", ib_device,
        "--disaggregation-transfer-backend", DISAGGREGATION_BACKEND,
        "--max-total-tokens", str(MAX_TOTAL_TOKENS),
        "--max-prefill-tokens", str(MAX_PREFILL_TOKENS),
        "--chunked-prefill-size", str(CHUNKED_PREFILL_SIZE),
        "--mem-fraction-static", str(MEM_FRACTION_STATIC),
    ]
    if DISAGGREGATION_BACKEND == "uccl":
        prefill_cmd += ["--base-gpu-id", str(PREFILL_GPU_ID)]
    if DISABLE_CUDA_GRAPH:
        prefill_cmd.append("--disable-cuda-graph")
    if SKIP_SERVER_WARMUP:
        prefill_cmd.append("--skip-server-warmup")
    return popen(prefill_cmd, env=env)


def start_decode_server(env):
    if DISAGGREGATION_BACKEND not in ("mooncake", "uccl"):
        raise ValueError(
            f"Unsupported DISAGGREGATION_BACKEND: {DISAGGREGATION_BACKEND}"
        )
    dtype = "bfloat16" if DTYPE in ("bf16", "bfloat16") else "float16"
    ib_device = IB_DEVICE
    if DISAGGREGATION_BACKEND == "mooncake" and MOONCAKE_FORCE_RDMA:
        ib_device = MOONCAKE_IB_DEVICE or IB_DEVICE
    decode_cmd = [
        sys.executable, "-m", "sglang.launch_server",
        "--model-path", MODEL_PATH,
        "--dtype", dtype,
        "--grammar-backend", GRAMMAR_BACKEND,
        "--attention-backend", ATTENTION_BACKEND,
        "--disaggregation-mode", "decode",
        "--host", SERVER_BIND_HOST, "--port", str(DECODE_PORT),
        "--base-gpu-id", str(DECODE_BASE_GPU_ID),
        "--disaggregation-ib-device", ib_device,
        "--disaggregation-transfer-backend", DISAGGREGATION_BACKEND,
        "--max-total-tokens", str(MAX_TOTAL_TOKENS),
        "--max-prefill-tokens", str(MAX_PREFILL_TOKENS),
        "--chunked-prefill-size", str(CHUNKED_PREFILL_SIZE),
        "--mem-fraction-static", str(MEM_FRACTION_STATIC),
    ]
    if DISABLE_CUDA_GRAPH:
        decode_cmd.append("--disable-cuda-graph")
    if SKIP_SERVER_WARMUP:
        decode_cmd.append("--skip-server-warmup")
    return popen(decode_cmd, env=env)


def run_samples():
    if requests is None:
        print(
            "requests is not available; skipping sample inference requests.",
            flush=True,
        )
        return
    router_url = f"http://{ROUTER_IP}:{ROUTER_PORT}"
    prefill_url = f"http://{PREFILL_IP}:{PREFILL_PORT}"
    decode_url = f"http://{DECODE_IP}:{DECODE_PORT}"
    print("Waiting for servers to open ports...", flush=True)
    while not wait_port(PREFILL_IP, PREFILL_PORT, SAMPLE_HEALTH_TIMEOUT_SECS):
        print("Prefill port not open yet; retrying...", flush=True)
        time.sleep(2)
    while not wait_port(DECODE_IP, DECODE_PORT, SAMPLE_HEALTH_TIMEOUT_SECS):
        print("Decode port not open yet; retrying...", flush=True)
        time.sleep(2)
    time.sleep(0.0)

    print("Waiting for router /health...", flush=True)
    checks = [("router", router_url, "/health")]
    if not SKIP_BACKEND_HEALTH_CHECKS:
        checks = [
            ("prefill", prefill_url, "/health"),
            ("decode", decode_url, "/health"),
        ] + checks
    request_timeout = max(2.0, min(SAMPLE_TIMEOUT_SECS, 10.0))
    while not wait_all_health(checks, SAMPLE_HEALTH_TIMEOUT_SECS, request_timeout):
        print("Health checks not ready yet; retrying...", flush=True)
        time.sleep(2)
    csv_path = os.getenv("SGLANG_PD_LATENCY_CSV", "sglang_pd_latency.csv")
    csv_handle = None
    try:
        csv_handle = open(csv_path, "a", encoding="utf-8")
        if csv_handle.tell() == 0:
            csv_handle.write("kind,status,full_ms,first_ms,prompt_len\n")
            csv_handle.flush()
    except Exception as e:
        print(f"Failed to open latency csv: {e}", flush=True)

    warmup_payload = {
        "text": WARMUP_PROMPT,
        "sampling_params": {
            "temperature": 0.0,
            "max_new_tokens": 4,
        },
        "stream": True,
    }
    attempt = 0
    while True:
        attempt += 1
        start = time.monotonic()
        try:
            resp = requests.post(
                router_url + "/generate",
                json=warmup_payload,
                timeout=WARMUP_TIMEOUT_SECS,
                stream=True,
            )
            first_token_ms = None
            tokens_seen = 0
            for line in resp.iter_lines(decode_unicode=True):
                if not line:
                    continue
                tokens_seen += 1
                elapsed_ms = (time.monotonic() - start) * 1000.0
                if tokens_seen == 1:
                    first_token_ms = elapsed_ms
            resp.close()
            elapsed = time.monotonic() - start
            full_ms = elapsed * 1000.0
            if csv_handle:
                csv_handle.write(
                    "warmup,"
                    f"{resp.status_code},"
                    f"{full_ms:.2f},"
                    f"{first_token_ms if first_token_ms is not None else ''},"
                    "0\n"
                )
                csv_handle.flush()
            if resp.status_code == 200:
                print(
                    "warmup ok: "
                    f"status={resp.status_code} time={elapsed:.2f}s "
                    f"t1={first_token_ms}ms",
                    flush=True,
                )
                break
            print(
                "warmup wait: "
                f"status={resp.status_code} time={elapsed:.2f}s "
                f"t1={first_token_ms}ms",
                flush=True,
            )
        except Exception as e:
            elapsed = time.monotonic() - start
            print(
                f"warmup wait: error after {elapsed:.2f}s: {e}",
                flush=True,
            )
        finally:
            if csv_handle:
                csv_handle.flush()
        if WARMUP_MAX_ATTEMPTS and attempt >= WARMUP_MAX_ATTEMPTS:
            print("Warmup failed; proceeding to samples anyway.", flush=True)
            break
        time.sleep(WARMUP_SLEEP_SECS)
    rng = random.Random(1337)
    alphabet = "abcdefghijklmnopqrstuvwxyz "
    prompt_sets = []
    for prompt_len, count in zip(SAMPLE_PROMPT_LENS, SAMPLE_PROMPT_COUNTS):
        prompt_sets.extend(
            ("".join(rng.choice(alphabet) for _ in range(prompt_len)), prompt_len)
            for _ in range(count)
        )
    for idx, (prompt, prompt_len) in enumerate(prompt_sets, 1):
        payload = {
            "text": prompt,
            "sampling_params": {
                "temperature": 0.0,
                "max_new_tokens": SAMPLE_MAX_NEW_TOKENS,
            },
            "stream": True,
        }
        start = time.monotonic()
        try:
            resp = requests.post(
                router_url + "/generate",
                json=payload,
                timeout=SAMPLE_TIMEOUT_SECS,
                stream=True,
            )
            first_token_ms = None
            tokens_seen = 0
            for line in resp.iter_lines(decode_unicode=True):
                if not line:
                    continue
                tokens_seen += 1
                elapsed_ms = (time.monotonic() - start) * 1000.0
                if tokens_seen == 1:
                    first_token_ms = elapsed_ms
            resp.close()
            elapsed = time.monotonic() - start
            full_ms = elapsed * 1000.0
            try:
                resp_json = resp.json()
            except Exception:
                resp_json = {}
            output_text = resp_json.get("text") or resp_json.get("output_text")
            if isinstance(output_text, list):
                output_text = output_text[0] if output_text else ""
            output_preview = (output_text or "").replace("\n", " ").strip()
            if len(output_preview) > 120:
                output_preview = output_preview[:117] + "..."
            if csv_handle:
                csv_handle.write(
                    f"sample{idx},"
                    f"{resp.status_code},"
                    f"{full_ms:.2f},"
                    f"{first_token_ms if first_token_ms is not None else ''},"
                    f"{prompt_len}\n"
                )
                csv_handle.flush()
            print(
                f"sample[{idx}] status={resp.status_code} time={elapsed:.2f}s"
                f" t1={first_token_ms}ms"
                + (f" output={output_preview!r}" if output_preview else ""),
                flush=True,
            )
        except Exception as e:
            elapsed = time.monotonic() - start
            print(
                f"sample[{idx}] error after {elapsed:.2f}s: {e}",
                flush=True,
            )
        finally:
            if csv_handle:
                csv_handle.flush()
    if csv_handle:
        csv_handle.close()


def wait_port(host: str, port: int, timeout_s: float) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with socket.create_connection((host, port), timeout=2):
                return True
        except OSError:
            time.sleep(1)
    return False


def wait_all_health(checks, timeout_s: float, request_timeout_s: float) -> bool:
    if requests is None:
        return False
    deadline = time.time() + timeout_s
    pending = {name: (url, endpoint) for name, url, endpoint in checks}
    last_err = {}
    while pending and time.time() < deadline:
        for name, (url, endpoint) in list(pending.items()):
            try:
                resp = requests.get(url + endpoint, timeout=request_timeout_s)
                if resp.status_code == 200:
                    print(f"health ok: {name} ({endpoint})", flush=True)
                    del pending[name]
                    continue
                err = f"status={resp.status_code}"
                if last_err.get(name) != err:
                    print(f"health wait: {name} ({endpoint}) {err}", flush=True)
                    last_err[name] = err
            except Exception as e:
                err = str(e)
                if last_err.get(name) != err:
                    print(f"health wait: {name} ({endpoint}) {err}", flush=True)
                    last_err[name] = err
        if pending:
            time.sleep(1)
    if pending:
        for name in pending:
            print(
                f"Health check failed for {name}: {last_err.get(name)}",
                flush=True,
            )
        return False
    return True


def _kill_port_listeners(port: int, label: str) -> None:
    try:
        out = subprocess.check_output(
            ["lsof", "-ti", f"TCP:{port}", "-sTCP:LISTEN"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except FileNotFoundError:
        print("lsof not found; cannot auto-kill listeners.", flush=True)
        return
    except subprocess.CalledProcessError:
        return
    pids = [int(pid) for pid in out.split() if pid.strip().isdigit()]
    if not pids:
        return
    print(f"Port {port} ({label}) in use by pids {pids}; terminating.", flush=True)
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except Exception:
            pass
    time.sleep(1)
    for pid in pids:
        try:
            os.kill(pid, 0)
            os.kill(pid, signal.SIGKILL)
        except Exception:
            pass


def get_local_ip() -> str:
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.connect(("8.8.8.8", 80))
        ip = sock.getsockname()[0]
        sock.close()
        return ip
    except Exception:
        return socket.gethostbyname(socket.gethostname())


def _build_ssh_command(args, target_ip: str) -> tuple:
    script_path = os.path.join(args.repo_dir, "sglang_pd_test2.py")
    base_args = [
        "python",
        script_path,
        "--prefill-ip",
        args.prefill_ip,
        "--decode-ip",
        args.decode_ip,
        "--router-ip",
        args.router_ip,
        "--prefill-port",
        str(args.prefill_port),
        "--decode-port",
        str(args.decode_port),
        "--router-port",
        str(args.router_port),
        "--transport",
        args.transport,
        "--no-ssh",
        "--local-ip",
        target_ip,
    ]
    env_file = args.env_file or ""
    venv_path = args.venv_path or ""
    env_file_q = shlex.quote(env_file)
    venv_activate_q = (
        shlex.quote(os.path.join(venv_path, "bin", "activate")) if venv_path else ""
    )
    remote_cmd = "\n".join(
        [
            "set -euo pipefail",
            f"cd {shlex.quote(args.repo_dir)}",
            f'if [[ -n "{env_file}" && -f {env_file_q} ]]; then source {env_file_q}; fi',
            f'if [[ -n "{venv_path}" && -f {venv_activate_q} ]]; then source {venv_activate_q}; fi',
            " ".join(shlex.quote(arg) for arg in base_args),
        ]
    )
    return [
        "ssh",
        "-i",
        args.ssh_key,
        "-o",
        "IdentitiesOnly=yes",
        "-o",
        "ForwardAgent=yes",
        f"{args.ssh_user}@{target_ip}",
        "env",
        "-i",
        f"HOME=/home/{args.ssh_user}",
        f"USER={args.ssh_user}",
        "PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        "bash",
        "--noprofile",
        "--norc",
        "-s",
    ], remote_cmd


def wait_backends_ready():
    if requests is None:
        print("requests is not available; cannot check backend health.", flush=True)
        return
    print("Waiting for prefill/decode backends to become healthy...", flush=True)
    while not wait_port(PREFILL_IP, PREFILL_PORT, SAMPLE_HEALTH_TIMEOUT_SECS):
        print("Prefill port not open yet; retrying...", flush=True)
        time.sleep(2)
    while not wait_port(DECODE_IP, DECODE_PORT, SAMPLE_HEALTH_TIMEOUT_SECS):
        print("Decode port not open yet; retrying...", flush=True)
        time.sleep(2)
    checks = [
        ("prefill", f"http://{PREFILL_IP}:{PREFILL_PORT}", "/health"),
        ("decode", f"http://{DECODE_IP}:{DECODE_PORT}", "/health"),
    ]
    request_timeout = max(2.0, min(SAMPLE_TIMEOUT_SECS, 10.0))
    while not wait_all_health(checks, SAMPLE_HEALTH_TIMEOUT_SECS, request_timeout):
        print("Backend health checks not ready yet; retrying...", flush=True)
        time.sleep(2)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SGlang PD test launcher.")
    parser.add_argument("--prefill-ip", required=True, help="Prefill server IP.")
    parser.add_argument("--decode-ip", required=True, help="Decode server IP.")
    parser.add_argument("--router-ip", required=True, help="Router server IP.")
    parser.add_argument("--prefill-port", type=int, default=PREFILL_PORT)
    parser.add_argument("--decode-port", type=int, default=DECODE_PORT)
    parser.add_argument("--router-port", type=int, default=ROUTER_PORT)
    parser.add_argument(
        "--transport",
        choices=("uccl-rdma", "mooncake-rdma", "mooncake-tcp"),
        default="uccl-rdma",
        help="Disaggregation backend and transport mode.",
    )
    parser.add_argument(
        "--repo-dir",
        default=os.path.dirname(os.path.abspath(__file__)),
        help="Shared repo directory on all hosts.",
    )
    parser.add_argument(
        "--env-file",
        default="/home/yangzhou/devbali/.env.dev",
        help="Env file to source on remote hosts.",
    )
    parser.add_argument(
        "--venv-path",
        default="/home/yangzhou/devbali/devbali-sglang-venv",
        help="Venv path to activate on remote hosts.",
    )
    parser.add_argument(
        "--ssh-key",
        default="/home/yangzhou/devbali/uccl-dev-ssh-key",
        help="SSH private key for remote hosts.",
    )
    parser.add_argument("--ssh-user", default="yangzhou")
    parser.add_argument(
        "--local-ip",
        default=None,
        help="Override detected local IP for role selection.",
    )
    parser.add_argument(
        "--no-ssh",
        action="store_true",
        help="Disable SSH fan-out (used on remote hosts).",
    )
    return parser.parse_args()


def _source_env_file(path: str) -> None:
    if not path:
        return
    if not os.path.exists(path):
        return
    proc = subprocess.run(
        ["bash", "-lc", f"source {shlex.quote(path)} && env"],
        check=False,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        return
    for line in proc.stdout.splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        if not key:
            continue
        os.environ[key] = value


def main():
    procs = []

    procs = []

    args = _parse_args()
    if args.transport == "uccl-rdma":
        backend = "uccl"
        mooncake_force = False
        mooncake_protocol = None
    elif args.transport == "mooncake-rdma":
        backend = "mooncake"
        mooncake_force = True
        mooncake_protocol = "rdma"
    else:
        backend = "mooncake"
        mooncake_force = False
        mooncake_protocol = "tcp"
    global DISAGGREGATION_BACKEND, MOONCAKE_FORCE_RDMA
    DISAGGREGATION_BACKEND = backend
    MOONCAKE_FORCE_RDMA = mooncake_force

    _source_env_file(args.env_file)
    venv_python = os.path.join(args.venv_path, "bin", "python")
    if (
        not os.environ.get("SGLANG_PD_VENV_REEXEC")
        and os.path.exists(venv_python)
        and os.path.realpath(sys.executable) != os.path.realpath(venv_python)
    ):
        os.environ["SGLANG_PD_VENV_REEXEC"] = "1"
        os.execv(venv_python, [venv_python] + sys.argv)
    global PREFILL_IP, DECODE_IP, ROUTER_IP, PREFILL_PORT, DECODE_PORT, ROUTER_PORT
    PREFILL_IP = args.prefill_ip
    DECODE_IP = args.decode_ip
    ROUTER_IP = args.router_ip
    PREFILL_PORT = args.prefill_port
    DECODE_PORT = args.decode_port
    ROUTER_PORT = args.router_port

    def cleanup(*_):
        print("\nShutting down...", flush=True)
        for p in procs[::-1]:
            try: p.send_signal(signal.SIGINT)
            except Exception: pass
        time.sleep(2)
        for p in procs[::-1]:
            try:
                if p.poll() is None: p.kill()
            except Exception:
                pass
        sys.exit(0)

    signal.signal(signal.SIGINT, cleanup)
    signal.signal(signal.SIGTERM, cleanup)

    env = os.environ.copy()
    try:
        import torch

        print(
            f"torch.cuda.is_available() = {torch.cuda.is_available()}",
            flush=True,
        )
        print(f"torch.version.hip = {torch.version.hip}", flush=True)
    except Exception as e:
        print(f"torch probe failed: {e}", flush=True)
    if "GPU_ARCHS" not in env:
        try:
            out = subprocess.check_output(["rocminfo"], text=True)
            for line in out.splitlines():
                if "gfx" in line.lower():
                    env["GPU_ARCHS"] = line.split(":", 1)[-1].strip()
                    os.environ["GPU_ARCHS"] = env["GPU_ARCHS"]
                    break
        except Exception:
            pass
    env["SGLANG_USE_AITER"] = "True" if ENABLE_AITER else "False"
    print("SGLANG_USE_AITER =", env["SGLANG_USE_AITER"], flush=True)
    if ENABLE_AITER:
        env.setdefault("SGLANG_DISABLE_AITER_RMSNORM", "True")
        os.environ.setdefault("SGLANG_DISABLE_AITER_RMSNORM", "True")

    if PREBUILD_AITER and ENABLE_AITER:
        print("Prebuilding aiter kernels (rmsnorm)...", flush=True)
        try:
            import os as _os
            if "AITER_JIT_DIR" not in env:
                py_tag = f"py{sys.version_info.major}{sys.version_info.minor}"
                jit_dir = f"/tmp/aiter_jit_sglang_pd_test_{py_tag}"
                _os.makedirs(jit_dir, exist_ok=True)
                env["AITER_JIT_DIR"] = jit_dir
                _os.environ["AITER_JIT_DIR"] = jit_dir
            from aiter.jit import core as aiter_core

            jit_dir = aiter_core.get_user_jit_dir()
            target = _os.path.join(jit_dir, "module_rmsnorm.so")
            if _os.path.exists(target):
                print(f"Aiter prebuild already exists: {target}", flush=True)
            else:
                lock_paths = [
                    _os.path.join(jit_dir, "build", "lock_module_rmsnorm"),
                    _os.path.join(jit_dir, "build", "module_rmsnorm", "build", "lock"),
                ]
                for lock_path in lock_paths:
                    if _os.path.exists(lock_path):
                        try:
                            _os.remove(lock_path)
                        except Exception:
                            pass
                d_args = aiter_core.get_args_of_build("module_rmsnorm")
                md_name = d_args.get("md_name") or "module_rmsnorm"
                aiter_core.build_module(
                    md_name,
                    d_args["srcs"],
                    d_args["flags_extra_cc"],
                    d_args["flags_extra_hip"],
                    d_args["blob_gen_cmd"],
                    d_args["extra_include"],
                    d_args["extra_ldflags"],
                    d_args["verbose"],
                    d_args["is_python_module"],
                    d_args["is_standalone"],
                    d_args["torch_exclude"],
                    d_args.get("hipify", False),
                )
                print("Aiter prebuild done.", flush=True)
        except Exception as e:
            print(f"Aiter prebuild failed: {e}", flush=True)

    if DISAGGREGATION_BACKEND == "uccl":
        for key in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
            if key in env:
                env.pop(key, None)
                os.environ.pop(key, None)
        print(
            "UCCL env: cleared HIP/ROCR/CUDA_VISIBLE_DEVICES to match benchmark defaults",
            flush=True,
        )
        if UCCL_SOCKET_IFNAME is None:
            env.pop("UCCL_SOCKET_IFNAME", None)
            os.environ.pop("UCCL_SOCKET_IFNAME", None)
        else:
            env["UCCL_SOCKET_IFNAME"] = UCCL_SOCKET_IFNAME
            os.environ["UCCL_SOCKET_IFNAME"] = UCCL_SOCKET_IFNAME
        if UCCL_IB_HCA is None:
            env.pop("UCCL_IB_HCA", None)
            os.environ.pop("UCCL_IB_HCA", None)
        else:
            env["UCCL_IB_HCA"] = UCCL_IB_HCA
            os.environ["UCCL_IB_HCA"] = UCCL_IB_HCA
        if UCCL_NUM_ENGINES is None:
            env.pop("UCCL_NUM_ENGINES", None)
            os.environ.pop("UCCL_NUM_ENGINES", None)
        else:
            env["UCCL_NUM_ENGINES"] = str(UCCL_NUM_ENGINES)
            os.environ["UCCL_NUM_ENGINES"] =  str(UCCL_NUM_ENGINES)
        if UCCL_IB_GID_INDEX is None:
            env.pop("UCCL_IB_GID_INDEX", None)
            os.environ.pop("UCCL_IB_GID_INDEX", None)
        else:
            env["UCCL_IB_GID_INDEX"] = str(UCCL_IB_GID_INDEX)
            os.environ["UCCL_IB_GID_INDEX"] = str(UCCL_IB_GID_INDEX)
            env["NCCL_IB_GID_INDEX"] = str(UCCL_IB_GID_INDEX)
            os.environ["NCCL_IB_GID_INDEX"] = str(UCCL_IB_GID_INDEX)
        print(
            "UCCL env override: "
            f"UCCL_SOCKET_IFNAME={env.get('UCCL_SOCKET_IFNAME')} "
            f"UCCL_IB_HCA={env.get('UCCL_IB_HCA')} "
            f"UCCL_NUM_ENGINES={env.get('UCCL_NUM_ENGINES')} "
            f"UCCL_IB_GID_INDEX={env.get('UCCL_IB_GID_INDEX')}",
            flush=True,
        )
    if DISAGGREGATION_BACKEND == "mooncake" and MOONCAKE_FORCE_RDMA:
        env["MC_PROTOCOL"] = "rdma"
        os.environ["MC_PROTOCOL"] = "rdma"
        if MOONCAKE_DEVICE_NAME:
            env["MC_DEVICE"] = MOONCAKE_DEVICE_NAME
            os.environ["MC_DEVICE"] = MOONCAKE_DEVICE_NAME
        if MOONCAKE_GID_INDEX is not None:
            env["MC_GID_INDEX"] = str(MOONCAKE_GID_INDEX)
            os.environ["MC_GID_INDEX"] = str(MOONCAKE_GID_INDEX)
        print(
            "Mooncake env override: "
            f"MC_PROTOCOL={env.get('MC_PROTOCOL')} "
            f"MC_DEVICE={env.get('MC_DEVICE')} "
            f"MC_GID_INDEX={env.get('MC_GID_INDEX')}",
            flush=True,
        )
    if DISAGGREGATION_BACKEND == "mooncake" and not MOONCAKE_FORCE_RDMA:
        if mooncake_protocol:
            env["MC_PROTOCOL"] = mooncake_protocol
            os.environ["MC_PROTOCOL"] = mooncake_protocol
        env.pop("MC_DEVICE", None)
        os.environ.pop("MC_DEVICE", None)
        env.pop("MC_GID_INDEX", None)
        os.environ.pop("MC_GID_INDEX", None)
        print(
            "Mooncake env override: "
            f"MC_PROTOCOL={env.get('MC_PROTOCOL')}",
            flush=True,
        )

    local_ip = args.local_ip or get_local_ip()
    print(f"local ip = {local_ip}", flush=True)
    run_prefill = local_ip == PREFILL_IP
    run_decode = local_ip == DECODE_IP
    run_router = local_ip == ROUTER_IP

    if not args.no_ssh:
        target_ips = {PREFILL_IP, DECODE_IP, ROUTER_IP}
        target_ips.discard(local_ip)
        for target_ip in sorted(target_ips):
            cmd, remote_cmd = _build_ssh_command(args, target_ip)
            print("\n$", " ".join(cmd), flush=True)
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, text=True)
            proc.stdin.write(remote_cmd)
            proc.stdin.close()
            procs.append(proc)

    if run_prefill:
        _kill_port_listeners(PREFILL_PORT, "prefill")
        procs.append(start_prefill_server(env))
    if run_decode:
        _kill_port_listeners(DECODE_PORT, "decode")
        procs.append(start_decode_server(env))

    time.sleep(STARTUP_SLEEP)

    router_cmd = [
        sys.executable, "-m", "sglang_router.launch_router",
        "--pd-disaggregation",
        "--prefill", f"http://{PREFILL_IP}:{PREFILL_PORT}",
        "--decode",  f"http://{DECODE_IP}:{DECODE_PORT}",
        "--host", SERVER_BIND_HOST,
        "--port", str(ROUTER_PORT),
    ]
    if run_router:
        _kill_port_listeners(ROUTER_PORT, "router")
        wait_backends_ready()
        if ROUTER_MINI_LB:
            router_cmd.append("--mini-lb")
        procs.append(popen(router_cmd, env=env))

    print(
        f"\nPD Router: http://{ROUTER_IP}:{ROUTER_PORT}\n"
        f"Prefill : http://{PREFILL_IP}:{PREFILL_PORT}\n"
        f"Decode  : http://{DECODE_IP}:{DECODE_PORT}\n"
        f"\nPress Ctrl+C to stop.",
        flush=True,
    )

    if run_router and not SKIP_SAMPLE_REQUESTS:
        run_samples()

    if not END_AFTER_SAMPLES or not run_router:
        while True:
            time.sleep(1)
    else:
        cleanup()

if __name__ == "__main__":
    main()
