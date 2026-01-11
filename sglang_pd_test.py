#!/usr/bin/env python3

import argparse
import os, signal, socket, subprocess, sys, time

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
    warmup_payload = {
        "text": WARMUP_PROMPT,
        "sampling_params": {
            "temperature": 0.0,
            "max_new_tokens": 4,
        },
        "stream": False,
    }
    attempt = 0
    while True:
        attempt += 1
        start = time.time()
        try:
            resp = requests.post(
                router_url + "/generate",
                json=warmup_payload,
                timeout=WARMUP_TIMEOUT_SECS,
            )
            elapsed = time.time() - start
            if resp.status_code == 200:
                print(
                    f"warmup ok: status={resp.status_code} time={elapsed:.2f}s",
                    flush=True,
                )
                break
            print(
                f"warmup wait: status={resp.status_code} time={elapsed:.2f}s",
                flush=True,
            )
        except Exception as e:
            elapsed = time.time() - start
            print(
                f"warmup wait: error after {elapsed:.2f}s: {e}",
                flush=True,
            )
        if WARMUP_MAX_ATTEMPTS and attempt >= WARMUP_MAX_ATTEMPTS:
            print("Warmup failed; proceeding to samples anyway.", flush=True)
            break
        time.sleep(WARMUP_SLEEP_SECS)
    prompts = [
        "Write one sentence about AMD GPUs.",
        "List three colors in a single line.",
        "Finish: The quick brown fox",
    ]
    for idx, prompt in enumerate(prompts, 1):
        payload = {
            "text": prompt,
            "sampling_params": {
                "temperature": 0.0,
                "max_new_tokens": SAMPLE_MAX_NEW_TOKENS,
            },
            "stream": False,
        }
        start = time.time()
        try:
            resp = requests.post(
                router_url + "/generate",
                json=payload,
                timeout=SAMPLE_TIMEOUT_SECS,
            )
            elapsed = time.time() - start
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
            print(
                f"sample[{idx}] status={resp.status_code} time={elapsed:.2f}s"
                + (f" output={output_preview!r}" if output_preview else ""),
                flush=True,
            )
        except Exception as e:
            elapsed = time.time() - start
            print(
                f"sample[{idx}] error after {elapsed:.2f}s: {e}",
                flush=True,
            )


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
    parser = argparse.ArgumentParser(description="SGLang PD test launcher.")
    parser.add_argument("--prefill-ip", required=True, help="Prefill server IP.")
    parser.add_argument("--decode-ip", required=True, help="Decode server IP.")
    parser.add_argument("--router-ip", required=True, help="Router server IP.")
    parser.add_argument("--prefill-port", type=int, default=PREFILL_PORT)
    parser.add_argument("--decode-port", type=int, default=DECODE_PORT)
    parser.add_argument("--router-port", type=int, default=ROUTER_PORT)
    parser.add_argument("--run-prefill", action="store_true", help="Run prefill server.")
    parser.add_argument("--run-decode", action="store_true", help="Run decode server.")
    parser.add_argument("--run-router", action="store_true", help="Run router server.")
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run prefill, decode, and router in this process.",
    )
    return parser.parse_args()


def main():
    procs = []

    procs = []

    args = _parse_args()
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

    run_prefill = args.run_prefill or args.all
    run_decode = args.run_decode or args.all
    run_router = args.run_router or args.all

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
