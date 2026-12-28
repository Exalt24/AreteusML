"""Create one RunPod GPU pod, run the inference benchmark on it, always terminate it.

Usage:
    RUNPOD_API_KEY=... python runpod/run_gpu_inference.py [--max-price 0.8] [--dry-run]
    python runpod/run_gpu_inference.py --local     # same benchmark on this machine's CUDA GPU, no pod

The key is read from the RUNPOD_API_KEY environment variable, or from the file
named in RUNPOD_KEY_FILE (a NAME=value file). It is never printed or written.

Steps: check the account balance (stop under 2 dollars), pick the cheapest
available NVIDIA GPU, create a pod from a public runpod/pytorch image through
the RunPod GraphQL API, ship runpod/pod_benchmark.py to it, poll the pod's HTTP
proxy for result.json, write runpod/results/<date>-run.txt, then terminate the
pod in a finally block and list the account's pods to confirm none are left.
Standard library only.
"""

import argparse
import base64
import datetime as dt
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
GRAPHQL = "https://api.runpod.io/graphql"
IMAGE = "runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04"
POD_NAME = "areteusml-gpu-bench"
MIN_BALANCE = 2.0
POD_DEADLINE_S = 14 * 60  # per pod: give up on it and terminate after this long
MAX_PODS = 2  # a second GPU is tried only if the first pod produced no result
UA = "areteusml-runpod-bench/1.0"

# Runs inside the pod: serve /out over HTTP on 8000, install the few extra
# packages, run the benchmark, then idle until the launcher terminates the pod.
BOOT = (
    "mkdir -p /out && cd /out && (python -m http.server 8000 --directory /out &) && "
    "echo $POD_SCRIPT_B64 | base64 -d > /tmp/pod_benchmark.py && "
    "pip install -q transformers pandas pyarrow scikit-learn loguru pandera > /out/pip.log 2>&1 ; "
    "python /tmp/pod_benchmark.py > /out/pod.log 2>&1 ; sleep infinity"
)


def load_key() -> str:
    key = os.environ.get("RUNPOD_API_KEY", "").strip()
    key_file = os.environ.get("RUNPOD_KEY_FILE")
    if not key and key_file:
        for line in Path(key_file).read_text(encoding="utf-8").splitlines():
            if line.startswith("RUNPOD_API_KEY="):
                key = line.split("=", 1)[1].strip()
    if not key:
        sys.exit("Set RUNPOD_API_KEY (or RUNPOD_KEY_FILE pointing at a NAME=value file).")
    return key


class RunPod:
    def __init__(self, key: str) -> None:
        self._key = key

    def graphql(self, query: str) -> dict:
        req = urllib.request.Request(
            GRAPHQL,
            data=json.dumps({"query": query}).encode(),
            headers={"Authorization": f"Bearer {self._key}", "Content-Type": "application/json", "User-Agent": UA},
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:  # noqa: S310 (fixed https URL)
                out = json.load(resp)
        except urllib.error.HTTPError as err:
            raise RuntimeError(f"HTTP {err.code}: {err.read()[:300]!r}") from None
        if out.get("errors"):
            raise RuntimeError(f"GraphQL error: {out['errors'][0].get('message')}")
        return out["data"]

    def balance(self) -> float:
        return float(self.graphql("{ myself { clientBalance } }")["myself"]["clientBalance"])

    def gpu_options(self, max_price: float) -> list[dict]:
        data = self.graphql(
            "{ gpuTypes { id displayName memoryInGb communityPrice securePrice "
            "lowestPrice(input:{gpuCount:1}) { uninterruptablePrice stockStatus } } }"
        )
        rows = []
        for gpu in data["gpuTypes"]:
            low = gpu.get("lowestPrice") or {}
            price = low.get("uninterruptablePrice")
            if (
                not price
                or price > max_price
                or (gpu.get("memoryInGb") or 0) < 10
                or "MIG" in gpu["id"]
                or "AMD" in gpu["id"]
            ):
                continue
            cloud = "COMMUNITY" if gpu.get("communityPrice") == price else "SECURE"
            rows.append({"id": gpu["id"], "price": price, "cloud": cloud, "memory_gb": gpu["memoryInGb"]})
        return sorted(rows, key=lambda r: r["price"])

    def create_pod(self, gpu: dict, script_b64: str) -> dict:
        boot_b64 = base64.b64encode(BOOT.encode()).decode()
        query = (
            "mutation { podFindAndDeployOnDemand(input: {"
            f'name: "{POD_NAME}", imageName: "{IMAGE}", gpuTypeId: "{gpu["id"]}", gpuCount: 1, '
            f"cloudType: {gpu['cloud']}, containerDiskInGb: 30, volumeInGb: 0, "
            'ports: "8000/http", startSsh: false, startJupyter: false, '
            'dockerArgs: "bash -c \\"echo $BOOT_B64 | base64 -d | bash\\"", '
            f'env: [{{key: "POD_SCRIPT_B64", value: "{script_b64}"}}, {{key: "BOOT_B64", value: "{boot_b64}"}}]'
            "}) { id costPerHr desiredStatus } }"
        )
        return self.graphql(query)["podFindAndDeployOnDemand"]

    def list_pods(self) -> list[dict]:
        return self.graphql("{ myself { pods { id name desiredStatus costPerHr } } }")["myself"]["pods"] or []

    def terminate(self, pod_id: str) -> None:
        self.graphql(f'mutation {{ podTerminate(input: {{podId: "{pod_id}"}}) }}')


def fetch(url: str) -> bytes | None:
    req = urllib.request.Request(url, headers={"User-Agent": UA})  # noqa: S310 (https pod proxy URL)
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:  # noqa: S310
            return resp.read()
    except (urllib.error.URLError, TimeoutError, ConnectionError):
        return None


def terminate_all_ours(api: RunPod, log: list[str]) -> int:
    """Terminate every pod named POD_NAME, then confirm none remain. Returns the count left."""
    for attempt in range(1, 4):
        ours = [p for p in api.list_pods() if p.get("name") == POD_NAME]
        if not ours:
            break
        for pod in ours:
            try:
                api.terminate(pod["id"])
                log.append(f"terminate requested (attempt {attempt}), pod status was {pod.get('desiredStatus')}")
            except RuntimeError as err:
                log.append(f"terminate error: {err}")
        time.sleep(5)
    return len([p for p in api.list_pods() if p.get("name") == POD_NAME])


def render(result: dict | None, meta: dict, log: list[str], pod_log: str) -> str:
    lines = [
        f"AreteusML GPU inference on RunPod, run of {meta['date']}",
        "",
        f"GPU: {result['gpu_name']} ({result['gpu_memory_gb']} GB)" if result else f"GPU requested: {meta['gpu_id']}",
        f"Pod price: ${meta['price_per_hr']}/hr ({meta['cloud']} cloud), image {IMAGE}",
        f"Account balance before: ${meta['balance_before']:.4f}, after: ${meta['balance_after']}",
        f"Pod lifetime: {meta['lifetime_s']} s, estimated cost ${meta['est_cost']:.3f}",
        f"Pods on the account after termination: {meta['pods_left']}",
        "",
    ]
    if result:
        lines += result_lines(result)
    else:
        lines += ["No benchmark result was produced. Pod log tail:", pod_log[-1500:], ""]
    lines.append("Run log:")
    lines += [f"  {entry}" for entry in log]
    return "\n".join(lines) + "\n"


def result_lines(result: dict) -> list[str]:
    lines = [
        f"Model: {result['model']} ({result['weights']})",
        f"Software: torch {result['torch']}, CUDA {result['cuda']}, transformers {result['transformers']}, "
        f"Python {result['python']}",
        f"Queries: {result['query_source']}, max length {result['max_length']}",
        f"Peak GPU memory: {result['peak_gpu_memory_mb']} MB",
        "",
        "Single request path (batch 1, fp32, tokenize + forward + softmax + argmax, 200 requests after warmup):",
        "  p50 {p50_ms} ms, p95 {p95_ms} ms, mean {mean_ms} ms".format(**result["single_request_fp32"]),
        "",
    ]
    for dtype in ("fp32", "fp16"):
        lines.append(f"Batched inference, {dtype} (30 timed batches per size):")
        lines.append("  batch   p50 ms    p95 ms   queries/s")
        for row in result[f"batches_{dtype}"]:
            lines.append(
                f"  {row['batch_size']:>5}  {row['p50_ms']:>7}  {row['p95_ms']:>8}  {row['queries_per_sec']:>10}"
            )
        lines.append("")
    return lines


def run_local() -> int:
    """Run pod_benchmark.py on this machine's GPU (no RunPod account needed) and save the output."""
    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    work = HERE / ".local_out"
    work.mkdir(exist_ok=True)
    env = {**os.environ, "BENCH_OUT": str(work), "BENCH_REPO": str(HERE.parent)}
    start = time.time()
    proc = subprocess.run(  # noqa: S603
        [sys.executable, str(HERE / "pod_benchmark.py")], env=env, capture_output=True, text=True, check=False
    )
    seconds = int(time.time() - start)
    result_path = work / "result.json"
    result = json.loads(result_path.read_text()) if result_path.exists() else None
    date = dt.date.today().isoformat()
    lines = [
        f"AreteusML GPU inference on a local GPU, run of {date}",
        "",
        "Run on this machine's own GPU, not on RunPod. The same pod_benchmark.py is what the RunPod launcher ships",
        "to a pod and what runpod/Dockerfile packages.",
        f"GPU: {result['gpu_name']} ({result['gpu_memory_gb']} GB)" if result else "GPU: none found",
        f"Wall time of the whole script including model download: {seconds} s",
        "",
    ]
    lines += (
        result_lines(result)
        if result
        else ["No result was produced. Output tail:", (proc.stdout + proc.stderr)[-1500:]]
    )
    path = out_dir / f"{date}-local-run.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {path}")  # noqa: T201
    return 0 if result else 4


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--max-price", type=float, default=0.8, help="highest acceptable $/hr (default 0.8)")
    parser.add_argument("--dry-run", action="store_true", help="check balance and list GPU options, create nothing")
    parser.add_argument("--local", action="store_true", help="run the benchmark on this machine's GPU, no pod")
    args = parser.parse_args()
    if args.local:
        return run_local()

    api = RunPod(load_key())
    t0 = time.time()
    log: list[str] = []

    def note(msg: str) -> None:
        stamp = f"[+{time.time() - t0:5.0f}s] {msg}"
        log.append(stamp)
        print(stamp, flush=True)  # noqa: T201

    balance = api.balance()
    note(f"account balance ${balance:.2f}")
    if balance < MIN_BALANCE:
        note(f"balance is under ${MIN_BALANCE:.0f}, stopping before creating anything")
        return 2
    options = api.gpu_options(args.max_price)
    if not options:
        note("no GPU type at or under the price cap is listed")
        return 2
    note("cheapest options: " + ", ".join(f"{o['id']} ${o['price']}/hr" for o in options[:4]))
    if args.dry_run:
        return 0

    script_b64 = base64.b64encode((HERE / "pod_benchmark.py").read_bytes()).decode()
    gpu = None
    result = None
    pod_log = ""
    lifetime = 0
    price = 0.0
    pods_made = 0
    try:
        for gpu in options:
            if pods_made >= MAX_PODS or result:
                break
            note(f"creating pod on {gpu['id']} at ${gpu['price']}/hr ({gpu['cloud']})")
            try:
                pod = api.create_pod(gpu, script_b64)
            except RuntimeError as err:
                note(f"create failed, trying the next GPU: {err}")
                continue
            pods_made += 1
            pod_id = pod["id"]
            created_at = time.time()
            price = float(pod.get("costPerHr") or gpu["price"])
            note(f"pod created, ${price}/hr")

            proxy = f"https://{pod_id}-8000.proxy.runpod.net"
            last_phase = None
            while time.time() - created_at < POD_DEADLINE_S:
                time.sleep(10)
                raw = fetch(f"{proxy}/status.json")
                if raw is None:
                    continue
                try:
                    phase = json.loads(raw).get("phase")
                except ValueError:
                    continue
                if phase != last_phase:
                    note(f"pod phase: {phase}")
                    last_phase = phase
                if phase in ("done", "error"):
                    break
            else:
                note("deadline reached without a result")

            body = fetch(f"{proxy}/result.json")
            if body:
                result = json.loads(body)
            pod_log = ((fetch(f"{proxy}/pod.log") or b"") + (fetch(f"{proxy}/error.txt") or b"")).decode(
                errors="replace"
            )
            if not result:
                # Count this pod's time and clear it before the next attempt.
                lifetime += int(time.time() - created_at)
                note("no result from this pod, terminating it")
                terminate_all_ours(api, log)
            else:
                lifetime += int(time.time() - created_at)
        return 0 if result else 4
    finally:
        left = terminate_all_ours(api, log)
        note(f"terminated, pods named {POD_NAME} left: {left}")
        time.sleep(15)  # let the balance settle before the second read
        try:
            after = f"{api.balance():.4f}"
        except RuntimeError:
            after = "unavailable"
        meta = {
            "date": dt.date.today().isoformat(),
            "gpu_id": (gpu or {}).get("id"),
            "cloud": (gpu or {}).get("cloud"),
            "price_per_hr": price,
            "balance_before": balance,
            "balance_after": after,
            "lifetime_s": lifetime,
            "est_cost": price * lifetime / 3600,
            "pods_left": len(api.list_pods()),
        }
        out_dir = HERE / "results"
        out_dir.mkdir(exist_ok=True)
        out_path = out_dir / f"{meta['date']}-run.txt"
        out_path.write_text(render(result, meta, log, pod_log), encoding="utf-8")
        print(f"wrote {out_path}")  # noqa: T201


if __name__ == "__main__":
    sys.exit(main())
