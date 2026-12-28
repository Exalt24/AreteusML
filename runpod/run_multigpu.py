"""Rent one RunPod pod with two GPUs, run llm/multigpu_compare.py on it, always terminate it.

    RUNPOD_API_KEY=... python runpod/run_multigpu.py [--max-price 1.5] [--dry-run]   (from the repo root)

vLLM is pinned to 0.11.0: it is built for the CUDA 12.8 of the image, while the newest wheels need a newer host driver.
The pod clones the public repo and receives the local copies of the multi-GPU scripts. It also removes itself
after 55 minutes, so a launcher that dies cannot leave it billing. Results are written to docs/llm/.
The key is read the same way as in run_gpu_inference.py and is never printed or written.
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_gpu_inference import IMAGE, RunPod, fetch, load_key  # noqa: E402

POD_NAME = "areteusml-multigpu"
DEADLINE_S = 50 * 60
SHIPPED = ["llm/train_ddp.py", "llm/eval_vllm.py", "llm/multigpu_compare.py"]
BOOT = """mkdir -p /out && (python -m http.server 8000 --directory /out &)
(sleep 3300; runpodctl remove pod $RUNPOD_POD_ID) &
echo '{"phase": "install"}' > /out/status.json
git clone --depth 1 https://github.com/Exalt24/AreteusML /work > /out/clone.log 2>&1
cd /work
i=0
for f in FILES; do v="F$i"; printf '%s' "${!v}" | base64 -d > "$f"; i=$((i+1)); done
python -m venv /venv
/venv/bin/pip install -q vllm==0.11.0 'transformers>=4.56,<5' peft bitsandbytes accelerate pandas pyarrow scikit-learn > /out/pip.log 2>&1 \\
  || { echo '{"phase": "error"}' > /out/status.json; sleep infinity; }
/venv/bin/python -m llm.multigpu_compare --out /out > /out/pod.log 2>&1
sleep infinity
"""


def options(api: RunPod, max_price: float) -> list[dict]:
    """GPU types that can be rented in pairs on either cloud, cheapest listed price first. The price is for both cards."""
    data = api.graphql(
        "{ gpuTypes { id memoryInGb communityPrice securePrice maxGpuCountCommunityCloud maxGpuCountSecureCloud } }"
    )
    rows = []
    for gpu in data["gpuTypes"]:
        prices = [
            gpu[price]
            for price, count in (
                ("communityPrice", "maxGpuCountCommunityCloud"),
                ("securePrice", "maxGpuCountSecureCloud"),
            )
            if gpu.get(price) and (gpu.get(count) or 0) >= 2
        ]
        if not prices or 2 * min(prices) > max_price:
            continue
        if not 16 <= (gpu.get("memoryInGb") or 0) <= 48 or "MIG" in gpu["id"] or "NVIDIA" not in gpu["id"]:
            continue
        rows.append({"id": gpu["id"], "price": round(2 * min(prices), 3)})
    return sorted(rows, key=lambda r: r["price"])


def create_pod(api: RunPod, gpu: dict) -> dict:
    env = {f"F{i}": base64.b64encode((HERE.parent / p).read_bytes()).decode() for i, p in enumerate(SHIPPED)}
    env["BOOT_B64"] = base64.b64encode(BOOT.replace("FILES", " ".join(SHIPPED)).encode()).decode()
    env_gql = ", ".join(f'{{key: "{k}", value: "{v}"}}' for k, v in env.items())
    query = (
        "mutation { podFindAndDeployOnDemand(input: {"
        f'name: "{POD_NAME}", imageName: "{IMAGE}", gpuTypeId: "{gpu["id"]}", gpuCount: 2, '
        "cloudType: ALL, containerDiskInGb: 50, volumeInGb: 0, "
        'allowedCudaVersions: ["12.8", "12.9", "13.0"], '
        'ports: "8000/http", startSsh: false, startJupyter: false, '
        'dockerArgs: "bash -c \\"echo $BOOT_B64 | base64 -d | bash\\"", '
        f"env: [{env_gql}]"
        "}) { id costPerHr } }"
    )
    return api.graphql(query)["podFindAndDeployOnDemand"]


def ours(api: RunPod) -> list[dict]:
    return [p for p in api.list_pods() if p.get("name") == POD_NAME]


def terminate_all(api: RunPod) -> int:
    for _ in range(3):
        left = ours(api)
        if not left:
            return 0
        for pod in left:
            try:
                api.terminate(pod["id"])
            except RuntimeError as err:
                print(f"terminate error: {err}", flush=True)  # noqa: T201
        time.sleep(5)
    return len(ours(api))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--max-price", type=float, default=1.5, help="highest acceptable $/hr for the pair")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    api = RunPod(load_key())
    t0 = time.time()

    def note(msg: str) -> None:
        print(f"[+{time.time() - t0:5.0f}s] {msg}", flush=True)  # noqa: T201

    balance = api.balance()
    found = options(api, a.max_price)
    note(f"balance ${balance:.2f}; pairs: " + ", ".join(f"{o['id']} ${o['price']}/hr" for o in found[:5]))
    if a.dry_run:
        return 0
    if balance < 2 or not found or ours(api):
        note("not creating a pod: balance under $2, no pair under the price cap, or one is already running")
        return 2

    result, pod_log, price = None, "", 0.0
    try:
        pod = None
        for gpu in found:
            try:
                pod = create_pod(api, gpu)
                break
            except RuntimeError as err:
                note(f"{gpu['id']} could not be rented: {err}")
        if pod is None:
            return 2
        price = float(pod.get("costPerHr") or gpu["price"])
        note(f"pod created on two {gpu['id']} at ${price}/hr")
        if price > a.max_price:
            note("the pod costs more than the cap")
            return 2
        proxy = f"https://{pod['id']}-8000.proxy.runpod.net"
        started, last = time.time(), None
        while time.time() - started < DEADLINE_S:
            time.sleep(20)
            try:
                phase = json.loads(fetch(f"{proxy}/status.json") or b"{}").get("phase")
            except ValueError:
                continue
            if phase and phase != last:
                note(f"pod phase: {phase}")
                last = phase
            if phase in ("done", "error"):
                break
        else:
            note("deadline reached")
        body = fetch(f"{proxy}/result.json")
        result = json.loads(body) if body else None
        if body:  # keep whatever finished, even from a run that failed part way
            (HERE.parent / "out").mkdir(exist_ok=True)
            (HERE.parent / "out" / "multigpu-last-result.json").write_bytes(body)
        if last != "done":
            pod_log = "".join(
                (fetch(f"{proxy}/{n}") or b"").decode(errors="replace")[-4000:]
                for n in ("pip.log", "pod.log", "error.txt")
            )
    finally:
        note(f"terminated, pods left: {terminate_all(api)}")

    if pod_log:
        print(pod_log, flush=True)  # noqa: T201
    if not result or "eval_adapter2_tp2" not in result:
        note("no complete result")
        return 4
    out = HERE.parent / "docs" / "llm"
    (out / "logs").mkdir(parents=True, exist_ok=True)
    result["price_per_hr_usd"] = price
    lines = result.pop("log")
    (out / "logs" / "multigpu-runpod.log").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    (out / "results-multigpu.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    note("wrote docs/llm/results-multigpu.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
