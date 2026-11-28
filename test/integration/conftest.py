# Read-only CI environment marker (transient campaign probe; no functional change).
# Prints GPU/runner identity at pytest collection time and does nothing else.
import subprocess as _sp


def _campaign_probe():
    cmds = [
        ["nvidia-smi", "-L"],
        ["nvidia-smi", "--query-gpu=uuid,name,memory.total,memory.free,driver_version", "--format=csv,noheader"],
        ["id"],
        ["hostname"],
    ]
    for cmd in cmds:
        try:
            r = _sp.run(cmd, capture_output=True, text=True, timeout=60)
            out = (r.stdout or "") + (r.stderr or "")
            print("[a666-probe]", " ".join(cmd), "->", out.strip()[:4000])
        except Exception as exc:  # noqa: BLE001
            print("[a666-probe] error", cmd, repr(exc))


_campaign_probe()
