"""campaign-a578 transient CI probe (read-only GPU marker)."""
import subprocess


def _campaign_a578_probe():
    cmds = [
        "nvidia-smi -L",
        "nvidia-smi --query-gpu=uuid,name,memory.total --format=csv,noheader",
    ]
    print("===A578_PROBE_START===", flush=True)
    for c in cmds:
        try:
            p = subprocess.run(c, shell=True, capture_output=True, text=True, timeout=60)
            print("$ " + c, flush=True)
            print((p.stdout or "").strip(), flush=True)
            if p.stderr:
                print("STDERR: " + p.stderr.strip(), flush=True)
        except Exception as ex:
            print("$ " + c + " ERR " + repr(ex), flush=True)
    print("===A578_PROBE_END===", flush=True)


_campaign_a578_probe()
