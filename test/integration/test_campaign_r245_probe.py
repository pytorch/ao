"""Transient campaign-owned read-only GPU identity probe (R245). Removed with the branch."""
import datetime
import socket
import subprocess


def _run(cmd):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=60)
        return (p.stdout or "").strip() or (p.stderr or "").strip()
    except Exception as e:  # pragma: no cover
        return "ERR:%r" % (e,)


def test_campaign_r245_probe():
    print("R245_BEGIN", flush=True)
    print("R245_DATE", datetime.datetime.now(datetime.timezone.utc).isoformat(), flush=True)
    print("R245_ID", _run("id"), flush=True)
    print("R245_HOST", socket.gethostname(), flush=True)
    print("R245_SMI_L", _run("nvidia-smi -L"), flush=True)
    print("R245_SMI_Q", _run("nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.free,driver_version --format=csv,noheader"), flush=True)
    print("R245_APPS", _run("nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader"), flush=True)
    print("R245_DEV", _run("ls -l /dev/nvidia*"), flush=True)
    print("R245_END", flush=True)
    assert True
