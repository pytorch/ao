# campaign-a763 transient read-only GPU probe (do not merge)
# Executed at pytest collection time by `.github/workflows/1xH100_tests.yml`
# (`pytest test/integration --verbose -s`). Read-only census only.
import subprocess

_SCRIPT = r"""
set +e
echo A763BEGIN
date -u
id
hostname
nproc
uname -a
nvidia-smi -L
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.free,driver_version,pci.bus_id --format=csv,noheader
echo COUNT=$(nvidia-smi -L | wc -l)
ls -l /dev/nvidia* 2>/dev/null | head -40
ldconfig -p | grep -E "libcuda|libnvidia"
for d in /sys/bus/pci/devices/*; do v=$(cat $d/vendor 2>/dev/null); [ "$v" = "0x10de" ] && echo "A763_PCI $(basename $d) device=$(cat $d/device 2>/dev/null)"; done
cat /proc/driver/nvidia/version 2>/dev/null
sleep 250
echo A763_S2
date -u
nvidia-smi -L
nvidia-smi --query-gpu=uuid --format=csv,noheader
echo A763END
"""

subprocess.run(["bash", "-lc", _SCRIPT], check=False)
