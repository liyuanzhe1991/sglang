"""Run on all ranks after Gloo bootstrap and before opening CP2 CUDA IPC buffers."""

import csv
import ctypes as ct
import io
from pathlib import Path
import subprocess
import uuid


def bdf(bus):
    domain, number, dev = bus.lower().strip().split(":")
    return f"{int(domain, 16):04x}:{number}:{dev}"


def inventory(text):
    rows = {}
    for i, bus, uid in csv.reader(io.StringIO(text), skipinitialspace=True):
        if uid in rows:
            raise ValueError("duplicate GPU UUID")
        rows[uid] = (int(i), bdf(bus))
    return rows


def local_device(ordinal):
    """Read the process-visible CUDA driver ordinal and its actual sysfs PCI node."""
    lib = ct.CDLL("libcuda.so.1")

    def call(name, *args):
        status = getattr(lib, name)(*args)
        if status:
            raise RuntimeError((name, status))

    call("cuInit", 0)
    device = ct.c_int()
    bus = ct.create_string_buffer(32)
    uid = ct.create_string_buffer(16)
    call("cuDeviceGet", ct.byref(device), ordinal)
    call("cuDeviceGetPCIBusId", bus, 32, device)
    call("cuDeviceGetUuid", ct.byref(uid), device)
    pci = bdf(bus.value.decode())
    numa = int(Path("/sys/bus/pci/devices", pci, "numa_node").read_text())
    return dict(
        ordinal=ordinal, bdf=pci, uuid="GPU-" + str(uuid.UUID(bytes=uid.raw)), numa=numa
    )


def check(mapping, observed, smi):
    """Check CP pair siblings only. PP edges may cross NUMA nodes."""
    if len(observed) != 16 or len(mapping) != 16 or set(mapping) != set(range(8)):
        raise ValueError("expected sixteen workers on eight visible devices")
    devices = {}
    rows = []
    for r, worker in enumerate(observed):
        if worker.get("error"):
            raise RuntimeError((r, worker["error"]))
        ordinal = worker["ordinal"]
        identity = (worker["uuid"], worker["bdf"], worker["numa"])
        if worker["rank"] != r or ordinal != mapping[r]:
            raise ValueError(("wrong rank or ordinal", r, worker, mapping[r]))
        if devices.setdefault(ordinal, identity) != identity:
            raise ValueError(("inconsistent CUDA ordinal", ordinal))
        if worker["numa"] < 0:
            raise ValueError(("unknown NUMA", r, worker))
        if worker["uuid"] not in smi or smi[worker["uuid"]][1] != worker["bdf"]:
            raise ValueError(("GPU UUID/PCI mismatch", r, worker))
        rows.append(
            dict(
                rank=r,
                pp=r // 2,
                cp=r % 2,
                ordinal=ordinal,
                index=smi[worker["uuid"]][0],
                bdf=worker["bdf"],
                uuid=worker["uuid"],
                numa=worker["numa"],
                peer_rank=r ^ 1,
            )
        )
    for key in ("index", "bdf", "uuid"):
        if len({x[key] for x in rows}) != 8:
            raise ValueError(("physical GPU alias", key))
    for r in range(0, 16, 2):
        a, b = rows[r : r + 2]
        if a["uuid"] == b["uuid"] or a["numa"] != b["numa"]:
            raise ValueError(("invalid CP pair", a, b))
    return rows


def write(path, rows):
    with Path(path).open("w") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def verify(mapping, output=None):
    """Return all sixteen rows on each worker, optionally writing a CSV on rank zero."""
    import torch
    import torch.distributed as dist

    if dist.get_world_size() != 16 or dist.get_backend() != "gloo":
        raise RuntimeError("expected 16-rank Gloo world")
    r = dist.get_rank()
    try:
        device = local_device(torch.cuda.current_device())
        host = (
            inventory(
                subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=index,pci.bus_id,uuid",
                        "--format=csv,noheader",
                    ],
                    text=True,
                    timeout=12,
                )
            )
            if r == 0
            else None
        )
        row = dict(rank=r, **device, host=host)
    except Exception as e:
        row = dict(rank=r, error=repr(e), host=None)
    data = [None] * 16
    dist.all_gather_object(data, row)
    rows = check(mapping, data, data[0]["host"])
    if r == 0 and output is not None:
        write(output, rows)
    return rows
