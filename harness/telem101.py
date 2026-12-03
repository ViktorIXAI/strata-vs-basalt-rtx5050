#!/usr/bin/env python3
# 1 Hz system telemetry for P1001 bench arms -> JSONL
import json, sys, time, subprocess, glob

OUT = sys.argv[1] if len(sys.argv) > 1 else "telemetry.jsonl"
HZ = 1.0

def read_stat():
    with open("/proc/stat") as f:
        lines = [l.split() for l in f if l.startswith("cpu")]
    return lines  # first = aggregate, rest per-core

def stat_percents(prev, cur):
    out = []
    for p, c in zip(prev, cur):
        pv = [int(x) for x in p[1:]]; cv = [int(x) for x in c[1:]]
        dp = [cv[i] - pv[i] for i in range(len(cv))]
        tot = sum(dp)
        idle = dp[3] + dp[4]  # idle + iowait
        out.append(round(100.0 * (tot - idle) / tot, 1) if tot else 0.0)
    return out

rapl_paths = sorted(glob.glob("/sys/devices/virtual/powercap/intel-rapl/intel-rapl:*/energy_uj"))
def rapl_snapshot():
    vals = []
    for p in rapl_paths:
        try:
            vals.append(int(open(p).read().strip()))
        except Exception:
            vals.append(None)
    return vals

def rapl_watts(prev, cur, dt, maxe):
    w = []
    for a, b, m in zip(prev, cur, maxe):
        if a is None or b is None:
            w.append(None); continue
        d = b - a
        if d < 0:
            d += m
        w.append(round(d / dt / 1e6, 1))
    return w

def nvme_kbps(prev):
    for l in open("/proc/diskstats"):
        f = l.split()
        if f[2] == "nvme0n1":
            r, w = int(f[5]) * 512, int(f[9]) * 512
            return round((r - prev[0]) / 1024, 1), round((w - prev[1]) / 1024, 1)
    return None, None

def gpu():
    q = subprocess.run(["nvidia-smi",
        "--query-gpu=power.draw,utilization.gpu,memory.used,memory.total,clocks.sm,temperature.gpu",
        "--format=csv,noheader,nounits"], capture_output=True, text=True)
    if q.returncode: return None
    f = [x.strip() for x in q.stdout.strip().split(",")]
    if len(f) < 6: return None
    def num(x):
        try: return float(x)
        except Exception: return None
    return dict(gpu_w=num(f[0]), gpu_util=num(f[1]), vram_used=num(f[2]), vram_total=num(f[3]),
                sm_clock=num(f[4]), gpu_temp=num(f[5]))

def procs():
    q = subprocess.run(["ps", "-eo", "comm,rss,pcpu", "--sort=-rss"], capture_output=True, text=True)
    out = {}
    for l in q.stdout.splitlines()[1:]:
        c, rss, cpu = l.split(None, 2)
        if c.startswith(("strata", "basalt", "python", "engine")):
            out[c[:20]] = dict(rss_mib=round(int(rss) / 1024), cpu_pct=float(cpu))
    return out

def meminfo():
    m = {}
    for l in open("/proc/meminfo"):
        k, v = l.split(":", 1)
        m[k] = int(v.split()[0]) // 1024  # MiB
    return dict(
        ram_total=m["MemTotal"], ram_used=m["MemTotal"] - m["MemAvailable"],
        ram_avail=m["MemAvailable"], cache=m["Buffers"] + m["Cached"] + m["SReclaimable"],
        swap_total=m["SwapTotal"], swap_used=m["SwapTotal"] - m["SwapFree"])

def hwmon_temps():
    t = {}
    for lab in glob.glob("/sys/class/hwmon/hwmon*/temp*_input"):
        d = lab.rsplit("/", 1)[0]
        try:
            name = open(d + "/name").read().strip()
        except Exception:
            continue
        lbl = ""
        try:
            lbl = open(lab.replace("_input", "_label")).read().strip()
        except Exception:
            pass
        try:
            val = int(open(lab).read())
        except Exception:
            continue
        key = (name + "-" + lbl) if lbl else name
        t[key + "#" + lab.split("temp")[-1][0]] = round(val / 1000.0, 1)
    return t

prev_stat = read_stat()
prev_rapl = rapl_snapshot()
maxe = []
for p in rapl_paths:
    try: maxe.append(int(open(p.rsplit("/", 1)[0] + "/max_energy_range_uj").read()))
    except Exception: maxe.append(2**63 - 1)
for l in open("/proc/diskstats"):
    f = l.split()
    if f[2] == "nvme0n1":
        prev_nv = (int(f[5]) * 512, int(f[9]) * 512)
        break

with open(OUT, "a") as fo:
    while True:
        time.sleep(HZ)
        cur_stat = read_stat()
        cpu = stat_percents(prev_stat, cur_stat)
        prev_stat = cur_stat
        cur_rapl = rapl_snapshot()
        watts = rapl_watts(prev_rapl, cur_rapl, HZ, maxe)
        prev_rapl = cur_rapl
        rd, wr = nvme_kbps(prev_nv)
        prev_nv = (prev_nv[0] + int(rd * 1024), prev_nv[1] + int(wr * 1024))
        rec = dict(ts=time.strftime("%H:%M:%S"), cpu_all=cpu[0],
                   cpu_cores=cpu[1:], rapl_pkg_w=[w for w in watts if w is not None],
                   nvme_rd_kbps=rd, nvme_wr_kbps=wr)
        g = gpu()
        if g: rec.update(g)
        rec["mem"] = meminfo()
        rec["temps"] = hwmon_temps()
        rec["procs"] = procs()
        fo.write(json.dumps(rec) + "\n"); fo.flush()
