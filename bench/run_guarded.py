"""run_guarded.py <time limit s> <memory limit GB> <command>...: runs a command. Stops it, and only the processes it started, when it takes too long (exit code 124) or when together they use too much memory (exit code 137)."""
import ctypes, os, signal, subprocess, sys, time
lib = ctypes.CDLL("/usr/lib/libproc.dylib")


def footprint(pid):
    b = (ctypes.c_uint64 * 64)()  # struct rusage_info_v0: 16 bytes of uuid, then 8-byte fields; the eighth is ri_phys_footprint, which includes compressed and swapped memory
    return b[2 + 7] if lib.proc_pid_rusage(pid, 0, ctypes.byref(b)) == 0 else 0


def family(root, known):
    """The command and everything it started; `known` keeps processes whose parent has ended."""
    kids = {}; alive = {}
    for l in subprocess.run(["/bin/ps", "-A", "-o", "pid=,ppid=,lstart="], capture_output=True, text=True).stdout.splitlines():
        p, q, t = l.split(None, 2); alive[int(p)] = t; kids.setdefault(int(q), []).append(int(p))
    todo = [root] + [p for p, t in known.items() if alive.get(p) == t]; out = {}
    while todo:
        p = todo.pop()
        if p in out or p not in alive: continue
        out[p] = alive[p]; todo += kids.get(p, [])
    return out


if __name__ == "__main__":
    limit, gb = float(sys.argv[1]), float(sys.argv[2]); p = subprocess.Popen(sys.argv[3:]); t = time.time(); known = {}; code = None
    while code is None:
        try: code = p.wait(3); break
        except subprocess.TimeoutExpired: pass
        known = family(p.pid, known); m = sum(map(footprint, known)) / 1e9
        if m > gb or time.time() - t > limit:
            print(f"STOPPED after {time.time() - t:.0f} s with {m:.0f} GB in use", flush=True); code = 137 if m > gb else 124
            for s in (signal.SIGTERM, signal.SIGKILL):
                for q in family(p.pid, known):
                    try: os.kill(q, s)
                    except ProcessLookupError: pass
                time.sleep(5)
    sys.exit(code if code >= 0 else 128 - code)
