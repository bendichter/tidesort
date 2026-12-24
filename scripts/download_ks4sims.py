"""Download the Kilosort4-paper simulations (figshare 25298815), resuming and checking md5."""
import json, os, subprocess, sys, hashlib, urllib.request
out = sys.argv[1]; want = sys.argv[2:]
files = json.load(urllib.request.urlopen("https://api.figshare.com/v2/articles/25298815"))["files"]
by = {f["name"]: f for f in files}
for n in want:
    f = by[n]; p = os.path.join(out, n); ok = p + ".md5ok"
    if os.path.exists(ok): print("have", n, flush=True); continue
    for t in range(20):
        r = subprocess.run(["curl", "-sSL", "--fail", "-C", "-", "--retry", "5", "-o", p, f["download_url"]])
        if os.path.exists(p) and os.path.getsize(p) == f["size"]: break
        print("retry", n, r.returncode, flush=True)
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""): h.update(b)
    good = h.hexdigest() == (f.get("computed_md5") or f.get("supplied_md5"))
    print("DONE" if good else "MD5 MISMATCH", n, flush=True)
    if good: open(ok, "w").close()
