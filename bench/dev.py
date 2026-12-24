import sys, json, numpy as np
sys.path.insert(0, "."); sys.path.insert(0, "bench"); from tidesort.preprocess import Recording; from tidesort.sort import Sorter; from score import score, summary
if __name__ == "__main__":
    d = sys.argv[1]; it = int(sys.argv[2]) if len(sys.argv) > 2 else 5; z = np.load(d + "/gt.npz"); rec = Recording(d + "/data.bin", z["geom"])
    dr = z["drift"] - 20; f = max(1, round(len(dr) / rec.n_chunks)); dr = dr.reshape(-1, f, 9).mean(1); gr = rec.geom[np.linspace(0, rec.nc - 1, 11)[1:-1].astype(int), 1]
    def mo():
        E = np.stack([s.motion.at(np.arange(rec.n_chunks) * 60000 + 30000, g) for g in gr], 1); E = E - np.median(E, 0); G = dr - np.median(dr, 0); return "motion rms err %.2f slope %.2f" % (np.sqrt(((E - G) ** 2).mean()), np.polyfit(G.ravel(), E.ravel(), 1)[0] if G.std() > 0 else 0)
    def ev(st, cl): r = score(z["st"], z["cl"], st, cl); print("    ", json.dumps(summary(r)), "med fn/fp", np.median(r["fn"]).round(3), np.median(r["fp"]).round(3), mo(), flush=True); ev.r = r
    s = Sorter(rec); r = s.run(d + "/tide", iters=it, cache=d + "/cache", evaluate=ev); x = ev.r; bad = np.flatnonzero(x["score"] < .8); np.savez(d + "/tide_last.npz", TT=s.TT, pk=s.pk, depth=s.depth, disp=s.motion.disp)
    print(json.dumps(summary(x, r["st"], r["cl"]))); print("missed: unit score fn fp n amp"); [print(u, x["score"][u].round(2), x["fn"][u].round(2), x["fp"][u].round(2), x["n"][u], z["amp"][u].round(1)) for u in bad[:40]]
