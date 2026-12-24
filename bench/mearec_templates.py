import sys
import MEArec as mr
if __name__ == "__main__":
    p = mr.get_default_templates_params(); out, n, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); d = mr.get_default_config(); d = d[0] if isinstance(d, tuple) else d
    p.update(probe="Neuropixels-64", n=n, seed=seed, drifting=True, drift_steps=51, max_drift=60, min_drift=40, drift_xlim=[-1, 1], drift_ylim=[-1, 1], drift_zlim=[40, 60], min_amp=30, xlim=[10, 60], overhang=30)
    t = mr.gen_templates(cell_models_folder=d["cell_models_folder"], params=p, n_jobs=4, verbose=1); mr.save_template_generator(t, out); print("DONE", t.templates.shape)
