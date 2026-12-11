"""
ScoutField demonstration.

Run:
    make app            # files from the public artefact store (hosted tiers)
    make app-offline    # files from the offline folder (laptop, no network)

What it demonstrates
--------------------
Not "here is a leaf classifier": that is a solved problem and demonstrating it
proves nothing about this work. The demonstration is the *coupling*: that a
miscalibrated classifier changes where a planner chooses to fly and how much
disease it finds per unit of energy (abstract units, not joules).

Four panels, in this order:

1. **Classify.** A sample or uploaded leaf image; the probability, the prediction
   and the raw logit. The temperature slider is the experiment's T, relative to the
   temperature fitted on field imagery, so T = 1 is the calibrated probability. The
   prediction does not move as the slider does, only the confidence.

2. **Plan.** Lawnmower, GreedyEntropy and PPO fly the same simulated field at the
   chosen T and τ. Every observation is a real logit from the PlantDoc
   ``shift_eval`` pool, scaled as the evaluation sweep scaled it.

3. **Compare.** The measured detections per energy unit against T, with intervals, and
   the degradation over the three spans, read from the run's ``summary.json``:
   never hard-coded, never edited by hand.

4. **Analyse your leaves.** A visitor's own photographs, as a batch, through the
   same deployed path: calibrated probability, the same image at the sweep's
   lowest and highest T, the raw logit, an "uncertain" flag tied to τ, a batch
   summary and a downloadable report. Uploads stay in memory and never reach disk
   or the store; the limits in ``demo.upload`` keep memory bounded.

Honesty in the interface
-------------------------
If the learned planner loses to the lawnmower baseline, the demonstration shows it
losing. It shows what the experiment measured, under the conditions it measured,
and labels what is simulated. Each panel says whether it computes live, on this
server, or shows stored results of the run.

Where files come from is a setting (``demo.source`` in configs/deployment.yaml, or
the ``SCOUTFIELD_DEMO_SOURCE`` environment variable): the public store, or the
offline folder. The code path is the same. Nothing here imports PyTorch.

Visual identity: Forest #2C5F2D, Moss #97BC62, Tint #EEF3EA, Ink #1F2A1F. Planner
colours, markers and names come from ``scoutfield.analysis.planner_style``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

# `streamlit run` puts this file's folder on the import path, not the repository root.
# Hosted copies run the clone without installing it (scoutfield/app/requirements.txt
# lists only third-party packages), so the root is added here to make `scoutfield`
# and the configs under it importable and findable.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

FOREST, MOSS, TINT, INK, MUTED = "#2C5F2D", "#97BC62", "#EEF3EA", "#1F2A1F", "#6B7A6B"
TRUTH = "#B03A2E"

LIVE = ("**Computed live.** This panel runs on this server now, from the stored "
        "classifier and pool; nothing it shows is read from the run's results.")


# --------------------------------------------------------------- resources

def _resources(st):
    """Everything read once per server process and shared by every session.

    Every cached loader takes ``stamp``, a fingerprint of the config files the app
    reads (``demo.config_stamp``). Streamlit keys its caches on a function's code
    and arguments, not on the files the function reads, so without the stamp a
    hosted app that redeploys after a config change keeps serving the config it
    loaded before: a setting added to a YAML file is then missing at run time. With
    it, a changed config file is a new cache key and everything is reloaded.
    """
    from scoutfield.app import demo

    stamp = demo.config_stamp()

    @st.cache_resource(show_spinner=False)
    def _config(stamp: str):
        return demo.deployment_config()

    @st.cache_resource(show_spinner="Opening the artefact store")
    def _store(stamp: str):
        return demo.open_store(_config(stamp))

    @st.cache_resource(show_spinner=False)
    def _settings(stamp: str):
        return demo.load_settings()

    @st.cache_resource(show_spinner="Loading the classifier")
    def _classifier(stamp: str):
        from scoutfield.app.inference import ScoutFieldInference

        cfg, store = _config(stamp), _store(stamp)
        path = store.pull(str(cfg["stage"]), str(cfg.section("export")["classifier_file"]))
        return ScoutFieldInference.from_results(
            path, condition=_settings(stamp).reference_condition, store=store)

    @st.cache_resource(show_spinner="Loading the logit pool")
    def _pool(stamp: str):
        return demo.load_pool(_settings(stamp).pool_split, store=_store(stamp))

    @st.cache_resource(show_spinner=False)
    def _reference_temperature(stamp: str):
        return demo.fitted_temperature(_settings(stamp).reference_condition,
                                       store=_store(stamp))

    @st.cache_resource(show_spinner=False)
    def _calibration_prevalence(stamp: str):
        return demo.calibration_prevalence(_settings(stamp).reference_condition,
                                           store=_store(stamp))

    @st.cache_resource(show_spinner="Loading the PPO policy")
    def _policy(stamp: str):
        return demo.load_policy(_store(stamp), _config(stamp))

    @st.cache_data(show_spinner=False)
    def _summary(stamp: str):
        cfg = _config(stamp).section("demo")["summary"]
        return _store(stamp).pull_json(str(cfg["stage"]), str(cfg["name"]))

    @st.cache_data(show_spinner=False)
    def _samples(stamp: str):
        """Sample images: those filed in the store, then laptop-only ones."""
        cfg, store = _config(stamp), _store(stamp)
        out = []
        files = demo.sample_files(store, cfg)
        if files:
            stage, listing = files[0]
            for s in store.pull_json(stage, listing)["samples"]:
                out.append({**s, "path": str(store.pull(stage, s["store_name"]))})
        if demo.demo_source(cfg) == "offline":
            out += [{**s, "path": str(s["path"])} for s in demo.local_samples(cfg)]
        return out

    loaders = {"config": _config, "store": _store, "settings": _settings,
               "classifier": _classifier, "pool": _pool,
               "reference_temperature": _reference_temperature,
               "calibration_prevalence": _calibration_prevalence, "policy": _policy,
               "summary": _summary, "samples": _samples}
    res = {name: (lambda f=f: f(stamp)) for name, f in loaders.items()}
    res["stamp"] = stamp
    return res


def _check_store(st, res) -> bool:
    """Stop with a clear message, naming where it looked, if the files are unreachable."""
    from scoutfield.app import demo

    try:
        store = res["store"]()
        manifest = store.manifest()
        missing = [f"{s}/{n}" for s, n in demo.required_files(res["config"]())
                   if n not in manifest.get("stages", {}).get(s, {}).get("files", {})]
    except Exception as exc:  # noqa: BLE001 - shown on the page, never swallowed
        from scoutfield.utils.artifacts import load_settings

        url = f"https://huggingface.co/datasets/{load_settings()['hub_repo']}"
        st.error(f"The demonstration's files could not be read. {exc}")
        st.caption(f"Hosted: the public artefact store {url} must be reachable. "
                   f"Laptop: run `{demo.FILL_COMMAND}` once while online, then start "
                   "with SCOUTFIELD_DEMO_SOURCE=offline.")
        return False
    if missing:
        st.error(f"Run {store.run_id} in {store.backend.description} does not list "
                 f"{', '.join(missing)}. File them first (docs/REPRODUCING.md, step 8).")
        return False
    return True


# ------------------------------------------------------------------ panels

def _classify_panel(st, res) -> None:
    """Panel 1: the mechanism, made visible in one slider."""
    st.subheader("1. Classify")
    st.caption(LIVE + " The image goes through the exported classifier at the chosen T.")
    settings = res["settings"]()
    model = res["classifier"]()
    samples = res["samples"]()

    from PIL import Image

    names = ["Upload your own image"] + [
        f"{s['dataset']}: {s['class_folder']} ({s['true_label']})" for s in samples]
    choice = st.selectbox("leaf image", range(len(names)), format_func=names.__getitem__,
                          index=1 if samples else 0)
    sample = samples[choice - 1] if choice > 0 else None
    if sample is None:
        upload = st.file_uploader("upload a leaf image", type=["jpg", "jpeg", "png"])
        if upload is None:
            st.caption("Upload a leaf image to see the probability move while the "
                       "prediction stays put.")
            return
        image = Image.open(upload).convert("RGB")
    else:
        with Image.open(sample["path"]) as im:
            image = im.convert("RGB")

    temperature = st.slider("temperature T (relative to the calibrated point)",
                            min(settings.temperatures), max(settings.temperatures), 1.0, 0.1)
    result = model.predict(image, relative_temperature=temperature)

    left, right = st.columns([1, 2])
    left.image(image, width=260)
    with right:
        a, b, c = st.columns(3)
        a.metric("probability of disease", f"{result['probability']:.3f}")
        b.metric("prediction", "diseased" if result["prediction"] else "healthy")
        c.metric("raw logit", f"{result['logit']:+.3f}")
        if sample is not None:
            st.caption(f"True class: **{sample['true_label']}** ({sample['class_folder']}). "
                       + ("The classifier gets this one wrong."
                          if not sample["correct"] else ""))
        st.caption(
            f"Probability = sigmoid(logit / ({result['temperature']:.4f} x {temperature:.1f})). "
            f"{result['temperature']:.4f} is the temperature fitted on held-out field "
            f"imagery ({settings.reference_condition}), so T = 1 is the calibrated "
            "probability, T < 1 overconfident and T > 1 underconfident. The prediction "
            "comes from the sign of the raw logit, so it cannot move with T; only the "
            "reported confidence does.")
    if sample is not None:
        st.caption(f"Image: {sample['licence']}")


def _plan_panel(st, res) -> None:
    """Panel 2: three planners on one field, at one T and one τ, as the sweep ran them."""
    from scoutfield.app import demo

    st.subheader("2. Plan")
    st.caption(LIVE + " Each planner flies one simulated episode at the chosen settings; "
               "one episode is an illustration, not the sweep's measured result, which "
               "is in panel 3.")
    settings, cfg = res["settings"](), res["config"]()
    st.info(
        "The field is simulated: a 32 x 32 grid whose diseased cells are drawn from a "
        "clustered random process, and no drone flew. Each time a planner looks at a "
        "cell, the observation is a real logit the trained classifier produced for a "
        "real PlantDoc field photograph of that cell's class (held-out shift_eval set), "
        "scaled by the chosen T exactly as in the evaluation sweep.")

    c1, c2, c3 = st.columns(3)
    temperature = c1.select_slider("temperature T", options=list(settings.temperatures),
                                   value=1.0)
    taus = demo.tau_grid()
    tau = c2.select_slider("confirmation threshold tau", options=list(taus),
                           value=settings.tau)
    seed = c3.number_input("evaluation seed", 0, 9999,
                           int(cfg.section("demo")["default_seed"]), key="plan_seed")

    runs = _plan_runs(st, res, float(temperature), float(tau), int(seed))
    st.caption(
        f"PlantDoc `{settings.pool_split}` logits divided by "
        f"{res['reference_temperature']():.4f} x {temperature:g}; tau = {tau:g}; cluster "
        f"sigma = {settings.sigma:g}; one episode on field seed {seed}. Seed "
        f"{cfg.section('demo')['default_seed']} is the default because its episodes are "
        "closest to the sweep's typical (IQM) result at T = 1 and T = 4 "
        "(experiments/08_choose_demo_seed.py).")
    if tau not in demo.ppo_tau_grid():
        st.caption(f"In the tau sweep PPO was evaluated only at tau = "
                   f"{', '.join(f'{t:g}' for t in demo.ppo_tau_grid())}; at {tau:g} its "
                   "column is this one episode, not a measured result.")

    columns = st.columns(len(runs))
    for column, (name, run) in zip(columns, runs.items()):
        info = run["info"]
        column.markdown(f"**{demo.LABELS[name]}**"
                        + (f" ({cfg.section('policy')['checkpoint_file']})"
                           if name == "ppo" else ""))
        column.metric("detections / energy unit (abstract)",
                      f"{info['detections_per_joule']:.4f}")
        column.metric("recall", f"{info['recall']:.3f}")
        column.metric("false alarms", f"{int(info['false_alarms'])}")
        column.metric("coverage", f"{info['coverage']:.3f}")
        fig = _path_figure(run, demo.LABELS[name])
        column.pyplot(fig)
        _close(fig)


def _plan_runs(st, res, temperature: float, tau: float, seed: int) -> dict:
    """The three episodes for one (T, τ, seed), cached so moving back is instant."""
    from scoutfield.app import demo

    @st.cache_data(show_spinner="Flying the three planners", max_entries=64)
    def runs(temperature: float, tau: float, seed: int, stamp: str) -> dict:
        # `stamp` is unused in the body: it makes a config change a new cache key.
        settings, pool = res["settings"](), res["pool"]()
        reference, policy = res["reference_temperature"](), res["policy"]()
        prevalence = res["calibration_prevalence"]()
        out = {}
        for name in demo.PLANNERS:
            run = demo.run_episode(demo.get_planner(name, seed, policy), settings, pool,
                                   reference, temperature, seed, tau=tau,
                                   calibration_prevalence=prevalence)
            env = run["env"]
            out[name] = {"info": {k: float(v) for k, v in run["info"].items()
                                  if np.isscalar(v)},
                         "path": run["path"], "belief": np.array(env.belief),
                         "truth": np.asarray(env.field.labels)}
        return out

    return runs(temperature, tau, seed, res["stamp"])


def _path_figure(run, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(3.4, 3.4))
    ax.imshow(run["belief"], cmap="Greens", vmin=0, vmax=1)
    path = run["path"]
    ax.plot(path[:, 1], path[:, 0], color=FOREST, linewidth=0.8, alpha=0.85)
    truth = np.argwhere(run["truth"] == 1)
    ax.scatter(truth[:, 1], truth[:, 0], s=6, facecolors="none", edgecolors=TRUTH,
               linewidths=0.6)
    ax.set_title(f"{title}: path over belief", fontsize=8, color=INK)
    ax.set_xticks([])
    ax.set_yticks([])
    return fig


def _close(fig) -> None:
    import matplotlib.pyplot as plt

    plt.close(fig)


def _compare_panel(st, res) -> None:
    """Panel 3: the measured result, read from the run's summary only."""
    from scoutfield.app import demo

    st.subheader("3. Compare")
    summary = res["summary"]()
    run_id = summary.get("run_id", res["store"]().run_id)
    st.caption(f"**Stored results.** Read from run {run_id}'s summary.json, the same "
               "numbers as docs/RESULTS.md; nothing in this panel is computed here.")
    series = demo.compare_series(summary)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from scoutfield.analysis.planner_style import line_kwargs, style

    fig, ax = plt.subplots(figsize=(7, 3.6))
    for line in series:
        ax.plot(line["temperatures"], line["values"], label=line["label"],
                **line_kwargs(line["agent"]))
        ax.fill_between(line["temperatures"], line["ci_low"], line["ci_high"],
                        color=style(line["agent"]).colour, alpha=0.15, linewidth=0)
    temps = sorted({t for line in series for t in line["temperatures"]})
    # The y axis is linear so that a value of zero is drawn; on a log axis it vanishes.
    ax.set_xscale("log")
    ax.set_ylim(bottom=0)
    ax.set_xticks(temps)
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    ax.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.axvline(1.0, color=MUTED, linewidth=0.6, linestyle=":")
    ax.set_xlabel("T (relative to the shift-fitted temperature)")
    ax.set_ylabel("detections per energy unit\n(abstract units, IQM)")
    ax.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    st.pyplot(fig)
    _close(fig)
    sweep = demo._sweep_config()
    zero_from = demo.no_detections_from(summary)
    st.caption(
        f"Interquartile mean per point; the legend gives the runs behind each point "
        f"({len(sweep['seeds'])} evaluation seeds x {len(sweep['cluster_sigmas'])} cluster "
        f"scales, {sweep['eval_episodes']} episodes each; PPO pools its "
        f"{len(sweep['ppo_train_seeds'])} trained policies). 95% stratified bootstrap "
        f"intervals shaded; tau = {res['settings']().tau:g}. The oracle (dashed) sees the "
        "true field and is a greedy lower bound on the best possible route. Energy is in "
        "the model's abstract units. The T axis is logarithmic; the vertical "
        "axis is linear, so zero values are drawn."
        + (f" No planner confirms any cell from T = {zero_from:g}: those points sit at "
           "zero." if zero_from is not None else ""))

    st.markdown("**Degradation of detections per energy unit, low T against high T**")
    st.dataframe(demo.degradation_rows(summary), hide_index=True, width="stretch")
    st.caption("A ratio above 1 means the planner found fewer diseases per energy unit at "
               "the higher T. \"" + demo.NO_FINITE_RATIO + "\" means the planner made no "
               "detections at the span's high T, so the ratio would divide by zero and "
               "has no finite value. Reported as measured: if the learned planner loses, "
               "this table shows it losing.")


def _escape(text: str) -> str:
    """A visitor's file name shown as plain text, not read as Markdown."""
    return "".join(f"\\{ch}" if ch in "\\`*_{}[]()#+-.!|<>~:$" else ch for ch in text)


def _analyse_panel(st, res) -> None:
    """Panel 4: a visitor's own leaves, through the deployed path, to a report."""
    from scoutfield.app import demo

    st.subheader("4. Analyse your leaves")
    st.caption(LIVE + " Each uploaded photograph is classified when it is uploaded.")
    settings, cfg = res["settings"](), res["config"]()
    limits = demo.UploadLimits.from_config(cfg)
    files_cfg = cfg.section("demo")["upload"]
    st.write(
        "Upload photographs of your own leaves. Each one goes through the same path as "
        "the Classify panel: the same image preparation, the exported classifier, and "
        "the temperature fitted on held-out field photographs.")
    st.info(demo.PRIVACY_TEXT)
    with st.expander("What this can and cannot tell you", expanded=False):
        for text in demo.LIMITS_TEXT:
            st.markdown(f"- {text}")

    uploads = st.file_uploader(
        f"leaf photographs (JPG or PNG; up to {limits.max_files} per batch, "
        f"{limits.max_file_mb:g} MB and {limits.max_megapixels:g} megapixels each)",
        type=["jpg", "jpeg", "png"], accept_multiple_files=True,
        max_upload_size=int(limits.max_file_mb), key="leaf_uploads")
    if not uploads:
        st.caption("Nothing uploaded yet. Results and the report appear here.")
        return

    # Analysed once per set of files, not on every rerun of the page. Held in this
    # visitor's session (memory) only, and replaced when the files change.
    key = tuple(u.file_id for u in uploads)
    if st.session_state.get("leaf_key") != key:
        with st.spinner("Classifying"):
            st.session_state["leaf_result"] = demo.analyse_uploads(
                res["classifier"](), [(u.name, u) for u in uploads],
                settings.temperatures, settings.tau, limits)
        st.session_state["leaf_key"] = key
    result = st.session_state["leaf_result"]

    for reason in result["rejected"]:
        st.warning(f"Not analysed: {reason}.")
    if not result["rows"]:
        return

    s = result["summary"]
    a, b, c, d = st.columns(4)
    a.metric("images analysed", s["n"])
    b.metric("predicted diseased", s["diseased"])
    c.metric("predicted healthy", s["healthy"])
    d.metric("uncertain", f"{s['uncertain']} ({s['uncertain_share']:.0%})")
    st.write(s["sentence"])

    low, high = result["low_T"], result["high_T"]
    for row in result["rows"]:
        left, mid, right = st.columns([1, 2, 3])
        left.image(row["thumbnail"])
        mid.markdown(f"**{_escape(row['file'])}**  \n{row['prediction']}"
                     + ("  \n:orange[uncertain]" if row["uncertain"] else ""))
        right.markdown(
            f"P(diseased), calibrated (T = 1): **{row['probability_calibrated']:.3f}**  \n"
            f"at T = {low:g} (overconfident): {row['probability_low_T']:.3f}; "
            f"at T = {high:g} (underconfident): {row['probability_high_T']:.3f}  \n"
            f"raw logit: {row['logit']:+.3f}")
    st.caption(
        f"Uncertain: calibrated probability between {1 - settings.tau:g} and "
        f"{settings.tau:g}, the planners' confirmation threshold. The prediction comes "
        "from the sign of the logit, so it stays the same at every T; only the stated "
        "confidence moves.")

    context = {"run_id": res["store"]().run_id,
               "reference_condition": settings.reference_condition,
               "fitted_temperature": res["reference_temperature"](),
               "tau": settings.tau,
               "repository_url": cfg.section("demo")["repository_url"]}
    left, right = st.columns(2)
    left.download_button("Download the report (Markdown)",
                         demo.report_markdown(result, context),
                         file_name=str(files_cfg["report_markdown"]),
                         mime="text/markdown", on_click="ignore")
    right.download_button("Download the numbers (CSV)", demo.report_csv(result),
                          file_name=str(files_cfg["report_csv"]), mime="text/csv",
                          on_click="ignore")


def main() -> None:
    import streamlit as st

    from scoutfield.app import demo

    cfg = demo.deployment_config().section("demo")
    st.set_page_config(page_title=str(cfg["page_title"]), page_icon=None, layout="wide")
    st.title(str(cfg["page_title"]))
    st.caption(f"{cfg['project_title']}. Does a classifier's miscalibration change "
               f"where a drone should fly? Method and results: {cfg['repository_url']}")

    res = _resources(st)
    if not _check_store(st, res):
        st.stop()

    _classify_panel(st, res)
    st.divider()
    _plan_panel(st, res)
    st.divider()
    _compare_panel(st, res)
    st.divider()
    _analyse_panel(st, res)


if __name__ == "__main__":
    main()
