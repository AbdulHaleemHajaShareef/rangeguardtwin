"""RangeGuard Twin: a lightweight digital twin of a (simulated) UAE EV charging network.
Chargers report status -> twin keeps live state -> ML model scores stranding risk per
corridor -> operators run "what if" tests. All data is simulated."""
import numpy as np, pandas as pd, pydeck as pdk, streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="RangeGuard Twin", layout="wide")

# ---------- 1. Network definition (simulated; approximate coordinates) ----------
NET = {
    "AD-Dubai": [("Abu Dhabi", 24.47, 54.37), ("Shahama", 24.52, 54.66), ("Ghantoot", 24.83, 54.97),
                 ("Jebel Ali", 25.01, 55.06), ("Dubai Marina", 25.08, 55.14), ("Dubai", 25.20, 55.27)],
    "AD-Al Ain": [("Abu Dhabi", 24.47, 54.37), ("Al Wathba", 24.27, 54.64), ("Al Khazna", 24.19, 55.20),
                  ("Al Ain", 24.21, 55.76)],
    "AD-West": [("Abu Dhabi", 24.47, 54.37), ("Al Mirfa", 24.09, 53.45), ("Ruwais", 24.11, 52.73),
                ("Sila", 24.03, 51.75), ("Ghuwaifat", 24.07, 51.60)],
}
COLORS = {"available": "#2ecc71", "busy": "#f39c12", "offline": "#e74c3c", "terminal": "#7f8c8d"}


def road_km(a, b):  # haversine x1.2 to approximate road distance
    la1, lo1, la2, lo2 = map(np.radians, [*a, *b])
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(h)) * 1.2


rows = []
for tag, stops in NET.items():
    km = 0.0
    for i, (n, la, lo) in enumerate(stops):
        if i:
            km += road_km(stops[i - 1][1:], (la, lo))
        rows.append(dict(corridor=tag, name=n, lat=la, lon=lo, km=km, terminal=i in (0, len(stops) - 1)))
PTS = pd.DataFrame(rows)
CHARGERS = PTS[~PTS.terminal].copy()
CHARGERS["id"] = CHARGERS.corridor + ": " + CHARGERS.name


# ---------- 2. Risk model ----------
def features(kms, total, status, temp, traffic):
    online = [k for k, s in zip(kms, status) if s != "offline"]
    gap = float(np.max(np.diff(sorted(set([0.0] + online + [total])))))
    busy = float(np.mean([s == "busy" for s in status])) if status else 0.0
    return [gap, len(online) / max(len(kms), 1), busy, temp, traffic]


def simulated_risk(gap, busy, temp, traffic, rng):
    rng_km = 220 * (1 - 0.004 * max(temp - 25, 0)) * (1 - 0.08 * traffic)  # usable highway range
    p = 1 / (1 + np.exp(-9 * (gap / rng_km - 0.85))) + 0.1 * busy + rng.normal(0, 0.03)
    return float(np.clip(p, 0, 1))


@st.cache_resource
def train_model():
    rng = np.random.default_rng(42)
    X, y = [], []
    for _ in range(6000):
        c = rng.choice(list(NET))
        d = PTS[(PTS.corridor == c) & ~PTS.terminal]
        total = PTS[PTS.corridor == c].km.max()
        status = list(rng.choice(["available", "busy", "offline"], len(d), p=[.6, .25, .15]))
        temp, traffic = rng.uniform(20, 50), rng.uniform(0, 1)
        f = features(list(d.km), total, status, temp, traffic)
        X.append(f)
        y.append(simulated_risk(f[0], f[2], temp, traffic, rng))  # target is NOT a feature (no leakage)
    Xtr, Xte, ytr, yte = train_test_split(np.array(X), np.array(y), test_size=0.2, random_state=0)
    m = RandomForestRegressor(n_estimators=60, random_state=0).fit(Xtr, ytr)
    return m, mean_absolute_error(yte, m.predict(Xte))


model, mae = train_model()


def corridor_risk(c, status, temp, traffic, extra_km=None):
    d = CHARGERS[CHARGERS.corridor == c]
    kms, sts = list(d.km), [status[i] for i in d.id]
    if extra_km is not None:
        kms.append(extra_km); sts.append("available")
    f = features(kms, PTS[PTS.corridor == c].km.max(), sts, temp, traffic)
    return float(np.clip(model.predict([f])[0], 0, 1)), f[0]


# ---------- 3. Live twin state ----------
RGB = {"available": [46, 204, 113], "busy": [243, 156, 18], "offline": [231, 76, 60]}


def usable_range(temp, traffic):
    return 220 * (1 - 0.004 * max(temp - 25, 0)) * (1 - 0.08 * traffic)


def level(r):
    return ("HIGH", "red", RGB["offline"]) if r >= .6 else ("MEDIUM", "orange", RGB["busy"]) if r >= .25 else ("LOW", "green", RGB["available"])


def reset_state():
    rng = np.random.default_rng(7)
    s = {i: str(rng.choice(["available", "busy"], p=[.75, .25])) for i in CHARGERS.id}
    s["AD-West: Al Mirfa"] = "offline"
    st.session_state.status, st.session_state.hour, st.session_state.hist = s, 0, {}


if "status" not in st.session_state:
    reset_state()

with st.sidebar:
    st.header("Twin controls")
    temp = st.slider("Temperature (°C)", 25, 50, 44)
    traffic = st.slider("Traffic load", 0.0, 1.0, 0.5, 0.1)
    c1, c2 = st.columns(2)
    if c1.button("Advance 1 hour"):
        rng = np.random.default_rng()
        for i, s in st.session_state.status.items():
            if s == "offline":
                st.session_state.status[i] = "available" if rng.random() < .3 else "offline"
            else:
                st.session_state.status[i] = "offline" if rng.random() < .06 else str(
                    rng.choice(["available", "busy"], p=[1 - .5 * traffic, .5 * traffic]))
        st.session_state.hour += 1
    if c2.button("Reset"):
        reset_state()
    st.divider()
    st.subheader("What-if scenario")
    forced = st.multiselect("Take these chargers offline", list(CHARGERS.id))
    st.caption(f"Simulated hour: {st.session_state.hour} · model MAE (held-out): {mae:.3f}")

live_status = st.session_state.status
status = {**live_status, **{i: "offline" for i in forced}}
live = {c: corridor_risk(c, live_status, temp, traffic) for c in NET}
risk = {c: corridor_risk(c, status, temp, traffic) for c in NET} if forced else live
st.session_state.hist[st.session_state.hour] = {c: live[c][0] for c in NET}

# ---------- 4. Dashboard ----------
st.title("⚡ RangeGuard Twin")
st.caption("Digital twin of a simulated UAE EV charging network: live state, predicted stranding risk, what-if tests.")
tab1, tab2, tab3 = st.tabs(["Live Twin", "What-If", "How it works"])

with tab1:
    worst = max(risk, key=lambda c: risk[c][0])
    r, gap = risk[worst]
    if r >= .25:
        off = [i.split(": ")[1] for i in CHARGERS.id if i.startswith(worst + ":") and status[i] == "offline"]
        why = f"{', '.join(off)} offline leaves a {gap:.0f} km stretch without a charger" if off else \
            f"the longest stretch without a charger is {gap:.0f} km"
        (st.error if r >= .6 else st.warning)(
            f"**{worst}** is at {level(r)[0].lower()} risk ({r:.0%}): {why}; usable range is about "
            f"{usable_range(temp, traffic):.0f} km at {temp}°C.")
    else:
        st.success("All corridors are at low risk right now.")

    for col, c in zip(st.columns(len(NET)), NET):
        r, gap = risk[c]
        lvl, color, _ = level(r)
        with col.container(border=True):
            st.markdown(f"**{c}** :{color}-badge[{lvl}]")
            st.metric("Stranding risk", f"{r:.0%}",
                      f"{(r - live[c][0]) * 100:+.0f} pts vs live" if forced else f"longest gap {gap:.0f} km",
                      delta_color="inverse" if forced else "off", label_visibility="collapsed")

    mcol, ccol = st.columns([3, 2])
    paths = pd.DataFrame([dict(path=[[p.lon, p.lat] for p in PTS[PTS.corridor == c].itertuples()],
                               color=level(risk[c][0])[2], label=f"{c}: {risk[c][0]:.0%} risk") for c in NET])
    dots = pd.DataFrame(
        [dict(lon=p.lon, lat=p.lat, color=RGB[status[p.id]], label=f"{p.name}: {status[p.id]}") for p in CHARGERS.itertuples()] +
        [dict(lon=p.lon, lat=p.lat, color=[127, 140, 141], label=f"{p.name} (city)")
         for p in PTS[PTS.terminal].drop_duplicates("name").itertuples()])
    mcol.pydeck_chart(pdk.Deck(
        layers=[pdk.Layer("PathLayer", paths, get_path="path", get_color="color", width_min_pixels=5, pickable=True),
                pdk.Layer("ScatterplotLayer", dots, get_position=["lon", "lat"], get_fill_color="color",
                          get_radius=4000, radius_min_pixels=7, pickable=True)],
        initial_view_state=pdk.ViewState(latitude=24.5, longitude=54.2, zoom=6.3),
        tooltip={"text": "{label}"}), height=420)
    mcol.caption("Line colour = corridor risk · dots: green available, orange busy, red offline, grey city. Hover for details.")
    ccol.subheader("Risk over time")
    ccol.line_chart(pd.DataFrame(st.session_state.hist).T.sort_index())
    ccol.caption("Press 'Advance 1 hour' in the sidebar to watch the twin evolve.")

with tab2:
    st.subheader("Live vs scenario")
    if not forced:
        st.info("Pick chargers under 'What-if scenario' in the sidebar to compare against the live network.")
    st.dataframe(pd.DataFrame({
        "Corridor": list(NET),
        "Live risk": [f"{live[c][0]:.0%}" for c in NET],
        "Scenario risk": [f"{risk[c][0]:.0%}" for c in NET],
        "Change (pts)": [round((risk[c][0] - live[c][0]) * 100) for c in NET]}), hide_index=True, width="stretch")

    st.subheader("Best places to add a charger (risk reduction per cost)")
    base = sum(r for r, _ in risk.values())
    cand = []
    for c in NET:
        d = PTS[PTS.corridor == c].reset_index(drop=True)
        for k in range(len(d) - 1):
            mid = (d.km[k] + d.km[k + 1]) / 2
            r_new = sum(corridor_risk(x, status, temp, traffic, mid if x == c else None)[0] for x in NET)
            cost = 0.9 + 0.1 * ((k + len(c)) % 5)  # illustrative AED million
            cand.append(dict(site=f"{c}: between {d.name[k]} and {d.name[k + 1]}",
                             risk_reduction=base - r_new, cost_aed_m=cost, score=(base - r_new) / cost))
    cand = pd.DataFrame(cand).sort_values("score", ascending=False)
    cand = cand[cand.risk_reduction > 0.005].head(5)
    if cand.empty:
        st.info("No new charger would meaningfully reduce risk right now.")
    else:
        st.dataframe(cand.assign(risk_reduction=cand.risk_reduction.map("{:.1%}".format),
                                 cost_aed_m=cand.cost_aed_m.map("{:.1f}".format))[["site", "risk_reduction", "cost_aed_m"]],
                     hide_index=True, width="stretch")
        st.caption("Costs are illustrative (AED million).")

with tab3:
    st.markdown("""**Flow:** chargers (simulated) → twin state → Random Forest risk model → dashboard, what-if and site ranking.

- **Twin state:** each charger is available, busy or offline, updated every simulated hour.
- **Model:** predicts corridor stranding risk from the longest charger-free stretch, share of chargers online and busy, temperature and traffic. Target-derived columns are excluded to avoid leakage; error is measured on held-out data.
- **In production:** the simulator is replaced by live charger feeds (MQTT/API, e.g. ESP32 sensor nodes), plus weather and traffic data.
- **All data here is simulated.**""")
    st.subheader("Charger status")
    st.dataframe(CHARGERS.assign(status=CHARGERS.id.map(status))[["id", "status", "km"]].round(0), hide_index=True)
