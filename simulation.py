"""
Smart Rain Protection - Part I: simulation of sensors and controller (ESP32 logic in Python).
Virtual sensors: rain sensor (ADC 0..4095), DHT22 (temperature, humidity). Actuator: servo (0 deg open, 90 deg closed).
Sampling period 5 s, internal time step 0.1 s. Run: python simulation.py
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import os
os.makedirs("figs", exist_ok=True)

DT, TS = 0.1, 5.0                  # simulation step, sampling period (s)
CLOSE_TH, OPEN_TH = 2000, 1200     # ADC thresholds (hysteresis band)
N_CLOSE, N_OPEN = 2, 12            # consecutive samples: 2*5 s to close, 12*5 s = 60 s to open
SERVO_SPEED = 300.0                # deg/s (SG90 with load)
T_END = 7200.0                     # 2 h scenario


def scenario(rng):
    """Ground truth rain intensity r(t) in [0,1] + sensor ADC reading with noise and artefacts."""
    t = np.arange(0, T_END, DT)
    rain = np.zeros_like(t)
    # (start, end, level) in seconds: drizzle flicker, heavy shower, short shower
    ev = [(1200, 1500, 0.7), (2400, 3000, 1.0), (4800, 4950, 0.8)]
    for a, b, lv in ev:
        rain[(t >= a) & (t < b)] = lv
    # drizzle with intermittent droplets between 3600 and 4200: sensor flickers near threshold
    drizzle = (t >= 3600) & (t < 4200)
    # wetness state of the sensor plate (fast wetting, slow drying)
    wet = np.zeros_like(t)
    w = 0.0
    for i in range(len(t)):
        target = rain[i]
        if drizzle[i]:
            target = 0.55 + 0.25 * np.sin(2 * np.pi * t[i] / 40.0) + 0.1 * rng.standard_normal()
            target = np.clip(target, 0, 1)
        tau = 6.0 if target > w else 90.0
        w += (target - w) * DT / tau
        wet[i] = w
    adc = 150 + 3100 * wet + rng.normal(0, 45, len(t))
    # splash / condensation artefacts: isolated single-sample spikes on dry plate
    spikes = rng.random(int(T_END / TS)) < 0.004
    spike_idx = (np.where(spikes)[0] * int(TS / DT)).astype(int)
    adc_art = adc.copy()
    for i in spike_idx:
        if rain[i] == 0 and not drizzle[i] and w < 0.1:
            adc_art[i:i + 1] = 2600
    adc_art = np.clip(adc_art, 0, 4095)
    truth = rain > 0.3            # ground-truth "rain event is happening"
    truth = truth | (drizzle & True)
    return t, adc_art, rain, truth


def run(controller, rng_seed, outage=None, cloud=False):
    rng = np.random.default_rng(rng_seed)
    t, adc, rain, truth = scenario(rng)
    angle, target, above, below = 0.0, 0.0, 0, 0
    ang = np.zeros_like(t)
    toggles, sent, lost, buf = 0, 0, 0, []
    last_target = 0.0
    step_ts = int(TS / DT)
    delivered = 0
    for i in range(len(t)):
        if i % step_ts == 0:
            raw = adc[i]
            net_ok = not (outage and outage[0] <= t[i] < outage[1])
            if controller == "naive":
                target = 90.0 if raw > CLOSE_TH else 0.0
            else:
                cth = 1500 if controller == "armed" else CLOSE_TH
                ncl = 1 if controller == "armed" else N_CLOSE
                above = above + 1 if raw >= cth else 0
                below = below + 1 if raw <= OPEN_TH else 0
                if above >= ncl:
                    target = 90.0
                elif below >= N_OPEN:
                    target = 0.0
            if cloud:                       # decision made on the server: needs a working network
                if not net_ok:
                    target = last_target    # command cannot arrive
                else:
                    last_target = target
            if target != (ang[i - 1] if i else 0.0) and abs(target - angle) > 1e-6 and (i == 0 or target != prev_target):
                toggles += 1
            prev_target = target
            # MQTT telemetry
            if net_ok:
                delivered += len(buf) + 1
                buf = []
            else:
                if len(buf) < 100:
                    buf.append(1)
                else:
                    lost += 1
            sent += 1
        step = SERVO_SPEED * DT
        angle += np.clip(target - angle, -step, step)
        ang[i] = angle
    closed = ang >= 85
    # metrics
    # latency per rain event: first truth-True sample of each event -> first time servo closed
    events = []
    tr = truth.astype(int)
    starts = np.where(np.diff(np.r_[0, tr]) == 1)[0]
    ends = np.where(np.diff(np.r_[tr, 0]) == -1)[0]
    # merge events separated by < 120 s
    merged = []
    for s, e in zip(starts, ends):
        if merged and (t[s] - t[merged[-1][1]]) < 120:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    lat, missed = [], 0
    for s, e in merged:
        idx = np.where(closed[s:e + 1])[0]
        if len(idx):
            lat.append(t[s + idx[0]] - t[s])
        else:
            missed += 1
    wet_exposed = float(np.sum(truth & ~closed) * DT)          # seconds with rain and canopy open
    false_closed = float(np.sum(~truth & closed) * DT)         # seconds closed without rain (incl. drying delay)
    moves = int(np.sum(np.abs(np.diff(ang)) > 0) > 0) and int(np.sum((np.diff((ang >= 45).astype(int)) != 0)))
    return dict(t=t, adc=adc, ang=ang, truth=truth, latency=lat, missed=missed, wet_exposed=wet_exposed,
                false_closed=false_closed, transitions=moves, sent=sent, delivered=delivered, lost=lost,
                n_events=len(merged))


R = {}
# ---------------- Monte Carlo: naive vs debounce+hysteresis (100 random runs of the 2 h scenario)
for name in ["naive", "hysteresis", "armed"]:
    res = [run(name, s) for s in range(40)]
    lat = np.concatenate([r["latency"] for r in res]) if any(r["latency"] for r in res) else np.array([np.nan])
    R[name] = {
        "transitions_mean": float(np.mean([r["transitions"] for r in res])),
        "transitions_sd": float(np.std([r["transitions"] for r in res])),
        "latency_mean": float(np.mean(lat)), "latency_p95": float(np.percentile(lat, 95)),
        "latency_max": float(np.max(lat)),
        "wet_exposed_mean": float(np.mean([r["wet_exposed"] for r in res])),
        "false_closed_mean": float(np.mean([r["false_closed"] for r in res])),
        "missed": int(sum(r["missed"] for r in res)),
        "events": int(sum(r["n_events"] for r in res)),
    }

# ---------------- network outage test (30..60 min): local edge control vs cloud-dependent control
OUT = (2200.0, 3100.0)   # outage covers the heavy shower start (2400)
loc = [run("hysteresis", s, outage=OUT) for s in range(40)]
cld = [run("hysteresis", s, outage=OUT, cloud=True) for s in range(40)]
loc0 = [run("hysteresis", s) for s in range(40)]
def agg(rs):
    lat = np.concatenate([r["latency"] for r in rs])
    return {"latency_mean": float(np.mean(lat)), "missed": int(sum(r["missed"] for r in rs)),
            "events": int(sum(r["n_events"] for r in rs)),
            "wet_exposed_mean": float(np.mean([r["wet_exposed"] for r in rs])),
            "delivered_pct": float(100 * np.mean([r["delivered"] / r["sent"] for r in rs])),
            "lost_msgs_mean": float(np.mean([r["lost"] for r in rs]))}
R["outage"] = {"edge_no_outage": agg(loc0), "edge_outage": agg(loc), "cloud_outage": agg(cld),
               "outage_window_s": OUT}

# ---------------- single-run figure (seed 3)
rn = run("naive", 3)
rh = run("hysteresis", 3)
t = rh["t"] / 60
fig, ax = plt.subplots(3, 1, figsize=(9, 6.4), sharex=True, gridspec_kw={"height_ratios": [2, 1.2, 1.2]})
ax[0].plot(t, rh["adc"], lw=.5, color="#4C78A8", label="Rain sensor (ADC)")
ax[0].axhline(CLOSE_TH, color="#E45756", ls="--", lw=1, label=f"Close threshold {CLOSE_TH}")
ax[0].axhline(OPEN_TH, color="#59A14F", ls="--", lw=1, label=f"Open threshold {OPEN_TH}")
ax[0].fill_between(t, 0, 4095, where=rh["truth"], color="#E45756", alpha=.12, label="True rain (ground truth)")
ax[0].set_ylabel("ADC 0-4095"); ax[0].legend(fontsize=7, ncol=2, loc="upper right"); ax[0].set_ylim(0, 4300)
ax[0].set_title("Simulated 2-hour scenario: sensor signal and canopy response (seed 3)")
ax[1].plot(t, rn["ang"], color="#F58518", lw=1); ax[1].set_ylabel("Servo, deg"); ax[1].set_title("Naive single-threshold controller", fontsize=8, loc="left")
ax[2].plot(t, rh["ang"], color="#59A14F", lw=1); ax[2].set_ylabel("Servo, deg"); ax[2].set_title("Debounce + hysteresis controller (proposed)", fontsize=8, loc="left")
ax[2].set_xlabel("Time, min")
for a in ax[1:]:
    a.fill_between(t, 0, 95, where=rh["truth"], color="#E45756", alpha=.12); a.set_ylim(-5, 100)
plt.tight_layout(); plt.savefig("figs/fig_sim_timeline.png", dpi=170); plt.close()

# zoomed latency figure around heavy shower onset
fig, ax = plt.subplots(figsize=(6.4, 3.0))
m = (rh["t"] >= 2380) & (rh["t"] <= 2480)
ax.plot(rh["t"][m] - 2400, rh["adc"][m], color="#4C78A8", lw=.8, label="Rain sensor (ADC)")
ax2 = ax.twinx(); ax2.plot(rh["t"][m] - 2400, rh["ang"][m], color="#59A14F", lw=1.5, label="Servo angle")
ax.axvline(0, color="#E45756", ls=":"); ax.set_xlabel("Seconds from rain onset"); ax.set_ylabel("ADC"); ax2.set_ylabel("Servo, deg")
ax.set_title("Response to the heavy shower onset (zoom)")
plt.tight_layout(); plt.savefig("figs/fig_sim_zoom.png", dpi=170); plt.close()

# ---------------- circuit diagram
def box(ax, x, y, w, h, txt, fc="#EAF1FB", ec="#2F5597", fs=9, bold=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.4))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal")

fig, ax = plt.subplots(figsize=(9, 5.2)); ax.set_xlim(0, 12); ax.set_ylim(0, 7); ax.axis("off")
box(ax, 4.4, 1.6, 3.2, 3.8, "ESP32\nDevKit\n(edge controller)", fc="#FFF2CC", ec="#BF9000", fs=11)
for y, lab in [(4.7, "GPIO15"), (3.5, "GPIO34 (ADC1)"), (2.3, "GPIO18 (PWM)"), (1.9, "GPIO2")]:
    ax.text(4.5, y, lab, fontsize=7.5, va="center", ha="left")
box(ax, 0.3, 4.9, 2.6, 1.3, "DHT22\ntemperature + humidity")
box(ax, 0.3, 2.9, 2.6, 1.3, "Rain sensor module\n(analog output)\n[sim: slide potentiometer]")
box(ax, 9.0, 2.6, 2.7, 1.4, "SG90 servo\nCanopy actuator\n0 deg open / 90 deg closed")
box(ax, 9.0, 0.7, 2.7, 1.0, "Status LED + 220 ohm", fc="#FDE9E7", ec="#C0392B")
box(ax, 4.4, 0.1, 3.2, 0.9, "5 V USB / 3.3 V rail", fc="#E2F0D9", ec="#548235", fs=8)
box(ax, 9.0, 4.9, 2.7, 1.3, "Wi-Fi -> MQTT broker\nsmart-rain/telemetry", fc="#EDEDED", ec="#595959", fs=8)
def wire(p, c, lab=None, lx=None, ly=None):
    ax.plot(*zip(*p), color=c, lw=1.6)
    if lab: ax.text(lx, ly, lab, fontsize=7.5, color=c, ha="center", va="bottom")
wire([(2.9, 5.55), (3.7, 5.55), (3.7, 4.7), (4.4, 4.7)], "#2F5597", "DATA (SDA)", 3.3, 5.6)
wire([(2.9, 3.55), (4.4, 3.5)], "#C55A11", "AO -> ADC", 3.65, 3.6)
wire([(7.6, 2.3), (8.3, 2.3), (8.3, 3.3), (9.0, 3.3)], "#BF9000", "PWM signal", 8.3, 3.35)
wire([(7.6, 1.9), (8.3, 1.9), (8.3, 1.2), (9.0, 1.2)], "#C0392B", "LED", 8.3, 1.3)
wire([(7.6, 4.8), (9.0, 5.5)], "#595959", "Wi-Fi", 8.3, 5.3)
ax.text(6, 6.4, "Power: 3.3 V -> DHT22 VCC, rain module VCC | 5 V -> servo V+ | common GND for all modules", ha="center", fontsize=8, style="italic")
plt.tight_layout(); plt.savefig("figs/fig_circuit.png", dpi=170); plt.close()

# ---------------- algorithm flowchart
fig, ax = plt.subplots(figsize=(7.4, 8)); ax.set_xlim(0, 10); ax.set_ylim(0, 12); ax.axis("off")
def fb(x, y, w, h, t, fc="#EAF1FB", ec="#2F5597", fs=8.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.1", fc=fc, ec=ec, lw=1.3))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs)
def ar(x1, y1, x2, y2, t=None):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.2))
    if t: ax.text((x1 + x2) / 2 + .1, (y1 + y2) / 2, t, fontsize=8, color="#C0392B")
fb(3, 11, 4, .8, "START: init GPIO, ADC, servo (OPEN), Wi-Fi, MQTT", fc="#E2F0D9", ec="#548235")
fb(3, 9.8, 4, .8, "Every 5 s: read DHT22 (T, RH) and rain ADC")
fb(3, 8.6, 4, .8, "Validate readings (NaN / range check)", fc="#FFF2CC", ec="#BF9000")
fb(3, 7.4, 4, .8, "raw >= 2000 ?  yes: above++, below=0\nraw <= 1200 ?  yes: below++, above=0")
fb(0.2, 5.6, 3.6, 1.1, "above >= 2 samples (10 s)?\n-> servo = CLOSED (90 deg)\nrain = true", fc="#FDE9E7", ec="#C0392B")
fb(6.1, 5.6, 3.4, 1.1, "below >= 12 samples (60 s)?\n-> servo = OPEN (0 deg)\nrain = false", fc="#E2F0D9", ec="#548235")
fb(3, 4.1, 4, .8, "Otherwise keep the previous canopy state")
fb(3, 2.9, 4, .8, "Build JSON telemetry; publish smart-rain/telemetry")
fb(3, 1.7, 4, .8, "State changed? -> publish smart-rain/alert", fc="#EDEDED", ec="#595959")
fb(3, .5, 4, .7, "Wi-Fi/MQTT lost? reconnect, buffer messages;\nlocal control continues", fc="#FFF2CC", ec="#BF9000", fs=8)
ar(5, 11, 5, 10.6); ar(5, 9.8, 5, 9.4); ar(5, 8.6, 5, 8.2); ar(4.2, 7.4, 2.4, 6.7); ar(5.8, 7.4, 8, 6.7)
ar(2, 5.6, 4.2, 4.9); ar(8, 5.6, 5.8, 4.9); ar(5, 7.4, 5, 4.9); ar(5, 4.1, 5, 3.7); ar(5, 2.9, 5, 2.5); ar(5, 1.7, 5, 1.2)
ax.annotate("", xy=(9.85, 10.2), xytext=(9.85, 0.85), arrowprops=dict(arrowstyle="->", lw=1, ls="--", connectionstyle="arc3"))
ax.plot([7, 9.85], [.85, .85], "k--", lw=1); ax.plot([7, 9.85], [10.2, 10.2], "k--", lw=1); ax.text(9.6, 3.2, "loop", rotation=90, fontsize=8)
plt.tight_layout(); plt.savefig("figs/fig_flowchart.png", dpi=170); plt.close()

json.dump(R, open("sim_results.json", "w"), indent=1)
print(json.dumps(R, indent=1))
