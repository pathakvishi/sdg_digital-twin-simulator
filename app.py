# app.py
import streamlit as st
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from math import pi
from scipy import stats

sns.set_context("talk")
plt.style.use('seaborn-v0_8-whitegrid')
np.random.seed(42)

# -----------------------------
# Worker agent class
# -----------------------------
class WorkerAgent:
    def __init__(self, cohort, income, job_length, upskill_cost,
                 vernacular_ratio, bias_score, upskill_quality,
                 remote_job_quality, total_jobs_area):
        self.cohort = cohort
        self.income = income
        self.job_length = job_length
        self.upskill_cost = upskill_cost
        self.vernacular_ratio = vernacular_ratio
        self.bias_score = bias_score
        self.upskill_quality = upskill_quality
        self.remote_job_quality = remote_job_quality
        self.total_jobs_area = total_jobs_area

    def update(self, employer, platform, policy, noise=0.02):
        self.vernacular_ratio = np.clip(self.vernacular_ratio + policy['vernacular_push'], 0, 1)
        self.upskill_quality = np.clip(self.upskill_quality + policy['upskilling_push'], 0, 1)
        employer['ethics'] = np.clip(employer['ethics'] + policy['ethics_push'], 0, 1)
        self.upskill_cost = max(500, self.upskill_cost * (1 + policy['upskilling_cost_shift']))

        tech_boost = 1 + employer['tech'] * 0.05
        rep_boost = 1 + platform['rep'] * 0.03
        vern_boost = 1 + self.vernacular_ratio * 0.04
        ethics_penalty = (1 - employer['ethics']) * 0.05
        shock = 1 + np.random.normal(0, noise)

        self.income *= tech_boost * rep_boost * vern_boost * (1 - ethics_penalty) * shock
        self.job_length = max(1, self.job_length + np.random.randint(-1, 2))

    def indices(self, weights):
        K2 = self.income / self.upskill_cost
        K3 = self.income / self.job_length
        K6 = self.remote_job_quality / max(1, self.total_jobs_area)
        K10 = 1 - self.bias_score
        K16 = self.vernacular_ratio
        K17 = self.upskill_quality
        Resilience = (weights["K2"]*K2 + weights["K3"]*K3 + weights["K6"]*K6 +
                      weights["K10"]*K10 + weights["K16"]*K16 + weights["K17"]*K17)
        return {"K2":K2,"K3":K3,"K6":K6,"K10":K10,"K16":K16,"K17":K17,"Resilience":Resilience}

# -----------------------------
# Scenario policies
# -----------------------------
def get_policy(bundle, custom=None):
    if bundle == "TechFirst":
        return {"vernacular_push":0.00,"upskilling_push":0.02,"ethics_push":0.00,"upskilling_cost_shift":-0.01}
    elif bundle == "HumanCentric":
        return {"vernacular_push":0.03,"upskilling_push":0.04,"ethics_push":0.03,"upskilling_cost_shift":-0.02}
    elif bundle == "Neutral":
        return {"vernacular_push":0.01,"upskilling_push":0.01,"ethics_push":0.01,"upskilling_cost_shift":-0.005}
    elif bundle == "Custom" and custom is not None:
        return custom
    else:
        return {"vernacular_push":0.0,"upskilling_push":0.0,"ethics_push":0.0,"upskilling_cost_shift":0.0}

# -----------------------------
# Population init
# -----------------------------
def init_population(n_workers=800, tribal_share=0.55):
    workers = []
    for i in range(n_workers):
        cohort = np.random.choice(["tribal","urban"], p=[tribal_share,1-tribal_share])
        w = WorkerAgent(
            cohort=cohort,
            income=np.random.normal(16000, 4500),
            job_length=np.random.randint(3, 60),
            upskill_cost=np.random.normal(4800, 900),
            vernacular_ratio=np.random.uniform(0.35,1.00) if cohort=="tribal" else np.random.uniform(0.10,0.80),
            bias_score=np.random.uniform(0.00,0.50),
            upskill_quality=np.random.uniform(0.40,1.00),
            remote_job_quality=np.random.uniform(0.40,0.90),
            total_jobs_area=np.random.randint(60, 220)
        )
        workers.append(w)
    employer = {"tech":np.random.uniform(0.4,0.8),"ethics":np.random.uniform(0.6,0.85)}
    platform = {"rep":np.random.uniform(0.5,0.7)}
    return workers, employer, platform

# -----------------------------
# Simulation runner
# -----------------------------
def run_sim(bundle="HumanCentric", steps=60, n_workers=800, tribal_share=0.55,
            noise=0.02, tech_drift=0.01, ethics_drift=0.00, weights=None, custom_policy=None):
    if weights is None:
        weights = {"K2":0.20,"K3":0.20,"K6":0.15,"K10":0.15,"K16":0.15,"K17":0.15}
    policy = get_policy(bundle, custom=custom_policy)
    workers, employer, platform = init_population(n_workers=n_workers, tribal_share=tribal_share)

    history = []
    for t in range(steps):
        employer['tech'] = np.clip(employer['tech'] + np.random.normal(tech_drift, 0.01), 0, 1)
        employer['ethics'] = np.clip(employer['ethics'] + np.random.normal(ethics_drift, 0.01), 0, 1)
        platform['rep'] = np.clip(platform['rep'] + np.random.normal(0,0.01), 0, 1)

        for w in workers:
            w.update(employer, platform, policy, noise=noise)

        df = pd.DataFrame([w.indices(weights) | {"cohort":w.cohort} for w in workers])
        df["t"] = t
        df["scenario"] = bundle
        history.append(df)

    return pd.concat(history)

# -----------------------------
# Streamlit UI
# -----------------------------
st.title("🧠 Digital Twin Simulator: Vernacular-Aware AI Observability")

scenario = st.sidebar.selectbox("Scenario", ["HumanCentric","TechFirst","Neutral","Custom"])
steps = st.sidebar.slider("Steps", 10, 200, 60, 10)
workers = st.sidebar.slider("Workers", 200, 2000, 800, 100)
tribal_share = st.sidebar.slider("Tribal Share", 0.1, 0.9, 0.55, 0.05)
noise = st.sidebar.slider("Shock Noise", 0.0, 0.1, 0.02, 0.01)
tech_drift = st.sidebar.slider("Tech Drift", 0.0, 0.05, 0.01, 0.005)
ethics_drift = st.sidebar.slider("Ethics Drift", -0.02, 0.02, 0.00, 0.005)

custom_policy = None
if scenario == "Custom":
    vernacular_push = st.sidebar.slider("Vernacular Push", 0.0, 0.06, 0.03, 0.005)
    upskilling_push = st.sidebar.slider("Upskilling Push", 0.0, 0.06, 0.04, 0.005)
    ethics_push = st.sidebar.slider("Ethics Push", 0.0, 0.06, 0.03, 0.005)
    cost_shift = st.sidebar.slider("Cost Shift", -0.05, 0.05, -0.02, 0.005)
    custom_policy = {"vernacular_push":vernacular_push,"upskilling_push":upskilling_push,
                     "ethics_push":ethics_push,"upskilling_cost_shift":cost_shift}

# Run simulation
df = run_sim(bundle=scenario, steps=steps, n_workers=workers, tribal_share=tribal_share,
             noise=noise, tech_drift=tech_drift, ethics_drift=ethics_drift, custom_policy=custom_policy)

# Visualizations
st.subheader("Resilience over time")
fig, ax = plt.subplots()
sns.lineplot(data=df, x="t", y="Resilience", hue="cohort", ax=ax)
st