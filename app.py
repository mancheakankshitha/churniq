import json, re, joblib, numpy as np, pandas as pd, plotly.express as px, plotly.graph_objects as go, shap, streamlit as st

st.set_page_config(page_title="ChurnIQ | Customer Churn Intelligence", page_icon="📉", layout="wide")
CHURN, STAY, ACC, AMB = "#fb7185", "#22d3ee", "#8b5cf6", "#fbbf24"
st.markdown("""<style>
.block-container{padding-top:3rem;max-width:1400px}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#151b3b 0%,#0b1020 100%);border-right:1px solid #232b52}
.hero{background:linear-gradient(120deg,#6d28d9 0%,#4f46e5 45%,#0891b2 100%);padding:28px 34px;border-radius:20px;color:#fff;margin-bottom:20px;box-shadow:0 10px 40px rgba(99,102,241,.25)}
.hero h1{margin:0;font-size:2.2rem;letter-spacing:-.5px}.hero p{margin:6px 0 0;opacity:.92;font-size:1rem}
.kpi{background:linear-gradient(145deg,#161d3f,#10152e);border:1px solid #27305c;border-radius:16px;padding:18px 20px;border-left:4px solid var(--c)}
.kpi .l{font-size:.78rem;text-transform:uppercase;letter-spacing:.08em;color:#94a3b8}
.kpi .v{font-size:1.9rem;font-weight:700;color:#fff;line-height:1.25}.kpi .s{font-size:.8rem;color:#94a3b8}
.chip{display:inline-block;background:#1b2347;border:1px solid #2e3a73;color:#c7d2fe;padding:5px 12px;border-radius:999px;margin:3px 4px 3px 0;font-size:.82rem}
.insight{background:#131a33;border:1px solid #27305c;border-radius:12px;padding:12px 16px;margin-bottom:10px}
h2,h3{letter-spacing:-.3px}
</style>""", unsafe_allow_html=True)

def kpi(label, value, sub="", c=ACC):
    return f'<div class="kpi" style="--c:{c}"><div class="l">{label}</div><div class="v">{value}</div><div class="s">{sub}</div></div>'
def kpis(items):
    for col, it in zip(st.columns(len(items)), items): col.markdown(kpi(*it), unsafe_allow_html=True)
def show(fig, h=380):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=h, margin=dict(t=50, b=30, l=10, r=10), font=dict(color="#e5e7eb"), legend=dict(orientation="h", y=-.2, title_text=""))
    try: st.plotly_chart(fig, width="stretch")
    except TypeError: st.plotly_chart(fig, use_container_width=True)
def hero(t, s): st.markdown(f'<div class="hero"><h1>{t}</h1><p>{s}</p></div>', unsafe_allow_html=True)

@st.cache_resource
def load():
    m = joblib.load("outputs/model.joblib"); pre = m.named_steps["pre"]
    names = [n[3:].replace("_", " = ", 1) if n.startswith("c__") else n[3:] for n in pre.get_feature_names_out()]
    return m, json.load(open("outputs/metrics.json")), names, shap.TreeExplainer(m.named_steps["m"])
@st.cache_data
def data():
    d = pd.read_csv("data/churn.csv"); d["TotalCharges"] = pd.to_numeric(d.TotalCharges, errors="coerce").fillna(0); d["Churned"] = (d.Churn == "Yes").astype(int)
    return d, pd.read_csv("outputs/test_scored.csv"), pd.read_csv("outputs/shap_values.csv"), pd.read_csv("outputs/shap_features.csv")
model, M, NAMES, EXPL = load(); df, te, SV, SF = data()
rate = lambda s: float((s == "Yes").mean())

with st.sidebar:
    st.markdown("## 📉 ChurnIQ"); st.caption("Telecom customer churn intelligence")
    page = st.radio("Navigate", ["🏠 Overview", "🔎 EDA & Insights", "🤖 Model Performance", "🧠 SHAP Explainability", "💰 Business Impact", "🔮 Predict Customer"], label_visibility="collapsed")
    st.divider(); st.caption(f"**Model:** {M['best_model']}  \n**ROC-AUC:** {M['roc_auc']:.3f} · **Recall:** {M['recall']:.1%}  \n**Data:** {len(df):,} customers")

# ------------------------------------------------------------------ OVERVIEW
if page.startswith("🏠"):
    hero("Customer Churn Intelligence", "From raw telecom data to explainable predictions and a retention-ROI plan. Built with Python, XGBoost, SHAP and Streamlit.")
    kpis([("Customers", f"{len(df):,}", "in dataset", ACC), ("Churn rate", f"{df.Churned.mean():.1%}", f"{df.Churned.sum():,} customers lost", CHURN),
          ("Monthly revenue at risk", f"${df[df.Churned==1].MonthlyCharges.sum()/1e3:,.0f}K", "from churned customers", AMB), ("Model ROC-AUC", f"{M['roc_auc']:.3f}", "hold-out test set", STAY)])
    st.write("")
    a, b = st.columns(2)
    f = px.pie(df, names="Churn", hole=.62, color="Churn", color_discrete_map={"Yes": CHURN, "No": STAY}, title="Churn vs retained"); f.update_traces(textinfo="percent+label");
    with a: show(f)
    g = df.groupby("Contract").Churned.mean().reset_index()
    with b: show(px.bar(g, x="Contract", y="Churned", color="Contract", text_auto=".0%", color_discrete_sequence=[CHURN, AMB, STAY], title="Churn rate by contract type").update_layout(showlegend=False, yaxis_tickformat=".0%", yaxis_title=None))
    st.markdown("#### Project pipeline")
    st.markdown("".join(f'<span class="chip">{s}</span>' for s in ["1 · Data cleaning", "2 · EDA", "3 · 4 models, 5-fold CV", "4 · XGBoost GridSearch", "5 · Out-of-fold threshold", "6 · SHAP explainability", "7 · Retention ROI", "8 · Live prediction"]), unsafe_allow_html=True)
    kpis([("Accuracy", f"{M['accuracy']:.1%}", "", ACC), ("Precision", f"{M['precision']:.1%}", "", ACC), ("Recall", f"{M['recall']:.1%}", "churners caught", CHURN), ("F1", f"{M['f1']:.3f}", "", STAY)])

# ------------------------------------------------------------------ EDA
elif page.startswith("🔎"):
    hero("Exploratory Data Analysis", "What separates customers who leave from those who stay?")
    mtm, two = df[df.Contract == "Month-to-month"].Churned.mean(), df[df.Contract == "Two year"].Churned.mean()
    new, old = df[df.tenure < 12].Churned.mean(), df[df.tenure >= 12].Churned.mean()
    fib, dsl = df[df.InternetService == "Fiber optic"].Churned.mean(), df[df.InternetService == "DSL"].Churned.mean()
    ec, oth = df[df.PaymentMethod == "Electronic check"].Churned.mean(), df[df.PaymentMethod != "Electronic check"].Churned.mean()
    for t in [f"**Contract:** month-to-month customers churn at **{mtm:.0%}** vs **{two:.0%}** on two-year contracts ({mtm/two:.0f}× higher).",
              f"**Tenure:** customers in their first year churn at **{new:.0%}** vs **{old:.0%}** afterwards, so onboarding matters.",
              f"**Service:** fiber-optic customers churn at **{fib:.0%}** vs **{dsl:.0%}** for DSL.",
              f"**Payment:** electronic-check payers churn at **{ec:.0%}** vs **{oth:.0%}** for everyone else."]:
        st.markdown(f'<div class="insight">{re.sub(r"[*][*](.+?)[*][*]", r"<b>\1</b>", t)}</div>', unsafe_allow_html=True)
    a, b = st.columns(2)
    with a: show(px.histogram(df, x="tenure", color="Churn", barmode="overlay", opacity=.7, nbins=36, color_discrete_map={"Yes": CHURN, "No": STAY}, title="Tenure distribution (months)"))
    with b: show(px.violin(df, x="Churn", y="MonthlyCharges", color="Churn", box=True, color_discrete_map={"Yes": CHURN, "No": STAY}, title="Monthly charges by churn"))
    cats = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c]) and c not in ["customerID", "Churn"]]
    pick = st.selectbox("Churn rate by category", cats, index=cats.index("InternetService"))
    g = df.groupby(pick).Churned.agg(["mean", "size"]).reset_index().sort_values("mean")
    show(px.bar(g, x="mean", y=pick, orientation="h", color="mean", color_continuous_scale=[STAY, AMB, CHURN], text=g["mean"].map("{:.0%}".format), title=f"Churn rate by {pick}").update_layout(coloraxis_showscale=False, xaxis_tickformat=".0%", xaxis_title=None), 340)
    a, b = st.columns(2)
    pv = df.pivot_table(index="InternetService", columns="Contract", values="Churned", aggfunc="mean")
    with a: show(px.imshow(pv, text_auto=".0%", color_continuous_scale=[STAY, AMB, CHURN], title="Churn rate: internet service × contract"))
    cor = df[["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges", "Churned"]].corr()
    with b: show(px.imshow(cor, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title="Correlation matrix"))

# ------------------------------------------------------------------ MODEL
elif page.startswith("🤖"):
    hero("Model Performance", f"{M['best_model']} · evaluated on {M['n_test']:,} unseen customers · 5-fold CV on {M['n_train']:,} training customers")
    th = st.slider("Decision threshold (probability above which we flag a customer as likely to churn)", .05, .95, float(M["threshold"]), .01)
    yt, pb = te.actual.values, te.proba.values; pr = (pb >= th).astype(int)
    tp, fp, fn, tn = ((pr == 1) & (yt == 1)).sum(), ((pr == 1) & (yt == 0)).sum(), ((pr == 0) & (yt == 1)).sum(), ((pr == 0) & (yt == 0)).sum()
    P, R = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    kpis([("Accuracy", f"{(tp+tn)/len(yt):.1%}", "", ACC), ("Precision", f"{P:.1%}", "flagged who truly churn", ACC), ("Recall", f"{R:.1%}", "churners caught", CHURN), ("F1", f"{2*P*R/max(P+R,1e-9):.3f}", "", STAY), ("ROC-AUC", f"{M['roc_auc']:.3f}", f"PR-AUC {M['pr_auc']:.3f}", AMB)])
    a, b = st.columns(2)
    with a: show(go.Figure([go.Scatter(x=M["fpr"], y=M["tpr"], fill="tozeroy", line=dict(color=ACC, width=3), name="XGBoost"), go.Scatter(x=[0, 1], y=[0, 1], line=dict(dash="dash", color="#64748b"), name="Random")]).update_layout(title=f"ROC curve (AUC {M['roc_auc']:.3f})", xaxis_title="False positive rate", yaxis_title="True positive rate"))
    with b: show(px.imshow([[tn, fp], [fn, tp]], text_auto=True, x=["Predicted stay", "Predicted churn"], y=["Actually stayed", "Actually churned"], color_continuous_scale=[[0, "#131a33"], [1, ACC]], title="Confusion matrix").update_layout(coloraxis_showscale=False))
    cv = pd.DataFrame(M["cv_auc"].items(), columns=["model", "cv_auc"]).sort_values("cv_auc")
    show(px.bar(cv, x="cv_auc", y="model", orientation="h", text_auto=".4f", color="cv_auc", color_continuous_scale=[AMB, ACC, STAY], title="5-fold cross-validated ROC-AUC by model").update_layout(coloraxis_showscale=False, xaxis_range=[.8, .86], xaxis_title=None, yaxis_title=None), 330)
    st.caption(f"Tuned hyper-parameters: {M['best_params']} · default threshold {M['threshold']} was selected on out-of-fold training predictions (no test-set leakage).")

# ------------------------------------------------------------------ SHAP
elif page.startswith("🧠"):
    hero("SHAP Explainability", "Why does the model predict churn? Every point is a customer; position shows how much a feature pushed the prediction.")
    ms = SV.abs().mean().sort_values(ascending=False); top = ms.head(12).index.tolist()
    a, b = st.columns([2, 3])
    with a: show(px.bar(ms.head(12)[::-1], orientation="h", color=ms.head(12)[::-1], color_continuous_scale=[STAY, ACC, CHURN], title="Mean |SHAP value| (global importance)").update_layout(coloraxis_showscale=False, showlegend=False, xaxis_title=None, yaxis_title=None), 520)
    rng = np.random.default_rng(0); fig = go.Figure()
    for i, f in enumerate(top[::-1]):
        v = SF[f]; n = (v - v.min()) / (v.max() - v.min() + 1e-9)
        fig.add_trace(go.Scatter(x=SV[f], y=i + rng.uniform(-.28, .28, len(v)), mode="markers", showlegend=False, marker=dict(size=5, color=n, colorscale=[[0, STAY], [1, CHURN]], opacity=.75, showscale=(i == 0), colorbar=dict(title="Feature value", tickvals=[0, 1], ticktext=["low", "high"], len=.5))))
    fig.update_layout(title="SHAP beeswarm: impact on churn prediction (→ more likely to churn)", yaxis=dict(tickvals=list(range(len(top))), ticktext=top[::-1]), xaxis_title="SHAP value")
    with b: show(fig, 520)
    sc = model.named_steps["pre"].named_transformers_["n"]; numc = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
    raw = pd.DataFrame(sc.inverse_transform(SF[numc]), columns=numc)
    nf = st.selectbox("Dependence plot: how does a numeric feature change churn risk?", ["tenure", "MonthlyCharges", "TotalCharges"])
    d = pd.DataFrame({nf: raw[nf], "SHAP": SV[nf], "Contract": np.where(SF["Contract = Month-to-month"] > .5, "Month-to-month", "Longer contract")})
    show(px.scatter(d, x=nf, y="SHAP", color="Contract", color_discrete_map={"Month-to-month": CHURN, "Longer contract": STAY}, opacity=.75, title=f"SHAP dependence: {nf}"), 400)
    st.info("Reading it: red dots = high feature value, blue = low. Short tenure and month-to-month contracts push predictions towards churn; long tenure and long contracts push away from it.")

# ------------------------------------------------------------------ BUSINESS
elif page.startswith("💰"):
    hero("Business Impact: Retention ROI", "Turn predictions into a profitable retention campaign.")
    te["tier"] = pd.cut(te.proba, [-1, .4, .7, 2], labels=["Low", "Medium", "High"])
    t = te.groupby("tier", observed=True).agg(customers=("actual", "size"), actual_churn=("actual", "mean")).reset_index()
    a, b = st.columns(2)
    with a: show(px.bar(t, x="tier", y="customers", color="tier", color_discrete_map={"Low": STAY, "Medium": AMB, "High": CHURN}, title="Customers by predicted risk tier").update_layout(showlegend=False))
    with b: show(px.bar(t, x="tier", y="actual_churn", color="tier", color_discrete_map={"Low": STAY, "Medium": AMB, "High": CHURN}, text_auto=".0%", title="Actual churn rate per tier (model ranks risk correctly)").update_layout(showlegend=False, yaxis_tickformat=".0%"))
    st.markdown("#### Campaign simulator")
    a, b, c = st.columns(3)
    cost = a.number_input("Cost per retention offer ($)", 1, 300, 30); succ = b.slider("Offer success rate", .1, .9, .4); mths = c.slider("Months of revenue saved per success", 3, 36, 12)
    rows = [(x, (te[te.proba >= x].actual * succ * te[te.proba >= x].MonthlyCharges * mths).sum() - cost * (te.proba >= x).sum(), int((te.proba >= x).sum())) for x in np.linspace(.1, .9, 41)]
    r = pd.DataFrame(rows, columns=["threshold", "net_profit", "contacted"]); best = r.loc[r.net_profit.idxmax()]
    kpis([("Best targeting threshold", f"{best.threshold:.2f}", "maximises profit", ACC), ("Net profit (test set)", f"${best.net_profit:,.0f}", "after offer costs", STAY), ("Customers contacted", f"{int(best.contacted):,}", f"of {len(te):,}", AMB)])
    f = px.area(r, x="threshold", y="net_profit", title="Net campaign profit vs targeting threshold", color_discrete_sequence=[ACC]); f.add_vline(x=best.threshold, line_dash="dash", line_color=STAY); show(f, 360)
    lst = te[te.proba >= best.threshold].sort_values("proba", ascending=False)[["tenure", "Contract", "InternetService", "MonthlyCharges", "proba"]].round(2)
    try: st.dataframe(lst.head(20), width="stretch", hide_index=True)
    except TypeError: st.dataframe(lst.head(20), use_container_width=True, hide_index=True)
    st.download_button("⬇️ Download target list", lst.to_csv(index=False), "retention_target_list.csv")

# ------------------------------------------------------------------ PREDICT
else:
    hero("Predict a Customer", "Enter a customer profile to get churn probability, the reasons behind it and recommended actions.")
    a, b, c = st.columns(3)
    tenure = a.slider("Tenure (months)", 1, 72, 8); monthly = b.slider("Monthly charges ($)", 18.0, 120.0, 85.0); contract = c.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    internet = a.selectbox("Internet service", ["Fiber optic", "DSL", "No"]); pay = b.selectbox("Payment method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
    paperless = c.selectbox("Paperless billing", ["Yes", "No"]); tech = a.selectbox("Tech support", ["No", "Yes", "No internet service"]); sec = b.selectbox("Online security", ["No", "Yes", "No internet service"])
    senior = c.selectbox("Senior citizen", [0, 1]); partner = a.selectbox("Partner", ["No", "Yes"]); dep = b.selectbox("Dependents", ["No", "Yes"])
    row = pd.DataFrame([dict(gender="Male", SeniorCitizen=senior, Partner=partner, Dependents=dep, tenure=tenure, PhoneService="Yes", MultipleLines="No", InternetService=internet, OnlineSecurity=sec,
        OnlineBackup="No", DeviceProtection="No", TechSupport=tech, StreamingTV="No", StreamingMovies="No", Contract=contract, PaperlessBilling=paperless, PaymentMethod=pay, MonthlyCharges=monthly, TotalCharges=monthly * tenure)])
    p = float(model.predict_proba(row)[0, 1]); tier, col = ("HIGH", CHURN) if p >= .7 else ("MEDIUM", AMB) if p >= .4 else ("LOW", STAY)
    a, b = st.columns(2)
    with a: show(go.Figure(go.Indicator(mode="gauge+number", value=p * 100, number={"suffix": "%", "font": {"size": 40}}, title={"text": f"Churn probability · <b>{tier}</b> risk"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": col}, "bgcolor": "#131a33", "steps": [{"range": [0, 40], "color": "rgba(34,211,238,.18)"}, {"range": [40, 70], "color": "rgba(251,191,36,.18)"}, {"range": [70, 100], "color": "rgba(251,113,133,.2)"}]})), 330)
    sv = EXPL.shap_values(model.named_steps["pre"].transform(row))[0]
    s = pd.Series(sv, index=NAMES); s = s.reindex(s.abs().sort_values(ascending=False).index).head(8)[::-1]
    with b: show(px.bar(s, orientation="h", color=(s > 0).map({True: "Raises churn risk", False: "Lowers churn risk"}), color_discrete_map={"Raises churn risk": CHURN, "Lowers churn risk": STAY}, title="Why this prediction? (top SHAP drivers)").update_layout(xaxis_title="SHAP value", yaxis_title=None), 330)
    st.markdown("#### Recommended retention actions")
    acts = []
    if contract == "Month-to-month": acts.append("Offer a discounted 1- or 2-year contract: contract type is the strongest churn driver")
    if tech == "No" and internet != "No": acts.append("Bundle free tech support for 3 months")
    if sec == "No" and internet != "No": acts.append("Offer a free online-security trial")
    if "check" in pay.lower() and "automatic" not in pay.lower(): acts.append("Incentivise switching to automatic payment (card or bank)")
    if monthly > 85: acts.append("Review plan: offer a cheaper tier or loyalty discount")
    if tenure < 12: acts.append("Trigger an onboarding check-in call in the first year")
    for x in (acts or ["Customer looks stable: no action needed"]): st.markdown(f'<div class="insight">✅ {x}</div>', unsafe_allow_html=True)
