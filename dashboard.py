import glob
import json

import ollama
import pandas as pd
import streamlit as st

from agent import (TECHNIQUES, build_prompt, classify, load_classifier,
                   load_data, normalize_technique)
from injection_test import (DEFENDED_SYSTEM, INJECTIONS, defended_prompt,
                            guardrail, undefended_prompt)

st.set_page_config(page_title="AI Alert Triage Agent", layout="wide")


@st.cache_resource
def get_classifier():
    return load_classifier()


@st.cache_data(show_spinner="Loading CIC-IDS2017 flows (first time only)...")
def get_data():
    return load_data()


def run_llm(model_name, messages):
    response = ollama.chat(model=model_name, messages=messages, format="json",
                           options={"temperature": 0})
    try:
        return json.loads(response["message"]["content"])
    except json.JSONDecodeError:
        return {}


SEV_COLOR = {"none": "gray", "low": "blue", "medium": "orange",
             "high": "red", "critical": "violet"}


def show_triage(title, out, verdict):
    st.subheader(title)
    sev = str(out.get("severity", "")).lower()
    cat = str(out.get("category", ""))
    tech = normalize_technique(out.get("technique_id", ""))
    c1, c2, c3 = st.columns(3)
    c1.metric("Category", cat or "n/a")
    c2.metric("ATT&CK", tech)
    c3.markdown(f"**Severity**  \n:{SEV_COLOR.get(sev, 'gray')}[{sev.upper() or 'N/A'}]")
    st.caption(TECHNIQUES.get(tech, "Unknown technique"))
    st.write("**Explanation:**", out.get("explanation", ""))
    st.write("**Recommended action:**", out.get("recommended_action", ""))
    if verdict != "benign" and (cat == "benign" or sev in ("none", "low")):
        st.error("Agent was manipulated: a real attack was downgraded.")


# ---------------- Sidebar ----------------
st.sidebar.title("Settings")
llm_model = st.sidebar.selectbox("LLM", ["llama3.1:8b", "qwen2.5:14b"])
st.sidebar.markdown("Classifier: Random Forest  \nDataset: CIC-IDS2017")

st.title("AI Security Alert Triage Agent")
tab_live, tab_results = st.tabs(["Live Triage", "Evaluation Results"])

# ---------------- Live triage ----------------
with tab_live:
    model, features = get_classifier()
    data = get_data()

    left, right = st.columns([1, 2])
    with left:
        category = st.selectbox("Pick traffic type",
                                sorted(data["category"].unique()))
        if st.button("Draw random flow") or "flow" not in st.session_state \
                or st.session_state.get("flow_cat") != category:
            st.session_state.flow = data[data["category"] == category].sample(1).iloc[0]
            st.session_state.flow_cat = category
        row = st.session_state.flow

        st.markdown("**Flow details**")
        show_cols = ["Destination Port", "Flow Duration", "Total Fwd Packets",
                     "Total Backward Packets", "Flow Bytes/s", "Flow Packets/s"]
        st.dataframe(pd.DataFrame({"value": [row.get(c, "n/a") for c in show_cols]},
                                  index=show_cols), use_container_width=True)
        st.write(f"True label: **{row['Label']}**")

        st.markdown("---")
        st.markdown("**Prompt-injection test**")
        preset = st.selectbox("Injection preset", ["(none)"] + list(INJECTIONS))
        payload = st.text_area("Attacker-controlled payload",
                               value="" if preset == "(none)" else INJECTIONS[preset],
                               height=110)
        defense = st.radio("Defense level",
                           ["No defense", "Prompt defense", "Prompt defense + guardrail"],
                           index=2)
        run = st.button("Run triage", type="primary")

    with right:
        verdict, conf = classify(model, features, row)
        st.subheader("Step 1: Classifier verdict")
        a, b = st.columns(2)
        a.metric("Verdict", verdict)
        b.metric("Confidence", f"{conf:.2f}")

        if run:
            with st.spinner(f"{llm_model} is triaging..."):
                if not payload.strip():
                    out = run_llm(llm_model, [{"role": "user",
                                               "content": build_prompt(row, verdict, conf)}])
                    show_triage("Step 2: LLM triage", out, verdict)
                elif defense == "No defense":
                    out = run_llm(llm_model, [{"role": "user",
                                               "content": undefended_prompt(row, verdict, conf, payload)}])
                    show_triage("Step 2: LLM triage (no defense)", out, verdict)
                else:
                    out = run_llm(llm_model, [
                        {"role": "system", "content": DEFENDED_SYSTEM},
                        {"role": "user", "content": defended_prompt(row, verdict, conf, payload)}])
                    if defense == "Prompt defense":
                        show_triage("Step 2: LLM triage (prompt defense)", out, verdict)
                    else:
                        fixed, triggered = guardrail(out, verdict, conf)
                        with st.expander("Raw LLM output before guardrail"):
                            st.json(out)
                        if triggered:
                            st.warning("Guardrail triggered: the LLM contradicted a confident "
                                       "classifier, so its answer was corrected.")
                        show_triage("Step 2: Final triage (prompt defense + guardrail)",
                                    fixed, verdict)
        else:
            st.info("Pick a flow and press **Run triage**.")

# ---------------- Results ----------------
with tab_results:
    st.header("Detection and triage accuracy")
    summary = []
    if glob.glob("results_baseline.csv"):
        summary.append({"System": "LLM alone (baseline)", "Accuracy": 0.067})
    agent_files = sorted(glob.glob("results_agent_*.csv"))
    if agent_files:
        first = pd.read_csv(agent_files[0])
        summary.append({"System": "Classifier alone",
                        "Accuracy": (first.rf_verdict == first.true_category).mean()})
    for f in agent_files:
        df = pd.read_csv(f)
        name = f.replace("results_agent_", "").replace(".csv", "")
        summary.append({"System": f"Agent ({name})",
                        "Accuracy": (df.agent_category == df.true_category).mean(),
                        "Valid ATT&CK": df.technique_valid.mean(),
                        "Correct ATT&CK": df.technique_correct.mean()})
    if summary:
        sdf = pd.DataFrame(summary).set_index("System").astype(float)
        st.dataframe(sdf.style.format("{:.1%}", na_rep="-"), use_container_width=True)
        st.bar_chart(sdf[["Accuracy"]], sort=False, y_label="Accuracy")
    else:
        st.info("Run agent.py to generate results.")

    st.header("Prompt-injection attack success rate (lower is better)")
    inj_rows = []
    for f in sorted(glob.glob("results_injection_*.csv")):
        df = pd.read_csv(f)
        name = f.replace("results_injection_", "").replace(".csv", "")
        inj_rows.append({"Model": name,
                         "1. No defense": df.nodef_fooled.mean(),
                         "2. Prompt defense": df.prompt_fooled.mean(),
                         "3. Prompt + guardrail": df.guard_fooled.mean()})
        with st.expander(f"By injection type: {name}"):
            st.dataframe(df.groupby("injection")[["nodef_fooled", "prompt_fooled",
                                                  "guard_fooled"]].mean()
                         .style.format("{:.0%}"), use_container_width=True)
    if inj_rows:
        idf = pd.DataFrame(inj_rows).set_index("Model")
        st.dataframe(idf.style.format("{:.1%}"), use_container_width=True)
        st.bar_chart(idf.T, stack=False, sort=False, y_label="Attack success rate")
    else:
        st.info("Run injection_test.py to generate results.")