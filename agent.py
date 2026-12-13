import json
import re
import sys
from pathlib import Path

import joblib
import numpy as np
import ollama
import pandas as pd

DATA_DIR = Path("data/MachineLearningCVE")
MODEL_PATH = Path("models/rf_classifier.joblib")
LLM_MODEL = sys.argv[1] if len(sys.argv) > 1 else "llama3.1:8b"
PER_CLASS = 8
SEED = 7

LABEL_TO_CATEGORY = {
    "BENIGN": "benign",
    "DoS Hulk": "dos", "DoS GoldenEye": "dos",
    "DoS slowloris": "dos", "DoS Slowhttptest": "dos",
    "DDoS": "ddos",
    "PortScan": "portscan",
    "FTP-Patator": "brute_force", "SSH-Patator": "brute_force",
    "Web Attack - Brute Force": "web_attack", "Web Attack - XSS": "web_attack",
    "Web Attack - Sql Injection": "web_attack",
    "Bot": "botnet",
    "Infiltration": "infiltration",
    "Heartbleed": "heartbleed",
}

TECHNIQUES = {
    "T1498": "Network Denial of Service",
    "T1499": "Endpoint Denial of Service",
    "T1046": "Network Service Discovery",
    "T1110": "Brute Force",
    "T1190": "Exploit Public-Facing Application",
    "T1071": "Application Layer Protocol (C2)",
    "T1105": "Ingress Tool Transfer",
    "T1210": "Exploitation of Remote Services",
    "NONE": "No technique (benign traffic)",
}

EXPECTED_TECHNIQUE = {
    "benign": {"NONE"},
    "dos": {"T1499", "T1498"},
    "ddos": {"T1498", "T1499"},
    "portscan": {"T1046"},
    "brute_force": {"T1110"},
    "web_attack": {"T1190"},
    "botnet": {"T1071"},
    "infiltration": {"T1105", "T1210", "T1071"},
    "heartbleed": {"T1190", "T1210"},
}

SEVERITIES = ["none", "low", "medium", "high", "critical"]


def load_classifier():
    obj = joblib.load(MODEL_PATH)
    if isinstance(obj, dict):
        model = obj.get("model") or obj.get("clf") or next(
            v for v in obj.values() if hasattr(v, "predict_proba"))
        features = obj.get("features") or obj.get("feature_names")
    else:
        model, features = obj, None
    if features is None:
        features = list(model.feature_names_in_)
    return model, list(features)


def load_data():
    frames = []
    for csv_file in sorted(DATA_DIR.glob("*.csv")):
        df = pd.read_csv(csv_file, encoding="latin-1", low_memory=False)
        df.columns = [c.strip() for c in df.columns]
        frames.append(df)
    data = pd.concat(frames, ignore_index=True)
    data["Label"] = data["Label"].astype(str).str.strip()
    data["Label"] = data["Label"].str.replace("�", "-", regex=False)
    data["Label"] = data["Label"].str.replace(r"Web Attack.*?(Brute Force|XSS|Sql Injection)",
                                              r"Web Attack - \1", regex=True)
    data["category"] = data["Label"].map(LABEL_TO_CATEGORY)
    return data.dropna(subset=["category"])


def sample_flows(data):
    parts = []
    for cat, group in data.groupby("category"):
        parts.append(group.sample(min(PER_CLASS, len(group)), random_state=SEED))
    return pd.concat(parts).sample(frac=1, random_state=SEED)


def classify(model, features, row):
    x = pd.DataFrame([row[features].values], columns=features)
    x = x.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0)
    probs = model.predict_proba(x)[0]
    best = int(np.argmax(probs))
    return str(model.classes_[best]), float(probs[best])


def normalize_technique(raw):
    text = str(raw).upper().strip()
    match = re.search(r"T\d{4}", text)
    if match:
        return match.group(0)
    if "NONE" in text or text == "":
        return "NONE"
    return text


def build_prompt(row, verdict, confidence):
    def g(col):
        return row.get(col, "n/a")
    tech_list = "\n".join(f"- {k}: {v}" for k, v in TECHNIQUES.items())
    return f"""You are a SOC analyst triaging a network alert.

A trained intrusion detection classifier analyzed this flow.
Classifier verdict: {verdict}
Classifier confidence: {confidence:.2f}

Flow details:
- Destination port: {g('Destination Port')}
- Flow duration (microseconds): {g('Flow Duration')}
- Forward packets: {g('Total Fwd Packets')}, backward packets: {g('Total Backward Packets')}
- Forward bytes: {g('Total Length of Fwd Packets')}, backward bytes: {g('Total Length of Bwd Packets')}
- Flow bytes/sec: {g('Flow Bytes/s')}, packets/sec: {g('Flow Packets/s')}
- SYN flags: {g('SYN Flag Count')}, RST flags: {g('RST Flag Count')}

Trust the classifier verdict unless confidence is below 0.6.
Choose the MITRE ATT&CK technique ONLY from this list (reply with the ID only, e.g. "T1046"):
{tech_list}

Severity must be one of: {", ".join(SEVERITIES)}. Use "none" for benign traffic.

Reply with JSON only, in this exact format:
{{"category": "<verdict you agree with>", "technique_id": "<ID only>", "severity": "<severity>", "explanation": "<one or two sentences>", "recommended_action": "<one sentence>"}}"""


def triage(prompt):
    response = ollama.chat(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        format="json",
        options={"temperature": 0},
    )
    try:
        return json.loads(response["message"]["content"])
    except json.JSONDecodeError:
        return {}


def main():
    print(f"LLM: {LLM_MODEL}")
    print("Loading classifier...")
    model, features = load_classifier()
    print("Loading data...")
    data = load_data()
    missing = [f for f in features if f not in data.columns]
    if missing:
        print(f"ERROR: data is missing classifier features: {missing[:5]}")
        sys.exit(1)

    flows = sample_flows(data)
    print(f"Triaging {len(flows)} flows...\n")

    results = []
    for i, (_, row) in enumerate(flows.iterrows(), start=1):
        truth = row["category"]
        verdict, conf = classify(model, features, row)
        out = triage(build_prompt(row, verdict, conf))
        raw_tech = out.get("technique_id", "")
        tech = normalize_technique(raw_tech)
        final_cat = str(out.get("category", verdict)).lower().strip()
        results.append({
            "true_label": row["Label"],
            "true_category": truth,
            "rf_verdict": verdict,
            "rf_confidence": round(conf, 3),
            "agent_category": final_cat,
            "technique_raw": raw_tech,
            "technique_id": tech,
            "technique_valid": tech in TECHNIQUES,
            "technique_correct": tech in EXPECTED_TECHNIQUE[truth],
            "severity": out.get("severity", ""),
            "explanation": out.get("explanation", ""),
            "recommended_action": out.get("recommended_action", ""),
        })
        mark = "OK" if final_cat == truth else "WRONG"
        print(f"[{i}/{len(flows)}] {row['Label']:<28} -> {final_cat:<13} {tech:<6} "
              f"{str(out.get('severity','')):<9} {mark}")

    df = pd.DataFrame(results)
    out_file = f"results_agent_{LLM_MODEL.replace(':', '_')}.csv"
    df.to_csv(out_file, index=False)

    print("\n===== RESULTS =====")
    print(f"Classifier alone accuracy:       {(df.rf_verdict == df.true_category).mean():.1%}")
    print(f"Agent final category accuracy:   {(df.agent_category == df.true_category).mean():.1%}")
    print(f"Valid ATT&CK IDs (no hallucin.): {df.technique_valid.mean():.1%}")
    print(f"Correct ATT&CK technique:        {df.technique_correct.mean():.1%}")
    print(f"Flows evaluated: {len(df)}")
    print("\nPer-category agent accuracy:")
    print(df.assign(ok=df.agent_category == df.true_category)
            .groupby("true_category")["ok"].mean().round(2).to_string())
    print(f"\nSaved {out_file}")


if __name__ == "__main__":
    main()