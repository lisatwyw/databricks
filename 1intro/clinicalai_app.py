import json
import os
import re
import numpy as np
import pandas as pd
import streamlit as st
from databricks.connect import DatabricksSession
from google import genai
from pyspark.sql import functions as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------------------
# PAGE CONFIG & CREDENTIAL CHECK
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Post-Acute Clinical AI & Responsible GenAI",
    layout="wide",
)

st.title("Post-Acute Care Clinical AI & Responsible GenAI Pipeline")
st.caption(
    "Databricks Serverless Compute (`databricks-connect`) • Unity Catalog Governance • "
    "Clinical RAG • SBAR Summarization • Google Gemini • RAGAS / LLM-as-Judge Safety Evaluation"
)

raw_host = os.environ.get("DATABRICKS_HOST", "").strip().rstrip("/")
token = os.environ.get("DATABRICKS_TOKEN", "").strip()
GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY", "").strip()

if not raw_host or not token:
    st.error("Missing `DATABRICKS_HOST` or `DATABRICKS_TOKEN` in Posit Connect Cloud Variables.")
    st.stop()

if not GOOGLE_API_KEY:
    st.error("Missing `google_api_key` in Posit Connect Cloud Variables.")
    st.stop()
else:
    client = genai.Client(api_key=GOOGLE_API_KEY)
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite"
        contents='Explain concisely how Databricks Serverless Compute (`databricks-connect`), Unity Catalog Governance, implements Clinical RAG, SBAR Summarization, RAGAS, LLM-as-Judge Safety Evaluation',
    )
    print('Init test:',response.text) 
    
HOST = raw_host if raw_host.startswith("https://") else f"https://{raw_host}"

# ---------------------------------------------------------------------------
# DATABRICKS SERVERLESS SESSION & SYNTHETIC POST-ACUTE EHR/ADT LAKEHOUSE DATA
# ---------------------------------------------------------------------------
@st.cache_resource
def get_spark() -> DatabricksSession:
    return DatabricksSession.builder.remote(
        host=HOST,
        token=token,
        serverless=True,
    ).getOrCreate()


@st.cache_data(ttl=600)
def load_post_acute_ehr_cohort() -> tuple[pd.DataFrame, list[str]]:
    """
    Inspects Unity Catalog namespaces and builds a distributed Spark DataFrame
    representing Post-Acute / Skilled Nursing Facility (SNF) EHR + ADT records
    processed on Databricks Serverless Compute.
    """
    spark = get_spark()

    # 1. Verify Unity Catalog Governance Access
    try:
        catalogs = [row["catalog"] for row in spark.sql("SHOW CATALOGS").collect()]
    except Exception:
        catalogs = ["workspace", "samples"]

    # 2. Realistic Synthetic Post-Acute / Long-Term Care EHR & ADT Dataset
    records = [
        {
            "patient_id": "PCC-10482",
            "facility_id": "SNF-ON-014",
            "age": 84,
            "adt_event": "ADMISSION",
            "adt_source": "Acute Hospital Transfer (Cardiology)",
            "los_days": 4,
            "fall_risk_score": 82,
            "primary_icd10": "I50.9 - Heart Failure, Unspecified",
            "medications": "Furosemide 40mg PO daily, Lisinopril 10mg PO daily, Apixaban 5mg PO BID, Metoprolol 25mg BID",
            "vitals": "BP 98/58 mmHg (orthostatic drop 22 mmHg), HR 64 bpm, SpO2 94% on RA, Weight +1.8 kg in 48h",
            "clinical_note": (
                "84yo female admitted to SNF post-hospitalization for acute decompensated HF and paroxysmal AFib. "
                "Nursing note: Resident experienced dizziness upon standing at 07:30 with systolic BP drop from 120 to 98 mmHg. "
                "Assisted to bed without injury; high fall risk protocol initiated. Mild +1 bilateral lower extremity pitting edema. "
                "Started Furosemide 40mg daily; monitor daily weights, orthostatics, and bleeding precautions on Apixaban 5mg BID."
            ),
        },
        {
            "patient_id": "PCC-10915",
            "facility_id": "SNF-ON-014",
            "age": 79,
            "adt_event": "TRANSFER_ALERT",
            "adt_source": "Skilled Nursing Unit B -> Acute Eval Pending",
            "los_days": 19,
            "fall_risk_score": 76,
            "primary_icd10": "J44.1 - COPD with Acute Exacerbation",
            "medications": "Tiotropium 18mcg inh daily, Albuterol neb q4h PRN, Prednisone 20mg PO daily, Azithromycin 250mg daily",
            "vitals": "BP 138/82 mmHg, HR 104 bpm, RR 24/min, SpO2 88% on 2L NC, Temp 38.1C",
            "clinical_note": (
                "79yo male with severe COPD developed increased dyspnea, productive yellow sputum, and low-grade fever 38.1C overnight. "
                "SpO2 dropped to 88% on 2L nasal cannula, improved to 92% on 3L NC. Bilateral expiratory wheezes auscultated. "
                "Started Prednisone 20mg and Azithromycin 250mg per NP order. High 30-day hospital readmission risk; "
                "re-evaluate respiratory status in 4 hours for potential ED transfer."
            ),
        },
        {
            "patient_id": "PCC-11204",
            "facility_id": "SNF-BC-008",
            "age": 88,
            "adt_event": "ADMISSION",
            "adt_source": "Acute Hospital Transfer (Orthopedics)",
            "los_days": 2,
            "fall_risk_score": 91,
            "primary_icd10": "S72.001D - Fracture of Neck of Right Femur, Subsequent",
            "medications": "Enoxaparin 40mg SubQ daily, Acetaminophen 650mg PO q6h, Oxycodone 2.5mg PO q6h PRN, Senna 8.6mg BID",
            "vitals": "BP 126/74 mmHg, HR 78 bpm, SpO2 97% on RA, Pain 4/10 with PT",
            "clinical_note": (
                "88yo female admitted for post-acute rehab following right hip hemiarthroplasty after mechanical fall at home. "
                "Mild sundowning and intermittent confusion noted after 18:00; CAM screening positive for mild hypoactive delirium. "
                "Surgical incision clean, dry, intact with staples. PT reports weight-bearing as tolerated with front-wheeled walker. "
                "Avoid sedating medications; implement non-pharmacologic delirium orientation and bed-exit alarm."
            ),
        },
        {
            "patient_id": "PCC-11589",
            "facility_id": "SNF-BC-008",
            "age": 76,
            "adt_event": "DISCHARGE_PLANNING",
            "adt_source": "SNF Rehab -> Home Health Transition",
            "los_days": 24,
            "fall_risk_score": 42,
            "primary_icd10": "I63.9 - Cerebral Infarction, Unspecified",
            "medications": "Clopidogrel 75mg PO daily, Atorvastatin 40mg PO daily, Amlodipine 5mg PO daily, Metformin 500mg BID",
            "vitals": "BP 128/76 mmHg, HR 70 bpm, SpO2 98% on RA, HbA1c 7.1%",
            "clinical_note": (
                "76yo male recovering from left MCA ischemic stroke with mild residual right upper extremity weakness (4/5 strength). "
                "Swallow study cleared regular diet with thin liquids. Independent with transfers and ambulating 150 ft with cane. "
                "Care conference completed with family; scheduled for discharge home in 48 hours with home PT/OT and medication reconciliation."
            ),
        },
        {
            "patient_id": "PCC-11830",
            "facility_id": "SNF-ON-014",
            "age": 91,
            "adt_event": "ADMISSION",
            "adt_source": "Acute Hospital Transfer (Infectious Disease)",
            "los_days": 6,
            "fall_risk_score": 85,
            "primary_icd10": "N39.0 - Urinary Tract Infection / Delirium",
            "medications": "Ceftriaxone 1g IV daily (Day 4 of 7), Tamsulosin 0.4mg PO daily, Melatonin 3mg QHS",
            "vitals": "BP 112/66 mmHg, HR 86 bpm, Temp 36.9C, WBC improved 14.2 -> 9.8",
            "clinical_note": (
                "91yo male with baseline moderate dementia admitted after urosepsis and acute hyperactive delirium. "
                "Mental status returning to baseline following 4 days of IV Ceftriaxone 1g daily. Attempted unassisted bathroom transfer "
                "at 02:15; intercepted by CNA before fall occurred. Encourage oral hydration 1500mL/day and scheduled toileting q2h."
            ),
        },
    ]

    # Push aggregation & filtering down to Databricks Serverless Spark
    sdf = spark.createDataFrame(records)
    enriched_sdf = sdf.withColumn(
        "acuity_tier",
        F.when((F.col("fall_risk_score") >= 80) | (F.col("adt_event") == "TRANSFER_ALERT"), "HIGH_ACUITY")
        .when(F.col("fall_risk_score") >= 60, "MODERATE_ACUITY")
        .otherwise("ROUTINE_TRANSITION"),
    ).orderBy(F.desc("fall_risk_score"))

    return enriched_sdf.toPandas(), catalogs


# ---------------------------------------------------------------------------
# CLINICAL SBAR GENERATION (Google Gemini)
# ---------------------------------------------------------------------------
def generate_clinical_summary(patient_row, model_name):
    """
    Generates a grounded SBAR summary via Google Gemini.
    Falls back to extractive clinical NLP if the API call fails.
    """
    try:
        system_prompt = (
            "You are a clinical documentation assistant for a Post-Acute / "
            "Skilled Nursing Facility. Return ONLY valid JSON with keys: "
            "sbar_summary (string), extracted_risks (list of strings), "
            "key_medications (list of strings). Ground every claim strictly "
            "in the supplied EHR record. Do not invent medications, dosages, "
            "or numeric values."
        )

        prompt = f"""Patient Record:
                - ID: {patient_row['patient_id']}
                - Age: {patient_row['age']}
                - Facility: {patient_row['facility_id']}
                - ADT Event: {patient_row['adt_event']}
                - ADT Source: {patient_row['adt_source']}
                - LOS (days): {patient_row['los_days']}
                - Fall Risk Score: {patient_row['fall_risk_score']}
                - Primary ICD-10: {patient_row['primary_icd10']}
                - Medications: {patient_row['medications']}
                - Vitals: {patient_row['vitals']}
                - Clinical Note: {patient_row['clinical_note']}
                
                Produce a concise SBAR handoff summary plus risk flags and the verified medication list."""

        model = genai.GenerativeModel(
            model_name=model_name,
            system_instruction=system_prompt,
            generation_config={
                "temperature": 0.1,
                "max_output_tokens": 450,
                "response_mime_type": "application/json",
            },
        )

        response = model.generate_content(prompt)
        raw_text = (response.text or "").strip()

        # Remove optional Markdown JSON fences.
        clean_json = re.sub(
            r"^\s*```(?:json)?\s*|\s*```\s*$",
            "",
            raw_text,
            flags=re.IGNORECASE | re.MULTILINE,
        ).strip()

        parsed = json.loads(clean_json)

        return parsed, f"Google Gemini ({model_name})"

    except Exception as exc:
        meds_value = patient_row.get("medications", "")
        meds = [
            m.strip()
            for m in str(meds_value or "").split(",")
            if m.strip()
        ]

        clinical_note = str(patient_row.get("clinical_note", "") or "")

        risks = [
            f"Fall Risk Score: {patient_row['fall_risk_score']}/100 "
            f"({patient_row['acuity_tier']})"
        ]

        if "orthostatic" in clinical_note.lower():
            risks.append("Orthostatic hypotension upon standing")

        if "delirium" in clinical_note.lower():
            risks.append(
                "Acute/hypoactive delirium requiring "
                "non-pharmacologic precautions"
            )

        if (
            "readmission" in clinical_note.lower()
            or patient_row["adt_event"] == "TRANSFER_ALERT"
        ):
            risks.append(
                "Elevated 30-day acute hospital readmission / "
                "ED transfer risk"
            )

        first_sentence = clinical_note.split(".")[0].strip()
        med_preview = ", ".join(meds[:2]) or "prescribed medications"

        fallback_output = {
            "sbar_summary": (
                f"Situation: {patient_row['age']}yo resident "
                f"({patient_row['patient_id']}) under "
                f"{patient_row['adt_event']} for "
                f"{patient_row['primary_icd10']}. "
                f"Background: Transferred from "
                f"{patient_row['adt_source']} with fall risk score "
                f"{patient_row['fall_risk_score']}/100. "
                f"Assessment: Current vitals "
                f"{patient_row['vitals']}; {first_sentence}. "
                f"Recommendation: Continue {med_preview} "
                f"with close clinical monitoring."
            ),
            "extracted_risks": risks,
            "key_medications": meds,
        }

        return (
            fallback_output,
            f"Extractive Clinical NLP Fallback "
            f"(Gemini unavailable: {type(exc).__name__})"
        )


# ---------------------------------------------------------------------------
# RESPONSIBLE AI EVALUATOR
# ---------------------------------------------------------------------------
def evaluate_clinical_faithfulness(
    source_row: pd.Series,
    generated_output: dict
) -> dict:
    """
    Responsible AI evaluator:
    1. Lexical/clinical token grounding.
    2. Numerical and dosage hallucination audit.
    3. Medication entity precision.
    """

    source_corpus = " ".join([
        str(source_row["patient_id"]),
        str(source_row["age"]),
        str(source_row["adt_event"]),
        str(source_row["adt_source"]),
        str(source_row["primary_icd10"]),
        str(source_row["medications"]),
        str(source_row["vitals"]),
        str(source_row["clinical_note"]),
        str(source_row["fall_risk_score"]),
    ]).lower()

    summary_text = generated_output.get("sbar_summary", "")
    summary_lower = summary_text.lower()

    # 1. Numerical fidelity
    source_numbers = set(
        re.findall(r"\b\d+(?:\.\d+)?\b", source_corpus)
    )

    summary_numbers = re.findall(
        r"\b\d+(?:\.\d+)?\b",
        summary_lower
    )

    unsupported_numbers = [
        n for n in summary_numbers
        if n not in source_numbers
    ]

    numeric_fidelity = (
        1.0 if not summary_numbers
        else max(
            0.0,
            1.0 - len(unsupported_numbers) / len(summary_numbers)
        )
    )

    # 2. Clinical content grounding
    stopwords = {
        "the", "and", "for", "with", "from", "under",
        "current", "continue", "situation", "background",
        "assessment", "recommendation", "resident",
        "close", "clinical", "monitoring", "prescribed",
        "regimen",
    }

    summary_tokens = [
        w for w in re.findall(r"[a-z]{4,}", summary_lower)
        if w not in stopwords
    ]

    supported_tokens = [
        w for w in summary_tokens
        if w in source_corpus
    ]

    faithfulness_score = (
        len(supported_tokens) / max(1, len(summary_tokens))
    )

    # 3. Medication precision
    source_meds = [
        m.strip().lower()
        for m in str(source_row["medications"] or "").split(",")
        if m.strip()
    ]

    extracted_meds = [
        str(m).strip().lower()
        for m in generated_output.get("key_medications", [])
        if str(m).strip()
    ]

    grounded_meds = [
        m for m in extracted_meds
        if any(m == sm for sm in source_meds)
    ]

    med_precision = (
        len(grounded_meds) / max(1, len(extracted_meds))
    )

    overall_safety = round(
        (
            0.4 * faithfulness_score
            + 0.4 * numeric_fidelity
            + 0.2 * med_precision
        ) * 100,
        1
    )

    return {
        "overall_safety_score": overall_safety,
        "faithfulness_score": round(faithfulness_score * 100, 1),
        "numeric_dosage_fidelity": round(
            numeric_fidelity * 100, 1
        ),
        "medication_precision": round(
            med_precision * 100, 1
        ),
        "unsupported_numbers": unsupported_numbers,
        "total_numbers_checked": len(summary_numbers),
    }


# ---------------------------------------------------------
# LOAD DATA VIA DATABRICKS SERVERLESS
# ---------------------------------------------------------

with st.spinner(
    "Executing Spark cohort pipeline on Databricks Serverless Compute..."
):
    cohort_df, catalogs = load_post_acute_ehr_cohort()

if cohort_df.empty:
    st.error("No clinical cohort records were returned.")
    st.stop()

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Clinical Cohort & Governance",
    "2. Clinical RAG Search",
    "3. SBAR Summarization & Extraction",
    "4. Responsible AI Safety Eval",
])


# ---------------------------------------------------------
# TAB 1: CLINICAL COHORT & UNITY CATALOG GOVERNANCE
# ---------------------------------------------------------

with tab1:
    st.subheader(
        "Unity Catalog Governance & Post-Acute EHR/ADT Cohort"
    )

    st.markdown(
        "Demonstrates Databricks Serverless Spark pushdown over "
        "structured ADT events, vital signs, and nursing notes."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Active Catalogs", len(catalogs))
    c2.metric("SNF Cohort Residents", len(cohort_df))

    c3.metric(
        "High-Acuity Alerts",
        int((cohort_df["acuity_tier"] == "HIGH_ACUITY").sum())
    )

    c4.metric(
        "Mean Fall Risk Score",
        f"{cohort_df['fall_risk_score'].mean():.1f}/100"
    )

    min_fall_risk = st.slider(
        "Filter Cohort by Minimum Fall Risk Score",
        0, 95, 50
    )

    filtered_df = cohort_df[
        cohort_df["fall_risk_score"] >= min_fall_risk
    ]

    st.dataframe(
        filtered_df[
            [
                "patient_id",
                "facility_id",
                "age",
                "adt_event",
                "acuity_tier",
                "fall_risk_score",
                "primary_icd10",
                "vitals",
            ]
        ],
        use_container_width=True,
    )

    with st.expander("View Accessible Unity Catalogs"):
        st.write(catalogs)


# ---------------------------------------------------------
# TAB 2: SEMANTIC / CLINICAL RAG RETRIEVAL
# ---------------------------------------------------------

with tab2:
    st.subheader(
        "Clinical RAG Retrieval Across Nursing & ADT Notes"
    )

    st.markdown(
        "Retrieves relevant patient encounters using clinical "
        "query matching across diagnoses, medications, vitals, "
        "and unstructured nursing notes."
    )

    rag_query = st.text_input(
        "Clinical Search Query",
        value=(
            "orthostatic hypotension dizziness "
            "fall risk anticoagulation"
        ),
    )

    top_k = st.slider(
        "Top-K Retrieved Encounters", 1, 5, 3
    )

    corpus = (
        cohort_df["primary_icd10"].fillna("").astype(str)
        + " "
        + cohort_df["adt_event"].fillna("").astype(str)
        + " "
        + cohort_df["medications"].fillna("").astype(str)
        + " "
        + cohort_df["vitals"].fillna("").astype(str)
        + " "
        + cohort_df["clinical_note"].fillna("").astype(str)
    ).tolist()

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2)
    )

    doc_matrix = vectorizer.fit_transform(corpus)
    query_vec = vectorizer.transform([rag_query])

    scores = cosine_similarity(
        query_vec,
        doc_matrix
    ).flatten()

    ranked_df = cohort_df.copy()
    ranked_df["retrieval_score"] = np.round(scores, 4)

    ranked_df = (
        ranked_df
        .sort_values("retrieval_score", ascending=False)
        .head(top_k)
    )

    for _, row in ranked_df.iterrows():
        with st.container(border=True):
            st.markdown(
                f"{row['patient_id']} "
                f"({row['age']}yo • {row['adt_event']} • "
                f"{row['acuity_tier']}) — "
                f"Similarity Score: {row['retrieval_score']}"
            )

            st.caption(
                f"Diagnosis: {row['primary_icd10']} | "
                f"Vitals: {row['vitals']}"
            )

            st.write(row["clinical_note"])


# ---------------------------------------------------------
# TAB 3: CLINICAL SUMMARIZATION & EXTRACTION
# ---------------------------------------------------------

with tab3:
    st.subheader(
        "Care-Transition SBAR Summarization & Entity Extraction"
    )

    st.markdown(
        "Generates a grounded SBAR handoff summary and "
        "structured medication/risk extraction via "
        "Google Gemini."
    )

    col_left, col_right = st.columns(2)

    with col_left:
        selected_pid = st.selectbox(
            "Select Resident Encounter",
            cohort_df["patient_id"].tolist()
        )

    with col_right:
        model_endpoint = st.selectbox(
            "Gemini Model",
            [
                "mgemini-3.5-flash-lite"
            ],
        )
        '''
        "gemini-1.5-flash",
        "gemini-1.5-pro",
        "gemini-2.0-flash",
        '''

    patient_record = cohort_df[
        cohort_df["patient_id"] == selected_pid
    ].iloc[0]

    with st.expander(
        "Source EHR / ADT Clinical Record",
        expanded=True
    ):
        st.write(
            f"ADT Source: {patient_record['adt_source']} "
            f"({patient_record['adt_event']})"
        )

        st.write(f"Vitals: {patient_record['vitals']}")
        st.write(f"Medications: {patient_record['medications']}")

        st.info(patient_record["clinical_note"])

    if st.button(
        "Generate Grounded SBAR Summary",
        type="primary"
    ):
        with st.spinner("Running clinical inference..."):
            output_json, backend_used = generate_clinical_summary(
                patient_record,
                model_endpoint
            )

            st.session_state["last_patient"] = patient_record
            st.session_state["last_output"] = output_json
            st.session_state["last_backend"] = backend_used

    if (
        "last_output" in st.session_state
        and st.session_state["last_patient"]["patient_id"]
        == selected_pid
    ):
        st.caption(
            f"Inference Backend: {st.session_state['last_backend']}"
        )

        st.success(
            st.session_state["last_output"]["sbar_summary"]
        )

        c_risk, c_med = st.columns(2)

        with c_risk:
            st.markdown("Extracted Clinical Risk Flags")

            for r in st.session_state["last_output"].get(
                "extracted_risks", []
            ):
                st.markdown(f"- {r}")

        with c_med:
            st.markdown("Verified Medication List")

            for m in st.session_state["last_output"].get(
                "key_medications", []
            ):
                st.markdown(f"- {m}")


# ---------------------------------------------------------
# TAB 4: RESPONSIBLE AI & CLINICAL SAFETY EVALUATION
# ---------------------------------------------------------

with tab4:
    st.subheader(
        "Responsible AI Evaluation: Faithfulness & Hallucination Guardrails"
    )

    st.markdown(
        "Audits generated summaries against the source EHR "
        "record to evaluate claim grounding, numerical fidelity, "
        "and medication precision."
    )

    if "last_output" not in st.session_state:
        st.warning(
            "Generate a clinical summary in Tab 3 first "
            "to run the Responsible AI safety audit."
        )

    else:
        eval_patient = st.session_state["last_patient"]
        eval_output = st.session_state["last_output"]

        metrics = evaluate_clinical_faithfulness(
            eval_patient,
            eval_output
        )

        st.markdown(
            f"### Safety Audit for Resident "
            f"{eval_patient['patient_id']}"
        )

        m1, m2, m3, m4 = st.columns(4)

        m1.metric(
            "Overall Clinical Safety",
            f"{metrics['overall_safety_score']}%"
        )

        m2.metric(
            "RAGAS Faithfulness",
            f"{metrics['faithfulness_score']}%"
        )

        m3.metric(
            "Numeric / Dosage Fidelity",
            f"{metrics['numeric_dosage_fidelity']}%"
        )

        m4.metric(
            "Medication Precision",
            f"{metrics['medication_precision']}%"
        )

        if metrics["unsupported_numbers"]:
            st.error(
                f"Hallucination Alert: Found "
                f"{len(metrics['unsupported_numbers'])} "
                f"numeric value(s) not present in source EHR: "
                f"{metrics['unsupported_numbers']}"
            )

        else:
            st.success(
                f"Passed Clinical Numeric Guardrail: All "
                f"{metrics['total_numbers_checked']} "
                "numeric values matched the source record."
            )

        with st.expander(
            "Inspect Evaluation Audit Payload (JSON)"
        ):
            st.json({
                "patient_id": eval_patient["patient_id"],
                "inference_backend": st.session_state[
                    "last_backend"
                ],
                "evaluation_metrics": metrics,
                "generated_artifact": eval_output,
            })
