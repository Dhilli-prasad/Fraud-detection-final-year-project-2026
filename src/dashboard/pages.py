"""InsureAI's user-facing multipage research dashboard."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.dashboard import app_services as services
from src.ocr.manual_verification import ManualRegistrationVerification


def _header(title: str, text: str) -> None:
    st.title(title)
    st.caption(text)


def _store():
    return services.claim_store()


def _claim_options() -> list[str]:
    return [item["claim_id"] for item in _store().list()]


def _selected_claim() -> dict[str, Any] | None:
    claims = _store().list()
    if not claims:
        st.info("No local claims are stored yet.")
        return None
    selected = st.selectbox("Claim record", [x["claim_id"] for x in claims], key="claim_selector")
    return _store().get(selected)


def claim_needs_manual_review(claim: dict[str, Any]) -> bool:
    assessment = claim.get("assessment") or {}
    visual = claim.get("visual") or {}
    verification = claim.get("verification") or {}
    visual_status = visual.get("status") or (visual.get("registration_consistency") or {}).get("status")
    return bool(
        assessment.get("review_recommendation") == "manual_review_recommended"
        or visual.get("requires_human_review") is True
        or visual_status in {"model_unavailable", "comparison_inconclusive", "multiple_plates_detected", "manual_review_required"}
        or verification.get("requires_human_review") is True
    )


def overview() -> None:
    _header("Overview", "Local research workspace for structured claim review and evidence handling.")
    if services.public_demo_mode():
        st.warning("Public demo mode is enabled. Claim records, registration values, and image uploads are disabled. Use this hosted app only to inspect service availability and published research documentation.")
        model_available = services.frozen_artifacts_verified() and bool(services.read_metadata().get("feature_schema"))
        st.status("Frozen research model available" if model_available else "Model unavailable", state="complete" if model_available else "error")
        return
    claims = _store().list()
    complete = sum(x["status"] == "assessed" for x in claims)
    pending = sum(x["status"] != "assessed" for x in claims)
    manual = sum(claim_needs_manual_review(item) for item in claims)
    a, b, c, d = st.columns(4)
    a.metric("Locally stored claims", len(claims))
    b.metric("Manual review needed", manual)
    c.metric("Completed assessments", complete)
    d.metric("Pending / draft", pending)
    model_available = services.frozen_artifacts_verified()
    st.status("Frozen research model available" if model_available else "Model unavailable", state="complete" if model_available else "error")
    st.caption(f"InsureAI application {services.read_metadata().get('model_version', 'research build')} · Python runtime")
    st.warning("Research only. A model score is not proof of fraud or legitimacy and cannot automatically reject a claim. Historical benchmark performance is weak and does not establish performance on modern Indian claims.")
    st.markdown("Use the navigation to submit a draft, run the available tabular assessment, inspect image/OCR availability, and review evidence or exports.")


def new_claim() -> None:
    _header("New claim submission", "Save a draft first, then confirm all required structured fields before assessment.")
    if services.public_demo_mode():
        st.info("Claim submission is disabled in public demo mode. No records or uploads are accepted.")
        return
    metadata = services.read_metadata()
    schema = metadata.get("feature_schema")
    if not schema or not services.MODEL.is_file():
        st.warning("Claim submission is unavailable because the frozen model artifact or metadata is missing. No inputs or predictions were created.")
        return
    numeric = set(schema["numeric_features"])
    categorical = set(schema["categorical_features"])
    categories = services.category_values()
    with st.form("claim_submission"):
        claim_id = st.text_input("Unique claim ID", max_chars=100)
        registration = st.text_input("Vehicle registration (manual entry)", help="Stored locally. No vehicle identity or ownership lookup is performed.")
        left, right = st.columns(2)
        before = left.file_uploader("Before-accident vehicle image", type=["jpg", "jpeg", "png", "webp"])
        after = right.file_uploader("After-accident vehicle image", type=["jpg", "jpeg", "png", "webp"])
        st.subheader("Required model fields")
        st.caption("Fields follow the frozen 23-feature schema. Category menus are read from the fitted OneHotEncoder in the frozen artifact; they are historical model categories, not current policy rules. The approved metadata has no numeric ranges, so numeric inputs are integers without invented bounds.")
        values: dict[str, str] = {}
        cols = st.columns(2)
        for i, field in enumerate(schema["input_features"]):
            if field in categorical and categories.get(field):
                choices = [""] + categories[field]
                values[field] = cols[i % 2].selectbox(field, choices, format_func=lambda value: "Select recorded value…" if value == "" else value, key=f"new_{field}")
            else:
                values[field] = cols[i % 2].text_input(field, key=f"new_{field}", placeholder="Integer" if field in numeric else "No fitted category list available")
        save_draft = st.form_submit_button("Save / update draft", type="primary")
    if save_draft:
        claim_id = claim_id.strip()
        if not claim_id:
            st.error("Enter a claim ID to save this draft.")
            return
        existing = _store().get(claim_id)
        image_paths = {"before_image": existing.get("before_image") if existing else None, "after_image": existing.get("after_image") if existing else None}
        try:
            if before:
                image_paths["before_image"] = services.save_private_image(claim_id, "before", before.name, before.getvalue())
            if after:
                image_paths["after_image"] = services.save_private_image(claim_id, "after", after.name, after.getvalue())
            collector = __import__("src.chatbot.claim_information_collector", fromlist=["ClaimInformationCollector"]).ClaimInformationCollector(feature_schema=schema, allowed_values=categories)
            collected = collector.collect({key: value for key, value in values.items() if value.strip()})
            if collected["validation_errors"]:
                st.error("Invalid structured values: " + ", ".join(collected["validation_errors"]))
                return
            _store().save(claim_id, status="draft", registration=registration.strip() or None, features=collected["values"], **image_paths)
            st.success(f"Draft saved. {len(collected['missing_fields'])} required fields remain missing.")
        except (ValueError, OSError) as error:
            st.error(f"Draft was not saved: {error}")


def risk_assessment() -> None:
    _header("Claim risk assessment", "Frozen calibrated XGBoost model. Human review only; no risk tiers.")
    if services.public_demo_mode():
        st.info("Public synthetic demonstration. Only two fixed toy inputs are available; this page accepts no claimant information and stores no records.")
        if not services.frozen_artifacts_verified() or not services.read_metadata().get("feature_schema"):
            st.warning("Frozen prediction artifacts are unavailable or failed integrity verification. No output was produced.")
            return
        scenario = st.selectbox("Synthetic input", ["Synthetic example A", "Synthetic example B"])
        st.caption("Inputs use only schema fields and fitted category values. Numeric placeholders are 0 or 1 because no approved numeric ranges exist. These combinations are not representative claims.")
        if st.button("Run frozen model on synthetic input", type="primary"):
            try:
                values = services.synthetic_demo_inputs(scenario)
                result = services.prediction_service().predict(values)
                if result.get("status") == "ok" and isinstance(result.get("calibrated_probability"), (float, int)):
                    st.metric("Frozen model output for this synthetic input", f"{100 * result['calibrated_probability']:.2f}%")
                    st.caption(f"Research-only recommendation: {result['review_recommendation']}. This synthetic output is not a benchmark and says nothing about real claims.")
                else:
                    st.warning("The frozen service returned no probability for this synthetic input.")
            except Exception as error:
                st.error(f"Frozen prediction unavailable: {type(error).__name__}. No substitute output was produced.")
        return
    claim = _selected_claim()
    if claim is None:
        return
    metadata = services.read_metadata()
    schema = metadata.get("feature_schema")
    if not schema or not services.MODEL.is_file():
        st.warning("Tabular assessment is unavailable because the frozen model artifact or metadata is missing. No prediction was produced.")
        return
    collected = __import__("src.chatbot.claim_information_collector", fromlist=["ClaimInformationCollector"]).ClaimInformationCollector(feature_schema=schema, allowed_values=services.category_values()).collect(claim["features"])
    st.write(f"Required inputs: **{len(schema['input_features']) - len(collected['missing_fields'])}/{len(schema['input_features'])}** complete")
    if collected["missing_fields"]:
        st.warning("Missing required fields: " + ", ".join(collected["missing_fields"]))
    threshold = metadata.get("selected_threshold")
    st.caption(f"Frozen review threshold: {threshold:.16f} · Model: {metadata.get('model_version')} · sigmoid calibrated · research only" if isinstance(threshold, (float, int)) else "Frozen threshold metadata unavailable; assessment is disabled.")
    if st.button("Confirm inputs and assess", type="primary", disabled=bool(collected["missing_fields"])):
        try:
            prediction = services.prediction_service().predict(collected["values"])
            claim["assessment"] = prediction
            claim["status"] = "assessed" if prediction["status"] == "ok" else "pending"
            _store().save(claim["claim_id"], status=claim["status"], registration=claim["registration"], features=claim["features"], before_image=claim["before_image"], after_image=claim["after_image"], assessment=prediction)
            st.session_state["last_assessment_claim"] = claim["claim_id"]
        except Exception as error:
            st.error(f"Prediction service unavailable: {type(error).__name__}. No prediction was produced.")
    result = _store().get(claim["claim_id"]).get("assessment")
    if result:
        if result.get("status") == "ok" and result.get("calibrated_probability") is not None:
            st.metric("Calibrated class-1 probability", f"{100 * result['calibrated_probability']:.2f}%")
            label = "Flagged for research review" if result["review_recommendation"] == "manual_review_recommended" else "Not flagged by research threshold"
            st.info(label)
        else:
            st.warning("Insufficient information; no probability was produced.")
        st.json(result)
    st.warning("Neither a flagged nor unflagged result establishes fraud or claim legitimacy. Never use this research result to automatically reject a claim.")


def damage_analysis() -> None:
    _header("Vehicle damage analysis", "Visual findings remain separate from tabular probabilities.")
    if services.public_demo_mode():
        st.info("Image uploads and visual assessments are disabled in public demo mode.")
        return
    claim = _selected_claim()
    if claim is None:
        return
    col1, col2 = st.columns(2)
    before = col1.file_uploader("Before image", type=["jpg", "jpeg", "png", "webp"], key="damage_before")
    after = col2.file_uploader("After image", type=["jpg", "jpeg", "png", "webp"], key="damage_after")
    if before:
        col1.image(before, caption="Before image", width="stretch", alt="Uploaded before-accident vehicle evidence")
    if after:
        col2.image(after, caption="After image", width="stretch", alt="Uploaded after-accident vehicle evidence")
    if before and after and st.button("Compare available visual evidence", type="primary"):
        try:
            result = services.visual_service().assess(claim["claim_id"], before.getvalue(), after.getvalue(), before_filename=before.name, after_filename=after.name, entered_registration=claim.get("registration"))
            _store().save(claim["claim_id"], status=claim["status"], registration=claim["registration"], features=claim["features"], before_image=claim["before_image"], after_image=claim["after_image"], visual=result)
            st.json(result)
        except Exception as error:
            st.error(f"Visual analysis unavailable: {type(error).__name__}.")
    else:
        st.info("No trained damage-specific weights are available. The existing comparator will return model_unavailable; it will not draw synthetic boxes or estimate costs.")
    st.caption("Image quality, alignment, and detections are research observations. They do not establish vehicle identity, damage timing, causation, or fraud. Severity/cost are not supported.")


def registration_verification() -> None:
    _header("Registration verification", "Plate localization is unavailable. Upload a manually cropped plate to run local CPU OCR; every result requires reviewer confirmation.")
    if services.public_demo_mode():
        st.info("Registration values, plate crops, and OCR are disabled in public demo mode.")
        return
    claim = _selected_claim()
    if claim is None:
        return
    if claim.get("before_image"):
        st.image(claim["before_image"], caption="Saved before image", width=360, alt="Saved before-accident vehicle evidence")
    if claim.get("after_image"):
        st.image(claim["after_image"], caption="Saved after image", width=360, alt="Saved after-accident vehicle evidence")
    entered = st.text_input("Registration entered by reviewer", value=claim.get("registration") or "", key="registration_text")
    before, after = st.columns(2)
    b_crop = before.file_uploader("Optional before-image manual plate crop", type=["jpg", "jpeg", "png", "webp"])
    a_crop = after.file_uploader("Optional after-image manual plate crop", type=["jpg", "jpeg", "png", "webp"])
    corrected = st.text_input("Manual correction / confirmed candidate", value=entered, key="registration_corrected")
    if b_crop:
        before.image(b_crop, caption="Uploaded before-image manual crop", width="stretch", alt="Manual crop of a registration plate from the before image")
    if a_crop:
        after.image(a_crop, caption="Uploaded after-image manual crop", width="stretch", alt="Manual crop of a registration plate from the after image")
    if st.button("Run local registration reader", disabled=not (claim.get("before_image") or claim.get("after_image") or b_crop or a_crop)):
        try:
            reader_service = services.visual_service().registration_service
            result = reader_service.assess(
                claim["claim_id"], entered or None,
                claim.get("before_image"), claim.get("after_image"),
                before_manual_crop=b_crop.getvalue() if b_crop else None,
                after_manual_crop=a_crop.getvalue() if a_crop else None,
            )
            visual = dict(claim.get("visual") or {})
            visual["registration_consistency"] = result
            _store().save(claim["claim_id"], status=claim["status"], registration=entered or None, features=claim["features"], before_image=claim["before_image"], after_image=claim["after_image"], visual=visual)
            st.json(result)
        except Exception as error:
            st.error(f"Registration reader unavailable: {type(error).__name__}.")
    if st.button("Record manual verification", type="primary"):
        try:
            result = ManualRegistrationVerification.verify(entered_text=entered, corrected_text=corrected or None, verification_source="manual reviewer confirmation")
            _store().save(claim["claim_id"], status=claim["status"], registration=entered, features=claim["features"], before_image=claim["before_image"], after_image=claim["after_image"], verification=result)
            st.success("Manually recorded. Format checks are syntax only and do not validate ownership or authenticity.")
            st.json(result)
        except ValueError as error:
            st.error(str(error))
    if b_crop or a_crop:
        st.info("A manual crop is passed only to the existing local OCR wrapper after the explicit reader action. Low-confidence text must be corrected and confirmed by a reviewer; no result establishes ownership or authenticity.")
    st.caption("A mismatch or unsupported format is not evidence of fraud. Human confirmation is required.")


def explainability() -> None:
    _header("Explainable AI", "Calibrated probability contributions use the validated Step 9 PermutationExplainer method.")
    if services.public_demo_mode():
        st.info("Claim specific explanations are disabled in public demo mode. The SHAP service status is shown under Settings.")
        return
    claim = _selected_claim()
    if claim is None:
        return
    result = claim.get("explanation")
    if st.button("Generate / refresh calibrated SHAP explanation", type="primary"):
        try:
            prediction = claim.get("assessment") or services.prediction_service().predict(claim["features"])
            if prediction.get("status") != "ok":
                st.warning("Complete the required fields before generating a local explanation.")
                return
            with st.spinner("Building the lazy calibrated explainer from the recorded 1994 training background…"):
                result = services.explanation_service().explain(claim["features"])
            _store().save(claim["claim_id"], status=claim["status"], registration=claim["registration"], features=claim["features"], before_image=claim["before_image"], after_image=claim["after_image"], explanation=result)
        except Exception as error:
            st.error(f"Validated SHAP explanation unavailable: {type(error).__name__}. No contributions were displayed.")
    if result:
        if result.get("status") != "ok" or not result.get("explanation_valid"):
            st.warning("No validated local SHAP contribution is available.")
        else:
            st.metric("Actual calibrated probability", f"{100 * result['calibrated_probability']:.2f}%")
            st.metric("SHAP baseline probability", f"{100 * result['base_value']:.2f}%")
            items = result["feature_contributions"]
            frame = pd.DataFrame(items).sort_values("contribution", key=lambda x: x.abs(), ascending=True).tail(12)
            try:
                import matplotlib.pyplot as plt
                import numpy as np
                import shap

                waterfall = shap.Explanation(
                    values=np.asarray([item["contribution"] for item in items], dtype=float),
                    base_values=float(result["base_value"]),
                    data=np.asarray([item["feature_value"] for item in items], dtype=object),
                    feature_names=[item["feature"] for item in items],
                )
                figure = plt.figure(figsize=(10, 6))
                shap.plots.waterfall(waterfall, max_display=12, show=False)
                st.pyplot(figure, clear_figure=True)
                plt.close(figure)
            except Exception:
                st.bar_chart(frame.set_index("feature")["contribution"], horizontal=True)
            st.caption("The local waterfall shows actual calibrated-probability contributions relative to the SHAP baseline. Contributions describe model behavior and are not causal evidence.")
            with st.expander("Validated explanation details"):
                st.json(result)
    importance_path = services.ROOT / "reports/explainability/global_feature_importance.csv"
    if importance_path.is_file():
        importance = pd.read_csv(importance_path)
        st.subheader("Saved Step 9 global development importance")
        st.dataframe(importance.head(15), hide_index=True)
    st.info("TreeSHAP raw-margin results remain diagnostic only and are not shown as calibrated probability explanations.")


def assistant() -> None:
    _header("AI insurance assistant", "Existing deterministic chatbot services; English/Telugu routing, source-grounded insurance answers only when evaluated sources exist.")
    if services.public_demo_mode():
        st.info("Interactive assistant inputs are disabled in public demo mode.")
        return
    if not services.read_metadata().get("feature_schema"):
        st.info("Assistant is unavailable because frozen model metadata and its input schema are missing.")
        return
    language = st.selectbox("Preferred response language", ["Automatic", "English", "Telugu"], key="chat_language")
    claim_options = ["No claim selected"] + _claim_options()
    claim_choice = st.selectbox("Optional local claim context", claim_options)
    claim_id = None if claim_choice == "No claim selected" else claim_choice
    session = st.session_state.setdefault("chat_session_id", uuid.uuid4().hex)
    for message in st.session_state.setdefault("chat_messages", []):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    prompt = st.chat_input("Ask about this claim, the research model, or insurance information")
    if prompt:
        preferred = None if language == "Automatic" else ("te" if language == "Telugu" else "en")
        record = _store().get(claim_id) if claim_id else None
        response = services.chatbot_service().ask(prompt, session_id=session, claim_id=claim_id, language_preference=preferred, claim_information=(record or {}).get("features", {}), confirmed_claim_information=False, before_image=(record or {}).get("before_image"), after_image=(record or {}).get("after_image"))
        st.session_state["chat_messages"].extend([{"role": "user", "content": prompt}, {"role": "assistant", "content": response["answer"]}])
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            st.markdown(response["answer"])
            if response.get("source_references"):
                st.caption("Sources: " + "; ".join(str(item.get("title", item.get("source_id"))) for item in response["source_references"]))
            st.caption(f"Response mode: {response.get('response_mode', 'deterministic')} · status: {response.get('status')}")
    st.warning("Gemini calls are disabled. No private claimant data is sent externally. Insurance RAG answers remain disabled until source reuse permission and manually labeled retrieval evaluation are verified. The assistant is not a claims decision service.")


def claim_history() -> None:
    _header("Claim history", "Local SQLite records only. This prototype has no authentication or production-grade access control.")
    if services.public_demo_mode():
        st.info("Claim storage and history are disabled in public demo mode.")
        return
    left, right = st.columns([2, 1])
    query = left.text_input("Search by claim ID or registration")
    state = right.selectbox("Filter status", ["all", "draft", "pending", "assessed"])
    claims = _store().list(query=query, status=state)
    st.metric("Matching records", len(claims))
    for item in claims:
        with st.expander(f"{item['claim_id']} · {item['status']} · updated {datetime.fromtimestamp(item['updated_at'], timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}"):
            st.write(f"Registration: {item.get('registration') or 'not entered'}")
            st.write(f"Structured fields: {len(item['features'])}/23")
            if item.get("assessment"):
                st.write("Assessment: " + str(item["assessment"].get("review_recommendation", item["assessment"].get("status"))))
            st.download_button("Download assessment report (Markdown)", report_markdown(item), file_name=f"claim-{item['claim_id']}-report.md", mime="text/markdown", key=f"report_{item['claim_id']}")
            st.download_button("Export claim record (JSON)", json.dumps(_safe_export(item), ensure_ascii=False, indent=2), file_name=f"claim-{item['claim_id']}.json", mime="application/json", key=f"json_{item['claim_id']}")
            if st.checkbox("Confirm claim deletion", key=f"confirm_delete_{item['claim_id']}") and st.button("Delete this claim and local evidence", key=f"delete_{item['claim_id']}"):
                services.delete_claim_images(item)
                services.chatbot_service().conversation_manager.delete_claim(item["claim_id"])
                _store().delete(item["claim_id"])
                st.rerun()
    if not claims:
        st.info("No matching claims. The database is empty or the filters matched no records.")


def _safe_export(claim: dict[str, Any]) -> dict[str, Any]:
    result = {key: value for key, value in claim.items() if key not in {"before_image", "after_image"}}
    reg = result.get("registration")
    if reg:
        result["registration"] = "•" * max(0, len(reg) - 4) + reg[-4:]
    result["features"] = {"provided_field_count": len(claim.get("features", {})), "values": "omitted for privacy"}
    return _sanitize_private(result)


def _sanitize_private(value: Any, key: str = "") -> Any:
    lowered = key.casefold()
    if any(token in lowered for token in ("image_path", "image_reference", "evidence_reference", "image_fingerprint", "image_sha", "raw_text")):
        return "[omitted]"
    if lowered == "feature_value":
        return "[omitted]"
    if isinstance(value, dict):
        cleaned = {}
        for child_key, child in value.items():
            if any(token in child_key.casefold() for token in ("annotated_image_reference", "evidence_references", "image_fingerprint_sha256")):
                continue
            cleaned[child_key] = _sanitize_private(child, child_key)
        return cleaned
    if isinstance(value, list):
        return [_sanitize_private(item, key) for item in value]
    if any(token in lowered for token in ("registration", "raw_text")) and isinstance(value, str):
        return "•" * max(0, len(value) - 4) + value[-4:]
    return value


def report_markdown(claim: dict[str, Any]) -> str:
    assessment = claim.get("assessment") or {"status": "not assessed"}
    registration = claim.get("registration") or "not provided"
    if registration != "not provided":
        registration = "•" * max(0, len(registration) - 4) + registration[-4:]
    return "\n".join([
        "# InsureAI claim assessment report", "", f"- Claim ID: `{claim['claim_id']}`",
        f"- Assessment timestamp (UTC): {datetime.fromtimestamp(claim['updated_at'], timezone.utc).isoformat()}",
        f"- Input completeness: {len(claim['features'])}/23 required fields", f"- Registration (masked): {registration}",
        f"- Model: {services.read_metadata().get('model_version')}", f"- Threshold: {services.read_metadata().get('selected_threshold')}",
        f"- Prediction status: {assessment.get('status')}", f"- Calibrated class-1 probability: {assessment.get('calibrated_probability')}",
        f"- Review recommendation: {assessment.get('review_recommendation')}", "", "## SHAP explanation", "",
        json.dumps(_sanitize_private(claim.get("explanation") or {"status": "not generated"}), ensure_ascii=False, indent=2), "", "## Visual observations", "",
        json.dumps(_sanitize_private(claim.get("visual") or {"status": "not assessed"}), ensure_ascii=False, indent=2), "", "## Registration verification", "",
        json.dumps(_sanitize_private(claim.get("verification") or {"status": "not manually verified"}), ensure_ascii=False, indent=2), "",
        "## Limitations", "", "Research only; no decision establishes fraud or legitimacy. Visual evidence is separate from the tabular probability. No automated rejection, risk tiers, repair cost, or causal conclusion is supported.", "",
    ])


def research_performance() -> None:
    _header("Model performance and research methodology", "Saved development-evaluation results only; no final-test data are accessed by this page.")
    metadata = services.read_metadata()
    if not metadata:
        st.info("Saved model metadata and development metrics are unavailable.")
        return
    metrics = metadata.get("development_evaluation_metrics", {})
    threshold_metrics = metrics.get("threshold_metrics", {})
    keys = [("Precision", threshold_metrics.get("precision")), ("Recall", threshold_metrics.get("recall")), ("Flagged workload", (threshold_metrics.get("claims_flagged_percent") or 0) / 100), ("ROC AUC", metrics.get("roc_auc")), ("Average precision", metrics.get("average_precision"))]
    cols = st.columns(len(keys))
    for col, (label, value) in zip(cols, keys):
        col.metric(label, f"{100*value:.2f}%" if value is not None and label in {"Precision", "Recall", "Flagged workload"} else (f"{value:.4f}" if value is not None else "Unavailable"))
    st.caption("Development-evaluation subset · selected model XGBoost + sigmoid · frozen threshold 0.0413937886823599. Precision ≈ 7.04%, recall ≈ 90.11%, review workload ≈ 74.73%.")
    sections = [("Baseline model comparison", "reports/baseline_models/BASELINE_MODEL_REPORT.md"), ("Class imbalance experiments", "reports/imbalance_experiments/IMBALANCE_EXPERIMENT_REPORT.md"), ("Calibration and threshold selection", "reports/calibration/STEP_07_08_SUMMARY.md"), ("SHAP methodology", "reports/explainability/SHAP_METHODOLOGY.md")]
    for title, path in sections:
        target = services.ROOT / path
        if target.is_file():
            with st.expander(title):
                st.markdown(target.read_text(encoding="utf-8")[:18000])
    plots = services.ROOT / "reports/explainability/plots"
    for filename, caption in [("global_shap_beeswarm.png", "Saved Step 9 global SHAP beeswarm for development data"), ("mean_absolute_shap_importance.png", "Saved Step 9 mean absolute SHAP importance")]:
        image = plots / filename
        if image.is_file():
            st.image(str(image), caption=caption, width="stretch", alt=caption)
    st.warning("The development subset is not an independent external evaluation: 1995 validation data informed model selection. Discrimination is limited and false positives are high. Do not generalize these metrics to modern Indian claims or the sealed 1996 test set.")


def settings_status() -> None:
    _header("Settings and system status", "Availability checks avoid loading all ML models into memory.")
    status = services.service_status()
    frame = pd.DataFrame([{"Service": name, "Available": "Yes" if item["available"] else "No", "Detail": item["detail"]} for name, item in status.items()])
    st.dataframe(frame, hide_index=True, width="stretch")
    if services.public_demo_mode():
        st.info("Public demo mode is enabled; database access and retention controls are disabled.")
        return
    st.subheader("Local data retention")
    days = st.number_input("Claim retention days", min_value=1, max_value=3650, value=services.claim_store().retention_days)
    if st.button("Apply retention setting for this app session"):
        services.claim_store().retention_days = int(days)
        st.success("Retention setting applied for this application session.")
    st.caption("For persistence across restarts, set INSUREAI_CLAIM_RETENTION_DAYS in the local environment. Claim data and images are private and unencrypted on this workstation; restrict operating-system access and delete data when no longer needed.")
    if st.button("Purge expired claim records using current retention setting"):
        cutoff = datetime.now(timezone.utc).timestamp() - services.claim_store().retention_days * 86400
        expired = [item for item in services.claim_store().list() if item["updated_at"] < cutoff]
        try:
            for item in expired:
                services.delete_claim_images(item)
            removed = services.claim_store().purge_expired()
            st.success(f"Removed {removed} expired claim record(s) and their in-scope local evidence files.")
        except (OSError, ValueError) as error:
            st.error(f"Retention cleanup stopped: {error}")
    st.subheader("Application configuration")
    import os
    st.code(f"GEMINI_API_ENABLED={os.getenv('GEMINI_API_ENABLED', 'false')}\nGEMINI_PAID_CALLS_APPROVED={os.getenv('GEMINI_PAID_CALLS_APPROVED', 'false')}\nGEMINI_MODEL={os.getenv('GEMINI_MODEL', 'gemini-4-neon')}\nINSUREAI_CLAIM_RETENTION_DAYS={int(days)}", language="text")
    st.info("Gemini key presence is never displayed. The two-call gate values above do not verify account or region model access. The Streamlit local prototype has no authentication or encrypted storage.")


PAGES = [
    ("Overview", "🏠", overview),
    ("New claim submission", "➕", new_claim),
    ("Claim risk assessment", "📊", risk_assessment),
    ("Vehicle damage analysis", "🛠️", damage_analysis),
    ("Registration verification", "🔎", registration_verification),
    ("Explainable AI", "🧭", explainability),
    ("AI insurance assistant", "💬", assistant),
    ("Claim history", "📁", claim_history),
    ("Model performance and methodology", "📈", research_performance),
    ("Settings and system status", "⚙️", settings_status),
]

