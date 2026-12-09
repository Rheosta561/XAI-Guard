"""Streamlit research dashboard for the XAI-Guard monorepo."""

from __future__ import annotations

import hashlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from exports import build_session_archive, render_overlay

st.set_page_config(page_title="XAI-Guard | Research Studio", page_icon="🔬", layout="wide")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
RESULTS = ROOT / "results"
COMPARATIVE_DIR = RESULTS / "explainable_ai" / "comparative_analysis"
COMPARATIVE_REPORT = COMPARATIVE_DIR / "comparative_report.json"
PAGES = ["Overview", "Classification", "Explainability Studio", "Research Analytics", "Report Export"]
METHODS = ["Grad-CAM", "LIME", "SHAP"]

st.markdown(
    """<style>
    .block-container {max-width: 1320px; padding-top: 1.6rem;}
    [data-testid="stMetric"] {border: 1px solid #dbe4ee; border-radius: 10px; padding: 12px;}
    .eyebrow {color:#46738b; font-size:.76rem; letter-spacing:.14em; font-weight:700;}
    </style>""",
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_json(path_string: str, modified: float) -> dict:
    del modified
    with open(path_string, encoding="utf-8") as handle:
        return json.load(handle)


def report_at(path: Path) -> dict | None:
    if not path.is_file():
        return None
    return load_json(str(path), path.stat().st_mtime)


@st.cache_resource
def get_backend():
    from backend import Backend

    return Backend()


def live_backend():
    try:
        return get_backend()
    except Exception as exc:
        st.error(f"Live inference is unavailable: {exc}")
        st.info("Check the existing checkpoint and run this app from the XAI-Guard uv environment.")
        st.stop()


def show_artifact(path: Path, caption: str | None = None) -> None:
    if path.is_file():
        st.image(str(path), width="stretch", caption=caption)
    else:
        st.caption(f"Artifact not found: {path.relative_to(ROOT)}")


def clear_live_session() -> None:
    for key in ("prediction", "rgb", "explanations", "segments", "target", "device", "inference_ms"):
        st.session_state.pop(key, None)


with st.sidebar:
    st.markdown("### XAI-Guard")
    st.caption("Research Studio")
    page = st.radio("Navigate", PAGES)
    st.divider()
    st.caption("ResNet50-SupCon · FP32 · 4-rotation TTA · threshold 0.75")
    st.warning("Research prototype only. Not a diagnostic tool.")

st.markdown('<div class="eyebrow">XAI-GUARD / LEUKEMIA EXPLAINABILITY</div>', unsafe_allow_html=True)
st.title(page)

comparative = report_at(COMPARATIVE_REPORT)
final_report = report_at(RESULTS / "resnet50_v2" / "fp32_evaluation" / "evaluation_report.json")
validation_report = report_at(RESULTS / "resnet50_v2" / "report.json")

if page == "Overview":
    st.write("A research dashboard for reproducible blood-cell classification and explainability experiments.")
    val_accuracy = (validation_report or {}).get("validation_metrics", {}).get("accuracy")
    test_metrics = (final_report or {}).get("evaluation_metrics", {})
    cols = st.columns(4)
    cols[0].metric("Validation accuracy", f"{val_accuracy:.2%}" if val_accuracy is not None else "Unavailable")
    cols[1].metric("FP32 test accuracy", f"{test_metrics['accuracy']:.2%}" if "accuracy" in test_metrics else "Unavailable")
    cols[2].metric("XAI methods", "3")
    cols[3].metric("Research samples", str((comparative or {}).get("research_samples", "Unavailable")))
    st.caption("Saved research metrics are historical evaluation results. Live predictions below are separate and are not calibrated clinical confidence.")
    st.subheader("Research design")
    st.write("Dataset: cleaned C-NMC 2019 (10,103 images, 72 subjects; subject-disjoint splits). Final frozen classifier: ResNet50-SupCon, checkpoint `best_f1.pth`.")
    st.markdown(
        "ResNet50-SupCon · aspect-ratio-preserving 224×224 preprocessing · ImageNet normalization · "
        "FP32 four-rotation TTA · HEM = 0 / ALL = 1 · decision threshold P(ALL) ≥ 0.75."
    )
    if comparative:
        st.subheader("Final comparative results")
        st.dataframe(pd.DataFrame(comparative.get("final_comparison", [])).set_index("method"), width="stretch")
        show_artifact(COMPARATIVE_DIR / "final_research_comparison.png")
        with st.expander("Key research findings"):
            for finding in comparative.get("key_research_findings", []):
                st.write(f"• {finding}")
        with st.expander("Research limitations"):
            for limitation in comparative.get("limitations", []):
                st.write(f"• {limitation}")
    st.info("Use Classification for a live upload, Explainability Studio for on-demand attributions, or Research Analytics for saved evaluations.")

elif page == "Classification":
    st.write("Upload one isolated blood-cell image. Whole-slide images are not supported.")
    uploaded = st.file_uploader("Blood-cell image", type=["png", "jpg", "jpeg", "bmp", "webp"], key="image_upload")
    if uploaded:
        raw = uploaded.getvalue()
        image_key = hashlib.sha256(raw).hexdigest()
        if st.session_state.get("image_key") != image_key:
            clear_live_session()
            st.session_state.image_key = image_key
        try:
            with Image.open(io.BytesIO(raw)) as image:
                if image.width * image.height > 25_000_000:
                    raise ValueError("Image exceeds the 25 million pixel limit.")
                st.image(image.convert("RGB"), width=300, caption="Uploaded source image")
        except Exception as exc:
            st.error(f"Could not read image: {exc}")
            st.stop()
        if st.button("Run classification", type="primary"):
            backend = live_backend()
            try:
                with st.spinner("Running canonical FP32 inference with four-rotation TTA…"):
                    started = time.perf_counter()
                    rgb = backend.prepare(raw)
                    if not np.any(rgb):
                        raise ValueError("Completely black images are not supported.")
                    probabilities = backend.predict(rgb)[0]
                    backend.sync()
                    elapsed_ms = (time.perf_counter() - started) * 1000
                    target = int(probabilities[1] >= backend.threshold)
                    st.session_state.update(
                        rgb=rgb, prediction=probabilities, target=target,
                        device=str(backend.device), inference_ms=elapsed_ms,
                        explanations={}, segments=None,
                    )
            except Exception as exc:
                st.error(f"Inference failed: {exc}")
        if "prediction" in st.session_state:
            probabilities = st.session_state.prediction
            target = st.session_state.target
            cols = st.columns(4)
            cols[0].metric("Predicted class", "ALL" if target else "HEM")
            cols[1].metric("P(ALL)", f"{probabilities[1]:.2%}")
            cols[2].metric("P(HEM)", f"{probabilities[0]:.2%}")
            cols[3].metric("Inference time", f"{st.session_state.inference_ms:.1f} ms")
            st.image(st.session_state.rgb, width=260, caption="Canonical padded 224 × 224 model input")
            st.caption(f"Device: {st.session_state.device}. Class order is HEM, ALL. Decision uses P(ALL) ≥ 0.75.")
            st.info("These are model outputs for research demonstration. They are not clinically validated probabilities.")
    else:
        if "image_key" in st.session_state:
            clear_live_session()
            st.session_state.pop("image_key", None)
        st.caption("No uploaded image is stored by the dashboard; session data is held in memory.")

elif page == "Explainability Studio":
    if "prediction" not in st.session_state:
        st.info("Upload an image and run Classification first.")
        st.stop()
    rgb, target = st.session_state.rgb, st.session_state.target
    st.image(rgb, width=224, caption=f"Fixed attribution target: {'ALL' if target else 'HEM'}")
    selected = st.multiselect("Methods to generate", METHODS, default=["Grad-CAM"])
    st.caption("LIME and Kernel SHAP use 50 requested SLIC superpixels, a black RGB baseline, seed 42 and 1,000 samples.")
    if st.button("Generate selected explanations", type="primary", disabled=not selected):
        backend = live_backend()
        try:
            if any(method in selected for method in ("LIME", "SHAP")) and st.session_state.segments is None:
                with st.spinner("Computing shared SLIC segmentation…"):
                    st.session_state.segments = backend.segment(rgb)
            for method in selected:
                with st.spinner(f"Generating {method}…"):
                    attribution, metadata = backend.explain(
                        method, rgb, target, st.session_state.segments,
                        budget=1000, seed=42,
                    )
                    st.session_state.explanations[method] = (attribution, metadata)
        except Exception as exc:
            st.error(f"Explanation failed: {exc}")
    signed = st.toggle("Display signed LIME / SHAP contributions", value=False)
    cols = st.columns(3)
    for col, method in zip(cols, METHODS):
        with col:
            st.subheader(method)
            if method not in st.session_state.explanations:
                st.caption("Not generated")
                continue
            attribution, metadata = st.session_state.explanations[method]
            use_signed = signed and method in ("LIME", "SHAP")
            st.image(render_overlay(rgb, attribution, signed=use_signed), width="stretch")
            st.metric("Generation time", f"{metadata['runtime_seconds']:.2f} s")
            if metadata.get("foreground_ratio") is not None:
                st.caption(f"Positive foreground mass: {metadata['foreground_ratio']:.1%} (non-black pixel proxy)")
            if metadata.get("surrogate_r2") is not None:
                st.metric("LIME local surrogate R²", f"{metadata['surrogate_r2']:.3f}")
                if metadata.get("surrogate_out_of_range"):
                    st.warning("Raw LIME surrogate probability is outside [0, 1]; it is reported without clipping.")
            if metadata.get("base_value") is not None:
                st.write(f"SHAP base value: {metadata['base_value']:.5f}")
                st.write(f"Reconstructed target probability: {metadata['reconstructed_probability']:.5f}")
                st.write(f"Additivity error: {metadata['additivity_error']:.2e}")
            if metadata.get("degenerate"):
                st.warning("This method returned no positive attribution mass.")
    st.caption("Signed maps use a zero-centered diverging scale. Maps are normalized only for display; raw attribution arrays remain available in session exports.")

elif page == "Research Analytics":
    if not comparative:
        st.error(f"Comparative report not found: {COMPARATIVE_REPORT.relative_to(ROOT)}")
        st.stop()
    tabs = st.tabs(["Classification", "Faithfulness", "Stability", "Localization", "Agreement", "Limitations"])
    with tabs[0]:
        st.subheader("Saved FP32 test evaluation")
        if final_report:
            metrics = final_report.get("evaluation_metrics", {})
            cols = st.columns(4)
            for col, name in zip(cols, ("accuracy", "balanced_accuracy", "f1", "roc_auc")):
                if name in metrics:
                    col.metric(name.replace("_", " ").title(), f"{metrics[name]:.2%}")
            st.write("Confusion matrix counts")
            st.dataframe(pd.DataFrame([final_report.get("confusion_matrix", {})]), width="stretch")
        show_artifact(RESULTS / "resnet50_v2" / "fp32_evaluation" / "confusion_matrix.png", "FP32 test confusion matrix")
        show_artifact(RESULTS / "resnet50_v2" / "fp32_evaluation" / "roc_curve.png", "FP32 test ROC curve")
    final_rows = comparative.get("final_comparison", [])
    table = pd.DataFrame(final_rows).set_index("method") if final_rows else pd.DataFrame()
    with tabs[1]:
        if not table.empty:
            columns = [c for c in ("deletion_auc", "insertion_auc", "faithfulness_gap", "deletion_gain_over_random", "insertion_gain_over_random") if c in table]
            st.dataframe(table[columns].round(4), width="stretch")
        show_artifact(COMPARATIVE_DIR / "faithfulness_stability_tradeoff.png")
    with tabs[2]:
        if not table.empty:
            columns = [c for c in table if "stability" in c or "spearman" in c or "top_k_iou" in c or "noise_" in c or "seed_" in c]
            st.dataframe(table[columns].round(4), width="stretch")
        robustness = comparative.get("classifier_robustness", [])
        if robustness:
            st.dataframe(pd.DataFrame(robustness), width="stretch")
        st.warning("Noise stability is conditional on unchanged predictions; see the saved report for the eligible sample count.")
        show_artifact(COMPARATIVE_DIR / "rotation_adjusted_stability.png")
    with tabs[3]:
        if not table.empty:
            columns = [c for c in ("foreground_ratio", "background_ratio", "foreground_enrichment", "peak_foreground_hit") if c in table]
            st.dataframe(table[columns].round(4), width="stretch")
        show_artifact(COMPARATIVE_DIR / "localization_comparison.png")
        show_artifact(COMPARATIVE_DIR / "visualizations" / "localization_7936.png")
        st.caption("Foreground uses a non-black pixel proxy, not expert annotations.")
    with tabs[4]:
        agreement = comparative.get("cross_method_agreement", [])
        if agreement:
            st.dataframe(pd.DataFrame(agreement), width="stretch")
        show_artifact(COMPARATIVE_DIR / "agreement_heatmaps.png")
        show_artifact(COMPARATIVE_DIR / "final_research_comparison.png")
        st.caption("Top-k cutoff ties can produce unequal selected areas across methods.")
    with tabs[5]:
        for limitation in comparative.get("limitations", []):
            st.write(f"• {limitation}")
    st.caption("Analytics are loaded from the repository's canonical JSON, CSV, and PNG results. The dashboard does not rerun research experiments.")

else:
    st.write("Download the canonical research results or a ZIP containing the current live session.")
    if comparative:
        st.download_button("Download comparative report (JSON)", json.dumps(comparative, indent=2), "comparative_report.json", "application/json")
    master_csv = COMPARATIVE_DIR / "final_comparison.csv"
    if master_csv.is_file():
        st.download_button("Download final comparison (CSV)", master_csv.read_bytes(), "final_comparison.csv", "text/csv")
    if "prediction" not in st.session_state:
        st.info("Run Classification to enable a live session export.")
    else:
        archive = build_session_archive(
            rgb=st.session_state.rgb,
            probabilities=st.session_state.prediction,
            target=st.session_state.target,
            device=st.session_state.device,
            inference_ms=st.session_state.inference_ms,
            explanations=st.session_state.explanations,
            segments=st.session_state.segments,
        )
        st.download_button("Download live session report (ZIP)", archive, "xai_guard_session.zip", "application/zip")
