"""SupplyChainIQ FastAPI backend.

Model assets are loaded from ./artifacts. Set GEMINI_API_KEY and FRONTEND_ORIGINS
as Render environment variables. This initial deployment uses in-process workflow
storage; persistence is a separate hardening step before relying on records.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from threading import RLock
from typing import Any, Optional
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from pydantic import BaseModel, Field

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARTIFACT_DIR = os.path.join(BASE_DIR, "artifacts")

MODEL_PATH = os.path.join(ARTIFACT_DIR, "SupplyChainIQ_Model.joblib")
SCHEMA_PATH = os.path.join(ARTIFACT_DIR, "SupplyChainIQ_Input_Schema.json")
SHAP_BACKGROUND_PATH = os.path.join(ARTIFACT_DIR, "SupplyChainIQ_SHAP_Background.npy")
SHAP_FEATURE_NAMES_PATH = os.path.join(ARTIFACT_DIR, "SupplyChainIQ_SHAP_Feature_Names.json")

required_assets = [MODEL_PATH, SCHEMA_PATH, SHAP_BACKGROUND_PATH, SHAP_FEATURE_NAMES_PATH]
missing_assets = [os.path.basename(p) for p in required_assets if not os.path.isfile(p)]
if missing_assets:
    raise RuntimeError("Missing model assets in artifacts/: " + ", ".join(missing_assets))

model_package = joblib.load(MODEL_PATH)
with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
    input_schema = json.load(f)
model = model_package["model"]
preprocessor = model_package["preprocessor"]
threshold = float(model_package["threshold"])
feature_names = list(model_package["feature_names"])
schema_feature_names = [feature["name"] for feature in input_schema["features"]]
if feature_names != schema_feature_names:
    raise RuntimeError("Model and input schema feature order do not match.")

shap_background = np.load(SHAP_BACKGROUND_PATH)
with open(SHAP_FEATURE_NAMES_PATH, "r", encoding="utf-8") as f:
    shap_feature_names = json.load(f)
backend_feature_names = preprocessor.get_feature_names_out().tolist()
if shap_background.shape != (500, 75):
    raise RuntimeError(f"Unexpected SHAP background shape: {shap_background.shape}")
if len(shap_feature_names) != 75 or shap_feature_names != backend_feature_names:
    raise RuntimeError("SHAP feature names/order do not match the fitted preprocessor.")
shap_masker = shap.maskers.Independent(shap_background, max_samples=500)
shap_explainer = shap.LinearExplainer(model, shap_masker)

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
gemini_client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None

# NOTE: This is temporary in-memory storage. It resets on service restart/redeploy.
# We will replace it with persistent storage before treating this as production-ready.
orchestration_store = {"email_drafts": [], "tasks": [], "management_reports": []}
store_lock = RLock()

app = FastAPI(
    title="SupplyChainIQ API",
    description="AI-powered supply-chain late-delivery risk prediction and decision support.",
    version="2.0.0",
)
origins = [x.strip() for x in os.getenv("FRONTEND_ORIGINS", "*").split(",") if x.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)

class ShipmentInput(BaseModel):
    data: dict[str, Any]
    shipment_id: Optional[str] = Field(default="UNSPECIFIED", max_length=160)

class TaskUpdateInput(BaseModel):
    status: Optional[str] = None
    assigned_to: Optional[str] = Field(default=None, max_length=160)


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_risk_category(probability: float) -> str:
    if probability < 0.40:
        return "Low"
    if probability < 0.60:
        return "Moderate"
    if probability < 0.80:
        return "High"
    return "Critical"


def to_dense(transformed):
    return transformed.toarray() if hasattr(transformed, "toarray") else np.asarray(transformed)


def prepare_features(records: list[dict[str, Any]]):
    input_df = pd.DataFrame(records)
    missing = [c for c in feature_names if c not in input_df.columns]
    extra = [c for c in input_df.columns if c not in feature_names]
    if missing or extra:
        raise HTTPException(status_code=400, detail={"missing_features": missing, "unexpected_features": extra})
    input_df = input_df[feature_names]
    return input_df, to_dense(preprocessor.transform(input_df))


def explain_batch(transformed_input, top_n: int = 5):
    shap_result = shap_explainer(transformed_input)
    results = []
    for row in shap_result.values:
        top_indices = np.argsort(np.abs(row))[::-1][:top_n]
        results.append([
            {
                "feature": shap_feature_names[idx],
                "shap_value": round(float(row[idx]), 5),
                "direction": "Increases model log-odds" if row[idx] > 0 else "Decreases model log-odds",
            }
            for idx in top_indices
        ])
    return results


def generate_risk_recommendations(shipment_id, probability, risk_category, explanations):
    if gemini_client is None:
        raise RuntimeError("Gemini is not configured. Set GEMINI_API_KEY in the hosting environment.")
    context = {
        "shipment_id": shipment_id,
        "predicted_late_delivery_probability": round(float(probability), 4),
        "risk_category": risk_category,
        "model_decision_threshold": threshold,
        "top_shap_factors": explanations,
    }
    prompt = f"""You are the SupplyChainIQ AI decision-support assistant. Provide a risk assessment, explain factors, suggest three practical conditional operational actions, and state limitations.\n\nShipment/model context:\n{json.dumps(context, indent=2)}\n\nRules: Do not alter supplied probability, prediction or risk category. Positive SHAP values increase model-predicted log-odds and negative values decrease them. SHAP is attribution, not causation. Do not invent shipment facts. Separate model findings from suggested actions and flag counterintuitive feature behaviour for analyst review."""
    interaction = gemini_client.interactions.create(model=GEMINI_MODEL, input=prompt)
    return interaction.output_text


def predict_core(shipment: ShipmentInput, include_recommendations: bool = False):
    _, transformed = prepare_features([shipment.data])
    probability = float(model.predict_proba(transformed)[0, 1])
    prediction = int(probability >= threshold)
    risk = get_risk_category(probability)
    explanations = explain_batch(transformed, top_n=5)[0]
    result = {
        "shipment_id": shipment.shipment_id,
        "late_probability": round(probability, 4),
        "prediction": prediction,
        "prediction_label": "Late" if prediction else "On Time",
        "risk_category": risk,
        "risk_threshold": threshold,
        "top_explanations": explanations,
    }
    if include_recommendations:
        try:
            result["recommendations"] = generate_risk_recommendations(shipment.shipment_id or "UNSPECIFIED", probability, risk, explanations)
            result["recommendation_status"] = "generated"
        except Exception as exc:
            result["recommendations"] = None
            result["recommendation_status"] = "unavailable"
            result["recommendation_error"] = f"{type(exc).__name__}: {exc}"
    return result


def orchestrate_shipment(response: dict[str, Any]):
    shipment_id = response.get("shipment_id") or "UNSPECIFIED"
    risk = response.get("risk_category", "Unknown")
    probability = float(response.get("late_probability", 0))
    result = {"shipment_id": shipment_id, "risk_category": risk, "actions_created": [], "duplicate_prevented": False}
    with store_lock:
        if any(x["shipment_id"] == shipment_id for key in orchestration_store for x in orchestration_store[key]):
            result["actions_created"].append("Workflow already exists - duplicate actions prevented")
            result["duplicate_prevented"] = True
            return result
        if risk in ("High", "Critical"):
            priority = risk
            task = {
                "task_id": str(uuid4()), "shipment_id": shipment_id, "priority": priority,
                "status": "Pending", "task": "Urgently review shipment and assess mitigation actions" if risk == "Critical" else "Review shipment delay risk and identify mitigation actions",
                "created_at": utcnow(),
            }
            draft = {
                "draft_id": str(uuid4()), "shipment_id": shipment_id, "priority": priority,
                "approval_status": "Awaiting Approval",
                "subject": ("URGENT - Critical Shipment Risk - " if risk == "Critical" else "Shipment Risk Alert - ") + shipment_id,
                "body": f"Shipment {shipment_id} is {risk} risk with a late-delivery probability of {probability:.1%}. Please review and verify appropriate mitigation.",
                "created_at": utcnow(),
            }
            orchestration_store["tasks"].append(task)
            orchestration_store["email_drafts"].append(draft)
            result["actions_created"].extend(["Task created", "Email draft created"])
            if risk == "Critical":
                orchestration_store["management_reports"].append({
                    "report_id": str(uuid4()), "shipment_id": shipment_id, "risk_category": risk,
                    "late_probability": probability, "status": "Flagged for Management Review", "created_at": utcnow(),
                })
                result["actions_created"].append("Management review flagged")
        else:
            result["actions_created"].append("No operational workflow triggered")
    return result


def management_summary():
    with store_lock:
        tasks = list(orchestration_store["tasks"])
        drafts = list(orchestration_store["email_drafts"])
        flags = list(orchestration_store["management_reports"])
    def count_by(records, key):
        out = {}
        for item in records:
            out[item[key]] = out.get(item[key], 0) + 1
        return out
    return {
        "generated_at": utcnow(),
        "management_flags": {"total": len(flags), "by_risk_category": count_by(flags, "risk_category"), "records": flags},
        "tasks": {"total": len(tasks), "by_status": count_by(tasks, "status"), "by_priority": count_by(tasks, "priority"), "records": tasks},
        "email_drafts": {"total": len(drafts), "by_approval_status": count_by(drafts, "approval_status"), "records": drafts},
    }

@app.get("/")
def root():
    return {"message": "Welcome to SupplyChainIQ API", "status": "running"}

@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": model is not None, "shap_loaded": shap_explainer is not None,
            "gemini_configured": gemini_client is not None, "gemini_model": GEMINI_MODEL if gemini_client else None,
            "threshold": threshold, "feature_count": len(feature_names)}

@app.post("/predict")
def predict_shipment(shipment: ShipmentInput):
    try:
        return predict_core(shipment)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {type(exc).__name__}: {exc}")

@app.post("/predict/batch")
def predict_batch(shipments: list[dict[str, Any]]):
    if not shipments:
        raise HTTPException(status_code=400, detail="Shipment list cannot be empty.")
    if len(shipments) > 500:
        raise HTTPException(status_code=413, detail="Batch size cannot exceed 500 shipments.")
    try:
        _, transformed = prepare_features(shipments)
        probabilities = model.predict_proba(transformed)[:, 1]
        predictions = (probabilities >= threshold).astype(int)
        explanations = explain_batch(transformed, top_n=5)
        results = [{"late_probability": round(float(p), 4), "prediction": int(y),
                    "prediction_label": "Late" if y else "On Time", "risk_category": get_risk_category(float(p)),
                    "top_explanations": explanations[i]} for i, (p, y) in enumerate(zip(probabilities, predictions))]
        return {"total_shipments": len(results), "results": results}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {type(exc).__name__}: {exc}")

@app.post("/recommend")
def recommend_shipment(shipment: ShipmentInput):
    try:
        return predict_core(shipment, include_recommendations=True)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Recommendation request failed: {type(exc).__name__}: {exc}")

@app.post("/orchestrate")
def orchestration_endpoint(shipment: ShipmentInput):
    # Run ML prediction and SHAP without waiting for Gemini.
    prediction_result = predict_core(shipment, include_recommendations=False)

    # Create operational actions independently of Gemini availability.
    orchestration_result = orchestrate_shipment(prediction_result)

    return {
        "recommendation_result": prediction_result,
        "orchestration_result": orchestration_result
    }

@app.get("/orchestration/status")
def orchestration_status():
    with store_lock:
        return {"tasks": len(orchestration_store["tasks"]), "email_drafts": len(orchestration_store["email_drafts"]), "management_flags": len(orchestration_store["management_reports"])}

@app.get("/orchestration/drafts")
def get_email_drafts():
    with store_lock:
        drafts = list(orchestration_store["email_drafts"])
    return {"total": len(drafts), "drafts": drafts}

@app.post("/orchestration/drafts/{draft_id}/approve")
def approve_email_draft(draft_id: str):
    with store_lock:
        draft = next((d for d in orchestration_store["email_drafts"] if d["draft_id"] == draft_id), None)
        if draft is None:
            raise HTTPException(status_code=404, detail="Draft not found")
        if draft["approval_status"] != "Awaiting Approval":
            raise HTTPException(status_code=400, detail=f"Draft cannot be approved. Current status: {draft['approval_status']}")
        draft["approval_status"] = "Approved"
        draft["approved_at"] = utcnow()
        return {"message": "Draft approved. No email has been sent.", "draft_id": draft_id,
                "shipment_id": draft["shipment_id"], "approval_status": draft["approval_status"]}

@app.get("/orchestration/tasks")
def get_orchestration_tasks():
    with store_lock:
        tasks = list(orchestration_store["tasks"])
    return {"total": len(tasks), "tasks": tasks}

@app.put("/orchestration/tasks/{task_id}/update")
def update_orchestration_task(task_id: str, payload: TaskUpdateInput):
    allowed = {"Pending", "In Progress", "Completed"}
    if payload.status is not None and payload.status not in allowed:
        raise HTTPException(status_code=400, detail=f"Invalid status. Allowed values: {sorted(allowed)}")
    with store_lock:
        task = next((t for t in orchestration_store["tasks"] if t["task_id"] == task_id), None)
        if task is None:
            raise HTTPException(status_code=404, detail="Task not found")
        if payload.status is not None:
            task["status"] = payload.status
        if payload.assigned_to is not None:
            task["assigned_to"] = payload.assigned_to
        task["updated_at"] = utcnow()
        return {"message": "Task updated successfully", "task": task}

@app.get("/orchestration/management-summary")
def get_management_summary():
    return management_summary()
