# SupplyChainIQ Backend

FastAPI backend for shipment late-delivery risk prediction, SHAP explanations, Gemini recommendations, and prototype workflow orchestration.

## Required model assets

Place these four files in `artifacts/` before running or deploying:

- `artifacts/SupplyChainIQ_Model.joblib`
- `artifacts/SupplyChainIQ_Input_Schema.json`
- `artifacts/SupplyChainIQ_SHAP_Background.npy`
- `artifacts/SupplyChainIQ_SHAP_Feature_Names.json`

The application validates model/schema feature order and SHAP feature alignment at startup.

## Local run

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
# Set GEMINI_API_KEY in your environment if Gemini recommendations are required.
uvicorn main:app --reload
```

Open `/docs` for interactive API documentation and `/health` for health status.

## Render deployment

Connect this repository to Render as a Web Service. The `render.yaml` file specifies the build/start commands. Add `GEMINI_API_KEY` in Render's environment settings. Set `FRONTEND_ORIGINS` to the exact deployed frontend origin(s), comma-separated, before public use.

## Prototype limitations to resolve before production

- Workflow records currently live in process memory and are lost on restart/redeploy or instance replacement. Add a persistent database before relying on approvals/tasks.
- Email approval changes draft state only; no email is sent.
- Add authentication/authorization, rate limiting, stricter CORS, request-size limits, and operational logging before exposing sensitive or real shipment data.
- Render free services sleep when idle and have ephemeral filesystems. Do not rely on local files for durable workflow data.
