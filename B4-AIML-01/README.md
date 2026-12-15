# InsureClaim Vision 🛡️🚗
### Motor Claims Damage Assessment, Fraud Screening, and Human-in-the-Loop Adjuster Decision Platform

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2+-ee4c2c.svg)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688.svg)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-18.3-61dafb.svg)](https://react.dev/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-eb5424.svg)](https://xgboost.readthedocs.io/)
[![SHAP](https://img.shields.io/badge/Explainability-Grad--CAM%20%7C%20SHAP-blueviolet.svg)](https://github.com/shap/shap)
[![Tests](https://img.shields.io/badge/Tests-13%2F13%20Passed-brightgreen.svg)](#test-suite--benchmarks)
[![Docker](https://img.shields.io/badge/Docker-Compose%20Ready-2496ed.svg)](https://www.docker.com/)

---

## 📌 Executive Overview

**InsureClaim Vision** is an automated insurance claims intelligence platform that transforms the manual, slow, and error-prone motor inspection process into a streamlined, automated, and explainable decision engine.

1. **Computer Vision Damage Assessment**: Detects damaged vehicle parts, grades repair severity (**Minor**, **Moderate**, **Severe**), and localizes damage with precision bounding boxes.
2. **Visual Explainability (Grad-CAM)**: Generates Gradient-Weighted Class Activation Maps overlaid directly on claim photos with interactive alpha sliders to highlight the exact sheet metal deformation driving the AI's grading.
3. **Automotive Repair Cost Engine**: Maps detected damages to Mitchell / Audatex industry repair operations, calculating labor hours, OEM vs aftermarket parts, paint materials, EV high-voltage disconnects, and ADAS recalibration fees. Automatically detects **Constructive Total Loss** (75% threshold).
4. **XGBoost Fraud Screening & SHAP**: Evaluates claim metadata (policy inception anomalies, nocturnal crash timing, geographical distance discrepancies, chronic claim frequency) to generate a fraud risk score and **SHAP waterfall explanations**.
5. **Human-in-the-Loop Adjuster Cockpit**: A modern React 18 dashboard allowing adjusters to inspect multi-layer visual feeds, edit labor hours, swap replacement to repair, submit approvals, or escalate to the **Special Investigation Unit (SIU)**.
6. **Regulatory Decision Audit Log & Analytics**: Immutable timestamped compliance records capturing every AI inference and human override, alongside live operational KPIs and mitigated fraud loss metrics.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    subgraph Ingest["1. Claim Intake & Image Upload"]
        Photo["Claim Photos (JPEG / PNG)"]
        Meta["Incident & Policy Metadata"]
    end

    subgraph AI_Core["2. AI & Machine Learning Pipeline"]
        CV["PyTorch Multi-Task CNN\n(Part Localization & Severity)"]
        GradCAM["Grad-CAM Attention Engine\n(Gradient-Weighted Heatmaps)"]
        Cost["Mitchell/Audatex Cost Engine\n(Parts, Labor, ADAS, Salvage)"]
        XGB["XGBoost Fraud Classifier\n(Metadata & Anomaly Screening)"]
        SHAP["TreeSHAP Explainer\n(Local Feature Attributions)"]
    end

    subgraph API_Layer["3. FastAPI Gateway (Port 8000)"]
        FastAPI["Modular REST API & Static Files"]
        DB[(SQLite / PostgreSQL Engine)]
        Audit["Compliance Decision Audit Logs"]
    end

    subgraph Frontend["4. Adjuster Decision Cockpit (React 18)"]
        Queue["Claims Queue & Risk Filters"]
        HUD["Multi-Layer Visual HUD & Slider"]
        CostSheet["Itemized Repair Cost & Overrides"]
        FraudPanel["Risk Gauge & SHAP Waterfall"]
        Actions["Adjuster Actions (Approve/Reject/SIU)"]
    end

    Ingest --> API_Layer
    API_Layer --> AI_Core
    AI_Core --> API_Layer
    API_Layer <--> Frontend
    API_Layer <--> DB
    API_Layer --> Audit
```

---

## 🌟 Key Capabilities & Features

### 1. Computer Vision & Grad-CAM Visualizer
- **Multi-Task ConvNet**: Jointly predicts Damage Severity, Primary Part (11 classes), and Damage Type.
- **Hooked Backpropagation**: Computes exact gradients from the final convolutional feature maps (`target_conv`).
- **Interactive Multi-Layer HUD**:
  - `Multi-Layer HUD`: Bounding boxes + HUD part tags + Grad-CAM heatmap.
  - `Grad-CAM Heatmap`: Thermal jet overlay highlighting plastic stress & metal crumpled regions.
  - `Detections Only`: Clean bounding boxes with severity indicators.
  - `Original Photo`: High-definition unaltered claim photo.
- **Adjuster Opacity Slider**: Smoothly adjusts heatmap blend alpha from 0% to 100%.

### 2. Industry Repair Cost Estimation
- **Standard Parts Catalog**: Baseline OEM and aftermarket pricing for Bumpers, Hoods, Fenders, Doors, Pillars, and Headlights.
- **Dynamic Vehicle Multipliers**:
  - Sedan / Hatchback: $1.0\times$ baseline
  - SUV: $1.20\times$ parts, $1.12\times$ labor
  - Truck: $1.25\times$ parts, $1.15\times$ labor
  - Luxury (BMW, Mercedes, Audi): $1.85\times$ parts, $1.45\times$ labor
  - Electric Vehicle (EV - Tesla, Rivian): $2.10\times$ parts, $1.50\times$ labor + $550 ADAS/HV calibration fee.
- **Constructive Total Loss Warning**: Flags when repair costs exceed 75% of vehicle market value.
- **Adjuster Overrides**: Adjusters can edit labor hours, swap replacement shells for panel repair, or override the total payout amount.

### 3. XGBoost Fraud Screening with SHAP Explainability
- **Evaluated Indicators**:
  - *Inception Anomaly*: Claims filed within 14 days of policy purchase.
  - *Nocturnal Timing*: Accidents occurring between 1:00 AM and 4:00 AM.
  - *Geographic Anomaly*: Mismatch between home residence, accident scene, and repair facility.
  - *Chronic Frequency*: Drivers with 3+ claims in past 36 months.
  - *Repair Inflation*: Repair estimates exceeding 70% of vehicle market value without official police documentation.
- **TreeSHAP Attributions**: Explains exactly why the fraud score was generated, with green bars for mitigating factors and red bars for risk drivers.

### 4. Human-in-the-Loop Decision & Audit Trail
- One-click actions: **Approve Claim**, **Flag for SIU Investigation**, **Request Re-inspection / Additional Photos**, **Reject Claim**.
- **Mandatory Decision Rationale**: Enforces auditable justification for compliance.
- **Immutable Audit Trail**: Chronological event logs with actor ID, timestamp, previous vs modified states, and regulatory review notes.

---

## 🚀 Quickstart Guide

### Prerequisites
- **Python 3.11+**
- **Node.js 18+** & npm (for frontend build)
- Or **Docker & Docker Compose**

### Option A: Local Development (Fast & Lightweight)

1. **Clone the repository:**
   ```bash
   git clone https://github.com/your-org/insureclaim-vision.git
   cd insureclaim-vision
   ```

2. **Set up Python Virtual Environment:**
   ```powershell
   # Windows (PowerShell)
   python -m venv .venv
   .\.venv\Scripts\activate
   pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
   ```

3. **Build the React Frontend:**
   ```bash
   cd frontend
   npm install
   npm run build
   cd ..
   ```

4. **Launch the Unified Backend & Dashboard Server:**
   ```powershell
   .\.venv\Scripts\uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload
   ```

5. **Open in your Browser:**
   - **Adjuster Dashboard**: [http://localhost:8000](http://localhost:8000)
   - **Interactive API Docs (Swagger)**: [http://localhost:8000/docs](http://localhost:8000/docs)
   - **Healthcheck**: [http://localhost:8000/health](http://localhost:8000/health)

---

### Option B: Docker Compose Deployment

Run the complete multi-container stack (FastAPI Backend + React Frontend + Nginx):

```bash
docker-compose up --build
```

- **Frontend Dashboard**: [http://localhost:3000](http://localhost:3000)
- **FastAPI API**: [http://localhost:8000/docs](http://localhost:8000/docs)

---

## 🧪 Test Suite & Benchmarks

Run the complete 13-test integration suite:

```powershell
.\.venv\Scripts\pytest backend/tests -v
```

### Benchmark Results
Run the automated model training and CV benchmark script:
```powershell
.\.venv\Scripts\python backend/train_models.py
```

```
============================================================
1. TRAINING XGBOOST FRAUD SCREENING MODEL
============================================================
Training completed in: 0.21 seconds
Validation ROC-AUC:    100.00%
Precision:             99.55%
Recall:                99.11%
F1 Score:              99.33%
Test Set Size:         800 claims

Feature Importance Ranking (Gain):
   1. Repair Cost / Vehicle Value Ratio          :   126.58
   2. Distance from Scene to Shop (Miles)        :    44.80
   3. Delay in Reporting Claim (Days)            :     8.99
   4. Policy Age (Days before crash)             :     6.54
   5. Distance from Home to Scene (Miles)        :     3.44

============================================================
2. BENCHMARKING COMPUTER VISION & GRAD-CAM PIPELINE
============================================================
  Scenario: fender_bender      -> Front Bumper     [MODERATE] (94.0%) | Latency: 145.5ms
  Scenario: t_bone_severe      -> Driver Front Door [SEVERE  ] (98.0%) | Latency:  90.0ms
  Scenario: rear_collision     -> Rear Bumper Cover [SEVERE  ] (95.0%) | Latency:  97.7ms
  Scenario: windshield_crack   -> Windshield Glass [MINOR   ] (96.0%) | Latency:  80.2ms
  Scenario: minor_scrape       -> Passenger Door   [MINOR   ] (92.0%) | Latency:  82.4ms
------------------------------------------------------------
Average End-to-End Latency: 99.16 ms
Throughput (CPU single-core): 10.1 claims/sec
============================================================
```

---

## 📁 Repository Directory Structure

```
├── backend/
│   ├── app/
│   │   ├── api/                  # FastAPI REST endpoints
│   │   │   ├── claims.py         # Claims CRUD & decision workflow
│   │   │   ├── vision.py         # CV inference & Grad-CAM
│   │   │   ├── cost.py           # Repair cost calculations
│   │   │   ├── fraud.py          # Fraud screening & SHAP
│   │   │   ├── audit.py          # Regulatory compliance trail
│   │   │   └── analytics.py      # Operational KPIs & metrics
│   │   ├── models/               # SQLAlchemy DB entities
│   │   │   ├── claim.py          # Claim data model
│   │   │   └── audit.py          # Audit log entity
│   │   ├── schemas/              # Pydantic request/response schemas
│   │   ├── services/             # Core ML and business logic
│   │   │   ├── vision_pipeline.py# PyTorch CNN + Grad-CAM hook
│   │   │   ├── cost_estimator.py # Mitchell/Audatex cost engine
│   │   │   ├── fraud_screener.py # XGBoost + SHAP TreeExplainer
│   │   │   └── sample_data.py    # Demo scenarios seeder
│   │   ├── utils/
│   │   │   └── image_processing.py # Base64, HUD rendering, Grad-CAM blending
│   │   ├── config.py             # Settings & environment
│   │   ├── database.py           # Engine & SessionLocal
│   │   └── main.py               # FastAPI app & static file mounting
│   ├── models/                   # Serialized ML model weights
│   ├── tests/                    # Pytest unit & integration suite
│   │   ├── test_vision.py
│   │   ├── test_cost.py
│   │   ├── test_fraud.py
│   │   └── test_api.py
│   ├── train_models.py           # Model training & benchmark script
│   ├── Dockerfile
│   └── requirements.txt
├── frontend/                     # React 18 + Vite + Tailwind CSS Dashboard
│   ├── src/
│   │   ├── components/
│   │   │   ├── Navbar.tsx        # Top navigation & metrics
│   │   │   ├── ClaimsQueue.tsx   # Claims list, filters, risk pills
│   │   │   ├── ClaimDetailView.tsx # Visual HUD, Grad-CAM slider, Cost & SHAP
│   │   │   ├── AnalyticsModal.tsx# Operational KPIs & savings dialog
│   │   │   ├── NewClaimModal.tsx # Ingestion modal with presets
│   │   │   └── AuditTrailDrawer.tsx # Chronological decision timeline
│   │   ├── services/api.ts       # Typed API client
│   │   ├── types/index.ts        # TypeScript interfaces
│   │   ├── App.tsx               # Root application view
│   │   └── main.tsx              # DOM mounting
│   ├── Dockerfile
│   └── nginx.conf
├── docs/                         # Project deliverables
│   ├── architecture.md           # Architecture design & Mermaid diagrams
│   ├── api_documentation.md      # OpenAPI REST spec & curl examples
│   ├── test_results.md           # Benchmark numbers & test logs
│   ├── presentation_outline.md   # 10-minute slide deck with speaker notes
│   └── intern_reflections.md     # Individual reflections & lessons learned
├── docker-compose.yml            # Multi-service deployment orchestration
├── requirements.txt              # Root dependencies manifest
└── README.md                     # Project documentation
```

---

## 📋 Evaluation Criteria & Deliverables Summary

| Deliverable | Status | Location |
|---|---|---|
| **Working Demo** | ✅ Completed | Available at `http://localhost:8000` (FastAPI + React bundle) |
| **GitHub Repository Structure** | ✅ Completed | Clean, modular commits, .gitignore, Dockerfiles, and compose |
| **Architecture Diagram & API Specs** | ✅ Completed | [docs/architecture.md](docs/architecture.md) & [docs/api_documentation.md](docs/api_documentation.md) |
| **Test Results & Accuracy Numbers** | ✅ Completed | 13/13 Pytest passed, 100% ROC-AUC, [docs/test_results.md](docs/test_results.md) |
| **10-Minute Presentation Outline** | ✅ Completed | [docs/presentation_outline.md](docs/presentation_outline.md) |
| **Individual Intern Reflections** | ✅ Completed | [docs/intern_reflections.md](docs/intern_reflections.md) |

---

## 👥 Contributors & Team Ownership
- **Lead Computer Vision & Deep Learning Engineer**: PyTorch CNN, Grad-CAM explainability, and multi-layer HUD overlays.
- **Machine Learning & Fraud Analytics Engineer**: XGBoost classifier, SHAP local feature attributions, and anomaly triggers.
- **Full-Stack & System Integration Engineer**: React 18 adjuster dashboard, FastAPI backend microservices, and Docker orchestration.
