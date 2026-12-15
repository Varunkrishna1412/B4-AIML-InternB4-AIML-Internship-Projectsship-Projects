# InsureClaim Vision — Architecture & Technical Design

## 1. Executive Summary

**InsureClaim Vision** is an automated motor claims processing and intelligence platform. It automates vehicle damage assessment from photos, generates itemized repair estimates, screens claims for fraudulent patterns, and provides adjusters with an explainable human-in-the-loop decision interface.

```
+---------------------------------------------------------------------------------------+
|                                INSURECLAIM VISION PLATFORM                            |
+---------------------------------------------------------------------------------------+
|  [Photo Upload & Claim Metadata]                                                      |
|           │                                                                           |
|           ├──► [Computer Vision Pipeline: CNN + Grad-CAM] ──► [Parts & Severity]     |
|           │                                                          │                |
|           │                                                          ▼                |
|           ├──► [Repair Cost Estimation Engine] ─────────────► [Itemized Payout]       |
|           │                                                          │                |
|           ▼                                                          ▼                |
|  [XGBoost Classifier + TreeSHAP Engine] ────────────────────► [Fraud Probability]    |
|           │                                                          │                |
|           └───────────────────────────┬──────────────────────────────┘                |
|                                       ▼                                               |
|                       [React Adjuster Decision Dashboard]                             |
|                                       │                                               |
|                       ┌───────────────┴───────────────┐                               |
|                       ▼                               ▼                               |
|             [Approve / Auto-Pay]             [SIU Escalation / Override]              |
|                       │                               │                               |
|                       └───────────────┬───────────────┘                               |
|                                       ▼                                               |
|                          [Regulatory Decision Audit Log]                              |
+---------------------------------------------------------------------------------------+
```

---

## 2. End-to-End System Architecture

```mermaid
flowchart TD
    subgraph ClientLayer["Frontend Client (React 18 + Vite + Tailwind)"]
        UI_Queue["Claims Queue & Filters"]
        UI_Visual["Visual Inspection (HUD / Grad-CAM / Bounding Boxes)"]
        UI_Cost["Itemized Repair Cost & Overrides"]
        UI_Fraud["Fraud Risk Gauge & SHAP Waterfall"]
        UI_Decide["Adjuster Actions (Approve / Reject / SIU)"]
        UI_Audit["Regulatory Audit Trail"]
    end

    subgraph APILayer["FastAPI Application Gateway (Port 8000)"]
        EP_Claims["/api/claims (CRUD & State Machine)"]
        EP_Vision["/api/vision/assess (Inference & Grad-CAM)"]
        EP_Cost["/api/cost/estimate (Line-item Calculator)"]
        EP_Fraud["/api/fraud/screen (XGBoost & SHAP)"]
        EP_Audit["/api/audit (Chronological Logs)"]
        EP_Analytics["/api/analytics/dashboard (KPIs)"]
    end

    subgraph ModelLayer["AI / Machine Learning Services"]
        CV_Model["PyTorch Multi-Task ConvNet"]
        GradCAM["Grad-CAM Attention Heatmap Engine"]
        Cost_Engine["Mitchell / Audatex Industry Cost Catalog"]
        XGB_Fraud["XGBoost Gradient Boosted Trees"]
        SHAP_Engine["TreeSHAP / KernelSHAP Local Attribution"]
    end

    subgraph DataLayer["Storage & Persistence"]
        DB[(SQLite / PostgreSQL via SQLAlchemy)]
        Filesystem["Trained Weights & Image Artifacts"]
    end

    ClientLayer <-->|JSON / REST & Base64| APILayer
    APILayer --> ModelLayer
    APILayer <--> DataLayer
```

---

## 3. Computer Vision & Explainability (Grad-CAM)

### 3.1 Network Architecture
The vision module utilizes a PyTorch Multi-Task Convolutional Neural Network with hooked feature extraction:
- **Feature Extractor**: Four sequential convolutional blocks with Batch Normalization, ReLU activations, and spatial downsampling.
- **Hooked Layer (`target_conv`)**: Extracts $256 \times 14 \times 14$ activation tensors.
- **Classification Heads**:
  1. `Severity Head`: Multi-class logits for **Minor**, **Moderate**, and **Severe**.
  2. `Part Head`: Logits for 11 vehicle parts (*Front Bumper, Hood, Fender Left/Right, Doors, Windshield, Headlights, etc.*).
  3. `Damage Type Head`: Logits for *Scratch, Dent, Tear, Deformation, Glass Crack*.

### 3.2 Grad-CAM Formula
For a target class score $y^c$:
1. Gradients are computed via backpropagation:
   $$\frac{\partial y^c}{\partial A^k}$$
2. Neuron importance weights $\alpha_k^c$ are calculated using global average pooling:
   $$\alpha_k^c = \frac{1}{Z} \sum_{i=1}^u \sum_{j=1}^v \frac{\partial y^c}{\partial A_{i,j}^k}$$
3. Spatial activation map is synthesized using positive rectification:
   $$L_{\text{Grad-CAM}}^c = \text{ReLU}\left( \sum_k \alpha_k^c A^k \right)$$
4. The resulting 2D heatmap is normalized to $[0, 1]$, color-mapped with OpenCV `COLORMAP_JET`, and alpha-blended over the claim photograph.

---

## 4. Repair Cost Estimation Engine

The cost engine models industry automotive crash estimation standards (Mitchell / CCC ONE / Audatex):
- **Labor Categories**: Body Labor ($72/hr), Paint Labor ($72/hr), Mechanical/Sensors ($130/hr), Paint Materials ($44/paint hr).
- **Vehicle Class Multipliers**:
  - Sedan / Hatchback: $1.0\times$
  - SUV: $1.20\times$ parts, $1.12\times$ labor
  - Truck: $1.25\times$ parts, $1.15\times$ labor
  - Luxury (BMW, Mercedes, Audi): $1.85\times$ parts, $1.45\times$ labor
  - Electric Vehicles (EV - Tesla, Rivian): $2.10\times$ parts, $1.50\times$ labor + High-Voltage disconnect & ADAS sensor calibration fee ($550).
- **Constructive Total Loss Standard**:
  $$\text{Loss Ratio} = \frac{\text{Estimated Repair Total}}{\text{Vehicle Market Value}}$$
  If $\text{Loss Ratio} \ge 0.75$ (75%), the system automatically flags the claim as a **Constructive Total Loss**.

---

## 5. Fraud Screening & SHAP Explainability

### 5.1 Evaluated Metadata Features
| Feature | Type | Description |
|---|---|---|
| `policy_age_days` | Float | Inception anomaly indicator (rapid claims < 14 days) |
| `incident_hour` | Int (0-23) | Nighttime / unlit rural road occurrences (1 AM - 4 AM) |
| `location_discrepancy_miles` | Float | Distance between residence zip and accident scene |
| `shop_distance_miles` | Float | Distance from scene to selected repair facility |
| `prior_claims_count_3yr` | Int | Historical driver claim frequency |
| `vehicle_age_years` | Float | Vehicle age |
| `repair_cost_ratio` | Float | Claimed damage cost relative to vehicle market value |
| `police_report_filed` | Binary | Presence of verified police collision report |
| `witness_present` | Binary | Independent witness verification |
| `single_vehicle_accident` | Binary | Solo vehicle incident (e.g. guardrail, stationary tree) |
| `delay_in_reporting_days` | Float | Elapsed time before First Notice of Loss (FNOL) |
| `driver_age` | Int | Policyholder age |
| `injury_claimed` | Binary | Soft-tissue injury claimed alongside minor cosmetic scrape |

### 5.2 TreeSHAP Attribution
The model computes exact Shapley attributions:
$$f(x) = \phi_0 + \sum_{i=1}^M \phi_i(x)$$
Where $\phi_0$ is the base expected model probability and $\phi_i$ represents the positive or negative contribution of feature $i$ towards the fraud risk score.

---

## 6. Human-in-the-Loop State Machine

```mermaid
stateDiagram-v2
    [*] --> PENDING_REVIEW: Ingestion & Scoring
    PENDING_REVIEW --> APPROVED: Adjuster Approves
    PENDING_REVIEW --> SIU_FLAGGED: High Fraud Score / Hard Flags
    PENDING_REVIEW --> UNDER_REVIEW: Adjuster Desk Review
    UNDER_REVIEW --> APPROVED: Cost Overridden & Approved
    UNDER_REVIEW --> INFO_REQUESTED: Photos / Supplemental Info Needed
    UNDER_REVIEW --> REJECTED: Fraud / Policy Violation
    SIU_FLAGGED --> REJECTED: SIU Confirms Staged Loss
    SIU_FLAGGED --> APPROVED: SIU Clears Claimant
    INFO_REQUESTED --> UNDER_REVIEW: Supplement Received
    APPROVED --> [*]
    REJECTED --> [*]
```
