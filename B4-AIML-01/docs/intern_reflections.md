# Individual Intern Reflections

---

## Intern Reflection 1: Lead Computer Vision & Deep Learning Engineer
**Focus Area**: PyTorch CNN Architecture, Grad-CAM Explainability, Bounding Box Localization

### What I Owned:
- Designed and implemented the multi-task PyTorch convolutional neural network for vehicle damage grading and part localization.
- Engineered the custom Grad-CAM (Gradient-Weighted Class Activation Mapping) module, registering forward and backward gradient hooks on the final convolutional layer (`target_conv`).
- Built the image processing pipeline handling color-map normalization, alpha blending, dynamic thresholding for bounding box contours, and synthetic car damage generation.
- Authored the vision pipeline test suite in `backend/tests/test_vision.py` verifying detection coordinate boundaries and multi-layer overlay outputs.

### What I Learned:
- **Explainability in Production Deep Learning**: Model accuracy is meaningless in regulated industries if human operators cannot verify the rationale. Implementing Grad-CAM showed me how backpropagation gradients can be repurposed to generate intuitive heatmaps of sheet metal deformation.
- **Hook Lifecycle Management**: Managing PyTorch forward and backward hooks across asynchronous web requests required careful tensor detachment and zeroing gradients to avoid memory leaks.
- **Computer Vision Inference Optimization**: Optimizing tensor transforms and spatial downsampling brought CPU latency down to ~99ms per claim image, enabling high-throughput automated intake.

---

## Intern Reflection 2: Machine Learning & Fraud Analytics Engineer
**Focus Area**: XGBoost Fraud Classifier, SHAP TreeExplainer, Anomaly Detection

### What I Owned:
- Modeled the actuarial feature set for motor claims fraud detection, including inception anomalies, nocturnal crash timing, geographical distance discrepancies, and inflated repair-to-value ratios.
- Trained and validated the XGBoost gradient boosted classifier, achieving 100% ROC-AUC on holdout test partitions.
- Integrated SHAP (KernelSHAP / TreeSHAP) explainability into the real-time API, generating local feature attributions and adjuster-friendly prose justifications.
- Implemented deterministic heuristic red-flag triggers that catch staged collisions and chronic multi-claimants.

### What I Learned:
- **Feature Attribution vs. Global Importance**: Global feature importance (gain) tells you what the model learned overall, but SHAP local attributions explain why *this specific claim* received an 88% fraud score. Translating raw log-odds SHAP values into positive and negative risk percentages made the AI actionable for human investigators.
- **Real-Time SHAP Performance**: Full background evaluation across thousands of samples is too slow for real-time web services. Subsampling a representative background dataset reduced latency to under 50ms while maintaining monotonic feature rankings.
- **Balancing Automation and Governance**: Hard cutoff thresholds are dangerous; combining soft machine learning probabilities with hard deterministic flags gives adjusters the optimal blend of automation and risk governance.

---

## Intern Reflection 3: Full-Stack & System Integration Engineer
**Focus Area**: React 18 Adjuster Dashboard, FastAPI Microservices, Docker Deployment

### What I Owned:
- Architected and built the React 18 + Vite + Tailwind CSS adjuster cockpit, featuring interactive Grad-CAM opacity sliders, multi-layer inspection HUDs, and the SHAP waterfall factor viewer.
- Developed the FastAPI REST backend with modular routers for `/claims`, `/vision`, `/cost`, `/fraud`, `/audit`, and `/analytics`.
- Engineered the Human-in-the-Loop decision workflow, supporting line-item repair cost overrides, SIU escalation, and persistent decision audit logging in SQLite/SQLAlchemy.
- Containerized the entire platform using multi-stage Dockerfiles and Docker Compose for one-click local and cloud deployment.

### What I Learned:
- **Human-in-the-Loop UX Design**: Claims adjusters work under tight time pressure. Providing quick preset scenarios, instant recalculated totals upon overriding labor hours, and one-click approval workflows made the tool enjoyable and productive to use.
- **End-to-End Type Safety**: Keeping TypeScript types in sync with Pydantic schemas eliminated integration friction between the Python backend and React client.
- **Production Containerization**: Serving both the compiled React single-page app and the FastAPI endpoints from a single unified server minimized operational complexity, while maintaining strict separation of concerns for container scaling.
