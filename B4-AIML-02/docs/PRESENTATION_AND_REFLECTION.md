# ChurnShield: 10-Minute Final Presentation Outline & Intern Reflection

## 10-Minute Presentation Deck Structure

### Slide 1: Problem Statement & Business Pain (1.5 min)
- Telecom churn costs operators high acquisition replacement expense.
- Standard churn prediction targets **highest churn risk**, wasting retention budget on:
  - **Lost Causes** (leaving regardless of discount)
  - **Sure Things** (would have stayed anyway)
  - **Sleeping Dogs** (negatively react to promotional lock-in outreach)
- **Goal**: Predict **who will actually stay *because* of a retention offer** (incremental uplift), optimize multi-offer assignment under budget limits, and validate ROI via A/B experiments.

### Slide 2: Dataset & Feature Engineering (1.5 min)
- Base: IBM Telco Customer Churn (7,043 subscribers).
- Enriched with realistic telecom **usage history** (monthly GB, 3-month trend, dropped call rate, data overages), **billing behavior** (late payments, price sensitivity, 12-month gross margin LTV), and **customer interactions** (90-day support tickets, unresolved escalations, NPS).
- Historical retention campaign arm with heterogeneous treatment effects across 4 retention offers.

### Slide 3: Modeling Architecture — Churn GBDT & Causal Uplift (2.5 min)
- **Churn Model**: LightGBM vs. HistGradientBoosting evaluated primarily by **Precision-Recall AUC (PR-AUC)** due to class imbalance (~26.5% churn).
- **Uplift Modeling**:
  - **Two-Model (T-Learner)**: $\hat{\mu}_1(x) - \hat{\mu}_0(x)$.
  - **X-Learner**: Cross-fitted Stage 1 outcomes, Stage 2 imputed treatment residuals, Stage 3 propensity-weighted CATE combination $\hat{e}(x)\hat{\tau}_0(x) + (1-\hat{e}(x))\hat{\tau}_1(x)$.
- **Evaluation**: Qini AUC, Decile Uplift chart, and Uplift@20% vs. Naive Churn Targeting.

### Slide 4: PuLP MILP Offer Optimization & A/B Experimentation (2.5 min)
- Formulate offer assignment as a binary Integer Linear Program maximizing $\sum (\hat{\tau}_{i,k}\cdot\text{LTV}_i - c_{i,k}) x_{i,k}$ subject to campaign budget $B$.
- **A/B Testing Framework**: Stratified randomization, power analysis (80% power, $\alpha=0.05$), SMD covariate balance checks, two-proportion z-test, Welch revenue test, and segment-level incremental profit.
- Live walkthrough of FastAPI `/docs` and the 5-tab Streamlit Campaign Management Dashboard.

### Slide 5: Challenges, Results & Next Steps (2.0 min)
- **Challenges Solved**: Avoiding target leakage in feature enrichment; balancing propensity bias with X-Learner; pruning negative-ROI pairs for sub-second PuLP CBC solves.
- **Next Steps**: Contextual bandits for online offer exploration, survival/time-to-churn modeling (Cox/DeepSurv), and real-time CRM webhook triggers.

---

## Individual Intern Reflection Template

> Complete one copy per team member before submission.

- **Name / Role**: `<Your Name — e.g., ML & Causal Inference / Optimization & Backend>`
- **What I Owned**:
  - `<List modules owned, e.g., src/models/uplift_model.py, src/optimization/offer_optimizer.py>`
- **Key Technical Learning**:
  - `<e.g., Why PR-AUC outperforms accuracy for imbalanced churn, how X-Learner reduces variance under unequal treatment propensity, and how MILP turns ML predictions into budget-constrained ROI decisions.>`
- **Biggest Challenge & How I Overcame It**:
  - `<Describe a concrete bug, modeling tradeoff, or validation issue and how you resolved it.>`
- **What I Would Improve Next**:
  - `<Describe one production hardening or modeling improvement.>`
