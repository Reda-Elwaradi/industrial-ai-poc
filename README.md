# Industrial AI — Process Optimization & Predictive Quality Control

This repository showcases two end-to-end industrial AI proof-of-concepts (PoCs) designed to bridge process engineering and machine learning. Both prototypes rely on physically calibrated synthetic data, production-oriented ML guardrails, and interactive Streamlit control-room dashboards.

While modeled on continuous steelmaking processes, the underlying architectures are directly transferable to heavy process industries (chemical processing, mineral beneficiation, granulation, and reagent dosing).

---

## Architecture & Use Cases

### 1. Raw Material Cost Optimization (01_raw_material_optimization/)
* **Industrial Problem:** Raw material prices fluctuate significantly, while operators rely on static empirical recipes to avoid off-spec batches.
* **Approach:**
  * Calibrated mass-balance and chemical yield simulation (generate_data.py).
  * **XGBoost Classifier** acting as a virtual quality gate (train_model.py). To minimize the industrial risk of shipping off-spec batches (False Positives), the decision threshold is tightened to **80% confidence**, raising compliant precision to **89%**.
  * **Monte Carlo Optimizer** (app_optimizer.py) evaluating 10,000 candidate recipes in real time under live market prices to find the lowest-cost compliant mix.
* **Key Impact:** Demonstrates immediate cost-avoidance under raw material price shocks while maintaining strict quality guardrails.

### 2. Predictive Quality Control — Real-Time Sentinel (02_predictive_quality_control/)
* **Industrial Problem:** Surface defects (cracks) often emerge from non-linear interactions between process parameters (speed, temperature, cooling flow) even when each individual sensor stays within nominal bounds.
* **Approach:**
  * Sensor telemetry simulation incorporating thermal-shock physics (generate_sensors.py).
  * **Cost-Sensitive XGBoost** (train_sentinel.py) using scale_pos_weight to handle class imbalance (12% defect rate) and prioritize defect capture (**78% recall** on surface cracks).
  * **Control-Room Dashboard** (app_control_room.py) providing real-time risk scoring and corrective operator recommendations.

---

## Quickstart

1. Install dependencies:
   pip install -r requirements.txt

2. Run PoC 1 (Raw Material Optimizer):
   cd 01_raw_material_optimization
   python generate_data.py
   python train_model.py
   streamlit run app_optimizer.py

3. Run PoC 2 (Predictive Quality Sentinel):
   cd 02_predictive_quality_control
   python generate_sensors.py
   python train_sentinel.py
   streamlit run app_control_room.py

---

## Tech Stack
Python · XGBoost · scikit-learn · pandas · NumPy · Streamlit · Joblib
