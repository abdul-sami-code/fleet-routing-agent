# 🤖 Autonomous ML Fleet-Routing Agent

An autonomous decision-making agent powered by a CatBoost predictive policy engine. This agent acts as an automated logistics controller—perceiving regional economic data, evaluating real estate valuation thresholds, and dynamically executing fleet deployment actions (ROUTE, HOLD, or DIVERT).

Instead of a passive Jupyter notebook, this project leverages Object-Oriented Programming (OOP) to wrap a machine learning model into a functional, simulation-ready autonomous agent.

## 🧭 Agent Architecture & Framework

This system is built around the classic intelligent agent paradigm:

```text
   [ Environment ] ──(Data Sensors)──> [ Agent Brain ] 
          ▲                                    │
          │                              (Policy Engine)
          │                                    ▼
   [ Executed Action ] <──(Actuator)── [ Routing Decision ]
```

   * Sensors (Data Ingestion): Automatically intercepts environmental feature streams using the built-in sklearn.datasets.fetch_california_housing library dataset (zero-external-dependency streaming).

* Brain (Policy Engine): A gradient-boosted decision structure powered by CatBoostRegressor mapping an 8-dimensional space matrix to continuous target valuations.

 * Actuators (Decision Output): An algorithmic threshold machine that maps raw continuous predictions into discrete, production-level operational commands:

  * 🟢 ROUTE FLEET: Low-cost entry signals detected; deploy immediate logistical assets.

  * 🟡 HOLD FLEET: Equilibrium market state; freeze fleet deployment and monitor vectors.

  * 🔴 DIVERT FLEET: High-cost market saturation; reroute fleet assets to hedge financial risk.

## 🛠️ Tech Stack & Dependencies

**Language**: Python 3.8+

**Core ML Brain**: catboost (Gradient Boosting on Decision Trees)

**Data Pipelines**: scikit-learn & pandas

**OS Compatibility**: Windows, macOS, Linux (Optimized for Windows PowerShell/CMD execution)

## 🚀 Quick Start (Windows Setup)
1. **Clone & Navigate**

```bash
git clone https://github.com/YOUR_USERNAME/FleetRoutingAgent.git
cd FleetRoutingAgent
```

2. **Establish Virtual Environment**

```
python -m venv venv
```

#### Activate on Windows

```
.\venv\Scripts\activate
```

3. **Install Dependencies**

pip install -r requirements.txt

4. **Deploy the Agent Simulation**

```
python agent.py
```

## 📊 Sample Execution Log

When initialized, the agent outputs real-time operations telemetry directly to your console:

* 🤖 [Agent Core]: Initializing Fleet Routing Agent...
* 📥 [Agent Sensor]: Fetching California housing environment metrics...
* 🧠 [Agent Brain]: Training decision policy using CatBoost Regressor...
* ✅ [Agent Brain]: Training complete. Policy optimized.

### --- Simulating Live Fleet Operations ---

🔍 [Agent Scan]: Analyzing target destination attributes...
📊 [Agent Analysis]: Estimated Property Value: $72,431.12
Decision: 🟢 ROUTE FLEET: Low-cost market entry zone detected. Deploying logistics fleet.

🔍 [Agent Scan]: Analyzing target destination attributes...
📊 [Agent Analysis]: Estimated Property Value: $412,900.54
Decision: 🔴 DIVERT FLEET: High-cost pricing ceiling reached. High financial risk. Rerouting fleet.

## 📂 Project Structure

```text
├── agent.py              # Main Agent definition and execution script
├── requirements.txt      # Project pin-point dependencies 
└── README.md             # Systems documentation
```