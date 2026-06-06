import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from catboost import CatBoostRegressor

class FleetRoutingAgent:
    def __init__(self):
        """Initializes the agent, loads built-in data, and sets up the brain."""
        print("🤖 [Agent Core]: Initializing Fleet Routing Agent...")
        self.model = CatBoostRegressor(iterations=200, learning_rate=0.08, depth=6, verbose=0)
        self.is_trained = False
        
    def gather_environmental_data(self):
        """Perceives the environment using the built-in library dataset."""
        print("📥 [Agent Sensor]: Fetching California housing environment metrics...")
        # Fetching directly from sklearn memory without external CSVs
        california = fetch_california_housing(as_frame=True)
        X, y = california.data, california.target
        return train_test_split(X, y, test_size=0.2, random_state=42)

    def train_policy_engine(self, X_train, y_train):
        """Trains the internal model (the Agent's decision-making policy)."""
        print("🧠 [Agent Brain]: Training decision policy using CatBoost Regressor...")
        self.model.fit(X_train, y_train)
        self.is_trained = True
        print("✅ [Agent Brain]: Training complete. Policy optimized.")

    def route_and_decide(self, region_features):
        """
        The core autonomous action. Accepts environmental inputs, 
        predicts valuation, and makes an operational fleet routing decision.
        """
        if not self.is_trained:
            raise Exception("Agent must be trained before it can make routing decisions.")
            
        # Predict the value (Target is in units of $100,000)
        predicted_value = self.model.predict(region_features)[0]
        actual_dollars = predicted_value * 100000
        
        print(f"\n🔍 [Agent Scan]: Analyzing target destination attributes...")
        print(f"📊 [Agent Analysis]: Estimated Property Value: ${actual_dollars:,.2f}")
        
        # Operational Logic Checklist (The Agent's Policy rules)
        if predicted_value < 1.5:
            action = "🟢 ROUTE FLEET: Low-cost market entry zone detected. Deploying logistics fleet."
        elif 1.5 <= predicted_value <= 3.5:
            action = "🟡 HOLD FLEET: Medium-value equilibrium zone. Monitor trends before deployment."
        else:
            action = "🔴 DIVERT FLEET: High-cost pricing ceiling reached. High financial risk. Rerouting fleet."
            
        return action

# --- Execution Simulation ---
if __name__ == "__main__":
    # 1. Instantiate the agent
    agent = FleetRoutingAgent()
    
    # 2. Feed it library data
    X_train, X_test, y_train, y_test = agent.gather_environmental_data()
    
    # 3. Optimize its decision brain
    agent.train_policy_engine(X_train, y_train)
    
    # 4. Test the agent against new environment states (Test Data)
    print("\n--- Simulating Live Fleet Operations ---")
    
    # Test case 1: Sample region 1
    sample_region_1 = X_test.iloc[[10]]
    decision_1 = agent.route_and_decide(sample_region_1)
    print(f"Decision: {decision_1}")
    
    # Test case 2: Sample region 2
    sample_region_2 = X_test.iloc[[24]]
    decision_2 = agent.route_and_decide(sample_region_2)
    print(f"Decision: {decision_2}")