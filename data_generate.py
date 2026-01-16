import numpy as np
import pandas as pd
np.random.seed(42)
learners=80
items=15
time_points=[1,6,9,15,30]
repititions=5
Lambda=0.05
alpha=0.012
theta=0.5
k=6
def memory_strength(S0, t, r):
    """Exponential decay with reinforcement"""
    return S0 * np.exp(-Lambda * t) + alpha * r

def recall_probability(S):
    """Convert memory strength to recall probability"""
    return 1 / (1 + np.exp(-k * (S - theta)))
records = []

for learner in range(learners):
    for item in range(items):
        
        S0 = np.random.uniform(0.6, 1.0)
        repetitions = np.random.randint(1, repititions + 1)

        for t in time_points:
            S = memory_strength(S0, t, repetitions)
            P = recall_probability(S)

            recall = np.random.binomial(1, P)

            records.append({
                "learner_id": learner,
                "item_id": item,
                "time_since_learning": t,
                "repetitions": repetitions,
                "memory_strength": round(S, 3),
                "recall_probability": round(P, 3),
                "recall": recall
            })
    df = pd.DataFrame(records)
df.to_csv("raw_data.csv", index=False)
print(df.head())
print("\nTotal samples:", len(df))

