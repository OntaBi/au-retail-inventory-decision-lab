from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]

def test_decision_queue_has_actions():
    df=pd.read_csv(ROOT/"outputs"/"tables"/"recommendation_queue_realistic.csv",low_memory=False)
    assert "recommended_action" in df.columns
    assert (df["projected_shortfall"]>=0).all()

def test_evaluation_reduces_loss():
    df=pd.read_csv(ROOT/"outputs"/"tables"/"evaluation_by_action.csv")
    assert df["with_action_lost_units"].sum() <= df["no_action_lost_units"].sum()
