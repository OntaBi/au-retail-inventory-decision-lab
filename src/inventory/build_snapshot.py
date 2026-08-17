"""Inventory-stage checkpoint.

The final decision outputs are persisted in outputs/tables.
"""
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]

def main():
    p=ROOT/"outputs"/"tables"/"recommendation_queue_realistic.csv"
    df=pd.read_csv(p,low_memory=False)
    print(f"Decision snapshot rows: {len(df):,}")
    print(df["recommended_action"].value_counts().to_string())

if __name__=="__main__":
    main()
