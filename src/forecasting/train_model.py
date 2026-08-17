"""Display persisted forecast benchmark results.

The full modelling run was completed during project development. This module
keeps the final portfolio package lightweight while exposing the persisted
comparison outputs.
"""
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]

def main():
    p=ROOT/"outputs"/"tables"/"model_comparison.csv"
    df=pd.read_csv(p)
    print(df.to_string(index=False))

if __name__=="__main__":
    main()
