"""Display persisted no-intervention evaluation outputs."""
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]

def main():
    p=ROOT/"outputs"/"tables"/"evaluation_by_action.csv"
    df=pd.read_csv(p)
    print(df.to_string(index=False))

if __name__=="__main__":
    main()
