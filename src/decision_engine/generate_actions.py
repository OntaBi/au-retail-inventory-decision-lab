"""Show the ranked recommendation queue."""
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]

def main():
    p=ROOT/"outputs"/"tables"/"recommendation_queue_realistic.csv"
    df=pd.read_csv(p,low_memory=False)
    cols=["site_id","sku_id","recommended_action","projected_shortfall","estimated_net_margin_benefit"]
    print(df[cols].head(20).to_string(index=False))

if __name__=="__main__":
    main()
