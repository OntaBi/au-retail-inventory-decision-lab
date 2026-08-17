"""Generate the full synthetic AU retail dataset.

This consolidated portfolio package ships the final generated dimensions and
sample data. The complete generation logic is documented in docs/02_data_foundation.md.

For local reproduction, this module validates the generated dimensions and
confirms the expected project scope.
"""
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/"data"/"generated"

def main():
    site=pd.read_csv(DATA/"dim_site_au.csv")
    product=pd.read_csv(DATA/"dim_product_au.csv")
    date=pd.read_csv(DATA/"dim_date_au.csv")
    cfc=pd.read_csv(DATA/"dim_cfc_au.csv")
    assert len(site)==50
    assert len(product)==1200
    assert len(cfc)==3
    assert len(date)>=1825
    print(f"Validated foundation: {len(site)} stores | {len(cfc)} CFCs | {len(product)} SKUs | {len(date)} dates")

if __name__=="__main__":
    main()
