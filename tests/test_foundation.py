from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]

def test_foundation_dimensions():
    assert len(pd.read_csv(ROOT/"data"/"generated"/"dim_site_au.csv"))==50
    assert len(pd.read_csv(ROOT/"data"/"generated"/"dim_cfc_au.csv"))==3
    assert len(pd.read_csv(ROOT/"data"/"generated"/"dim_product_au.csv"))==1200
