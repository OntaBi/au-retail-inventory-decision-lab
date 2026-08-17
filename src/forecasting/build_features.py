"""Feature specification checkpoint for the consolidated project."""
FEATURES=[
"lag1","lag7","lag14","lag28","sum7","sum28","sum56","mean28","std28",
"nonzero28","discount_now","discount_7d","dow","month","is_weekend",
"event_code","category_code","subcategory_code","site_code","state_code",
"tier_code","climate_code","rrp_aud"
]

def main():
    print("Forecast features:")
    for f in FEATURES:
        print("-",f)

if __name__=="__main__":
    main()
