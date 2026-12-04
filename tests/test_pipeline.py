from pathlib import Path
import sys
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from train_pipeline import clean_data, TARGET

def test_cleaning_removes_duplicates_and_invalid_target():
    raw = pd.DataFrame({"delivery_id":["a","a","b"],"dispatch_date":["2025-01-01","2025-01-01","2025-01-02"],"dispatch_hour":[12,12,25],"dispatch_minute":[0,0,0],"emirate":["Dubai","Dubai","dubai "],"delivery_zone":["Urban"]*3,"hub_code":["DXB-1"]*3,"distance_km":["10 km","10 km",-7],"traffic_level":["HEAVY "]*3,"weather_condition":["Clear"]*3,"vehicle_type":["Car"]*3,"service_type":["Standard"]*3,"package_category":["Electronics"]*3,"package_weight_kg":[1,1,-2],"package_size":["Small"]*3,"payment_method":["Prepaid"]*3,"planned_stops_before_delivery":[1]*3,"driver_workload":[4]*3,"driver_experience_months":[12]*3,"driver_prior_avg_delivery_minutes":[35]*3,"road_type":["Local Roads"]*3,"address_quality":["Verified"]*3,"building_access":["Easy"]*3,"promised_delivery_minutes":[50]*3,TARGET:[40,40,-30]})
    cleaned, audit = clean_data(raw)
    assert audit["exact_duplicates_removed"] == 1
    assert len(cleaned) == 1
    assert cleaned[TARGET].gt(0).all()
