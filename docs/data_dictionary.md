# Data dictionary

| Field | Meaning | Type | Modelling use |
|---|---|---|---|
| delivery_id | Unique dispatch identifier | string | Excluded |
| dispatch_date | Dispatch calendar date | date | Temporal features |
| dispatch_hour / dispatch_minute | Dispatch time components | numeric | Used |
| emirate / delivery_zone / hub_code | Geographic operating context | categorical | Used |
| distance_km | Route distance | numeric | Used |
| traffic_level / weather_condition | Operating conditions | categorical | Used |
| vehicle_type / service_type | Vehicle and service promise | categorical | Used |
| package_category / package_size / package_weight_kg | Package characteristics | mixed | Used |
| payment_method | Payment arrangement | categorical | Used |
| planned_stops_before_delivery | Prior route stops | numeric | Used |
| driver_workload / driver_experience_months / driver_prior_avg_delivery_minutes | Driver context | numeric | Used |
| road_type / address_quality / building_access | Route and delivery friction | categorical | Used |
| promised_delivery_minutes | Pre-dispatch service goal | numeric | Used |
| delivery_time_minutes | Actual delivery duration; target | numeric | Target |

Engineered fields include year, month, weekday, weekend flag and sine/cosine encodings of dispatch hour.
