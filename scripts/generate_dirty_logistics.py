"""Generate synthetic UAE last-mile dispatch records, including intentional quality issues.
Run: python generate_dirty_logistics.py [--output-dir PATH]
Requires numpy and pandas. No actual company/customer data is used.
"""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd

SEED = 42
N = 248_000
DUPLICATES = 2_000

def generate(output_dir):
    rng = np.random.default_rng(SEED)
    n = N
    def choice(values, p=None):
        return rng.choice(values, n, p=p)
    emirate = choice(['Abu Dhabi','Dubai','Sharjah','Ajman','Ras Al Khaimah','Fujairah','Umm Al Quwain'], [.29,.32,.17,.07,.07,.05,.03])
    zone = choice(['Urban','Suburban','Rural'], [.65,.26,.09])
    days = rng.integers(0, 1004, n)  # Jan 2024 through Sep 2026
    dates = pd.Series(pd.Timestamp('2024-01-01') + pd.to_timedelta(days, unit='D'))
    hour = rng.integers(7, 23, n)
    minute = rng.integers(0,60,n)
    distance = np.round(np.clip(rng.gamma(2.2, 5.7, n) + np.where(zone=='Rural',13,np.where(zone=='Suburban',5,0)),.4,95),2)
    traffic = np.where(rng.random(n) < np.where(np.isin(hour,[7,8,9,16,17,18,19]),.57,.19),'Heavy',np.where(rng.random(n)<.55,'Moderate','Light'))
    weather = choice(['Clear','Hot','Rain','Dust','Fog'], [.54,.36,.045,.035,.02])
    vehicle = choice(['Motorcycle','Car','Van','Electric Van'], [.36,.25,.30,.09])
    service = choice(['Standard','Express','Same Day'], [.64,.19,.17])
    package = choice(['Documents','Food','Grocery','Electronics','Clothing','Household'], [.10,.20,.22,.16,.16,.16])
    weight = np.round(np.clip(rng.lognormal(np.where(package=='Documents',-1.3,np.where(package=='Household',1.6,.3)),.65),.05,30),2)
    size = np.where(weight>6,'Large',np.where(weight>1.5,'Medium','Small'))
    payment = choice(['Prepaid','Cash on Delivery','Card on Delivery'], [.69,.23,.08])
    stops = np.where(service=='Express',rng.integers(0,3,n),rng.integers(0,8,n))
    workload = rng.integers(1,19,n)
    experience = rng.integers(1,145,n)
    past = np.round(np.clip(46 - 2.9*np.log1p(experience) + rng.normal(0,7,n),15,80),1)
    road = choice(['Highway','Local Roads','Mixed'], [.22,.33,.45])
    address = choice(['Verified','Partial','Unverified'], [.83,.14,.03])
    access = choice(['Easy','Moderate','Difficult'], [.58,.30,.12])
    hub = np.array([{'Abu Dhabi':'AUH','Dubai':'DXB','Sharjah':'SHJ','Ajman':'AJM','Ras Al Khaimah':'RAK','Fujairah':'FUJ','Umm Al Quwain':'UAQ'}[e] for e in emirate])
    hub = np.char.add(np.char.add(hub,'-'),rng.integers(1,4,n).astype(str))
    # Relationships are deliberately simulated, not measured UAE traffic statistics.
    speed = np.select([traffic=='Heavy',traffic=='Moderate'],[20.,34.],default=49.)
    speed *= np.select([road=='Highway',road=='Local Roads'],[1.24,.84],default=1.)
    speed *= np.select([vehicle=='Motorcycle',vehicle=='Van'],[1.12,.93],default=1.)
    speed *= np.select([weather=='Rain',weather=='Dust',weather=='Fog'],[.77,.81,.72],default=1.)
    travel = 60*distance/speed
    target = (travel + 7 + stops*4.3 + workload*.65 + np.where(address=='Unverified',14,np.where(address=='Partial',5,0)) + np.where(access=='Difficult',11,np.where(access=='Moderate',4,0)) + np.where(service=='Express',-4,0) + np.where(payment=='Prepaid',0,3) + .14*past + .27*weight + rng.normal(0,8+travel*.11,n) + rng.exponential(3,n))
    # Rare but plausible genuine long deliveries (unobserved disruptions).
    delays = rng.random(n)<.012
    target += delays*rng.uniform(45,180,n)
    target = np.round(np.clip(target,5,600),1)
    # Promised duration is an independently assigned pre-dispatch service goal.
    promised = np.round(np.clip(20+distance*1.9+stops*5+np.where(service=='Express',-8,15)+rng.normal(0,8,n),15,240)).astype(int)
    df = pd.DataFrame({'delivery_id':[f'DLV{i:07d}' for i in range(1,n+1)],'dispatch_date':dates.dt.strftime('%Y-%m-%d'),'dispatch_hour':hour,'dispatch_minute':minute,'emirate':emirate,'delivery_zone':zone,'hub_code':hub,'distance_km':distance,'traffic_level':traffic,'weather_condition':weather,'vehicle_type':vehicle,'service_type':service,'package_category':package,'package_weight_kg':weight,'package_size':size,'payment_method':payment,'planned_stops_before_delivery':stops,'driver_workload':workload,'driver_experience_months':experience,'driver_prior_avg_delivery_minutes':past,'road_type':road,'address_quality':address,'building_access':access,'promised_delivery_minutes':promised,'delivery_time_minutes':target})
    assert df.shape==(N,25)
    issues=[]
    # Select non-overlapping rows for distinct injected defects, for auditable counts.
    pool=rng.permutation(n); cursor=0
    def take(k, eligible=None):
        nonlocal pool
        if eligible is None:
            a=pool[:k]; pool=pool[k:]; return a
        mask=np.isin(pool,eligible); a=pool[mask][:k]; pool=pool[~np.isin(pool,a)]; assert len(a)==k; return a
    def inject(column,k,kind,value,eligible=None):
        idx=take(k,eligible)
        if isinstance(value,str) or value is None: df[column]=df[column].astype(object)
        df.loc[idx,column]=value(df.loc[idx,column]) if callable(value) else value
        issues.append({'issue':kind,'column':column,'injected_cells_or_rows':k})
    for col,k in [('distance_km',2800),('package_weight_kg',3400),('driver_experience_months',2400),('traffic_level',2100),('weather_condition',1800),('delivery_time_minutes',1500)]:
        inject(col,k,'Random missing values',None)
    inject('address_quality',2200,'Conditional missing values',None,np.flatnonzero(zone=='Rural'))
    inject('driver_prior_avg_delivery_minutes',1500,'Conditional missing values',None,np.flatnonzero(experience<=12))
    for col,old,new,k in [('emirate','Abu Dhabi','abu dhabi ',1800),('traffic_level','Heavy','HEAVY ',1600),('vehicle_type','Motorcycle','motor cycle',1500),('service_type','Standard','standard ',1300),('package_category','Electronics','electronicS',1100)]:
        inject(col,k,'Inconsistent categorical label',new,np.flatnonzero(df[col].eq(old)))
    for col,k,suffix in [('distance_km',1800,' km'),('package_weight_kg',1600,' kg'),('delivery_time_minutes',1000,' min')]:
        df[col]=df[col].astype(object)
        inject(col,k,'Numeric values stored as text',lambda s:s.astype(str)+suffix)
    inject('dispatch_date',2200,'Mixed date format',lambda s:pd.to_datetime(s).dt.strftime('%d/%m/%Y'))
    inject('dispatch_date',800,'Invalid date','2026-02-30')
    inject('dispatch_date',300,'Future date','2031-01-01')
    inject('distance_km',700,'Impossible negative distance',-7.5)
    inject('package_weight_kg',600,'Impossible negative weight',-2.0)
    inject('driver_experience_months',500,'Impossible negative experience',-12)
    inject('dispatch_hour',400,'Impossible hour',29)
    inject('delivery_time_minutes',500,'Impossible negative target',-30.0)
    inject('distance_km',400,'Extreme distance outlier',450.0)
    inject('delivery_time_minutes',350,'Extreme duration outlier',1800.0)
    # Duplicate intact records only; this preserves exact defect counts after deduplication.
    dup=df.loc[take(DUPLICATES)].copy()
    df=pd.concat([df,dup],ignore_index=True).sample(frac=1,random_state=SEED).reset_index(drop=True)
    issues.append({'issue':'Exact duplicate records','column':'ALL','injected_cells_or_rows':DUPLICATES})
    output_dir=Path(output_dir); output_dir.mkdir(parents=True,exist_ok=True)
    path=output_dir/'dirty_logistics_250k.csv'
    df.to_csv(path,index=False)
    pd.DataFrame(issues).to_csv(output_dir/'injected_quality_issues.csv',index=False)
    df.sample(1000,random_state=SEED).to_csv(output_dir/'logistics_sample_1000.csv',index=False)
    check=pd.read_csv(path,low_memory=False)
    dedup=check.drop_duplicates()
    assert check.shape==(250000,25) and check.duplicated().sum()==DUPLICATES
    summary={'rows':len(check),'columns':len(check.columns),'exact_duplicates':int(check.duplicated().sum()),'unique_delivery_ids':int(check.delivery_id.nunique()),'missing_by_column':{k:int(v) for k,v in check.isna().sum().items() if v},'total_missing_cells':int(check.isna().sum().sum()),'seed':SEED,'size_bytes':path.stat().st_size,'deduplicated_rows':len(dedup),'synthetic':True,'target':'delivery_time_minutes'}
    (output_dir/'dataset_validation.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',default=str(Path(__file__).resolve().parent))
    generate(parser.parse_args().output_dir)
