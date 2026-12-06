#!/usr/bin/env python3
"""Create the encounter-level diabetes benchmark with disjoint patient splits."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/'data/raw/diabetes_1999_2008/diabetic_data.csv'
OUT=ROOT/'data/processed/diabetes_v1'
NUM=['time_in_hospital','num_lab_procedures','num_procedures','num_medications',
     'number_outpatient','number_emergency','number_inpatient','number_diagnoses']
MEDS=['metformin','repaglinide','nateglinide','glimepiride','glipizide','glyburide',
      'pioglitazone','rosiglitazone','insulin']
CAT=['race','gender','age','admission_type','discharge_disposition','admission_source',
     'payer_code','medical_specialty','diag_1_group','diag_2_group','diag_3_group',
     'max_glu_serum','A1Cresult',*MEDS,'other_diabetes_drug','change','diabetesMed']
TARGET='readmitted_30d'
BOUNDS={'time_in_hospital':[1,14],'num_lab_procedures':[0,200],
        'num_procedures':[0,6],'num_medications':[0,100],
        'number_outpatient':[0,100],'number_emergency':[0,100],
        'number_inpatient':[0,100],'number_diagnoses':[1,30]}
# These are explicit operational bounds, not clinical validation.
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def diagnosis(value):
    v=str(value).strip()
    if v in ('?',''):return 'Unknown'
    if v.startswith(('V','E')):return 'Supplementary'
    try: n=float(v)
    except ValueError:return 'Unknown'
    if 250<=n<251:return 'Diabetes'
    if 390<=n<460 or n==785:return 'Circulatory'
    if 460<=n<520 or n==786:return 'Respiratory'
    if 520<=n<580 or n==787:return 'Digestive'
    if 580<=n<630 or n==788:return 'Genitourinary'
    if 800<=n<1000:return 'Injury'
    if 140<=n<240:return 'Neoplasms'
    if 710<=n<740:return 'Musculoskeletal'
    if 240<=n<280:return 'Other endocrine/metabolic'
    if 1<=n<140:return 'Infectious'
    return 'Other diagnosis'
def main():
    if (OUT/'manifest.json').exists():raise SystemExit('Frozen diabetes dataset already exists.')
    raw=pd.read_csv(RAW,keep_default_na=False,low_memory=False)
    d=raw.loc[~raw.discharge_disposition_id.isin([11,13,14,19,20,21])].copy()
    assert d.encounter_id.is_unique
    d[TARGET]=(d.readmitted=='<30').astype(int)
    d['admission_type']=d.admission_type_id.map({1:'Emergency',2:'Urgent',3:'Elective',4:'Newborn',7:'Trauma'}).fillna('Other/unknown')
    d['discharge_disposition']=np.select([d.discharge_disposition_id.eq(1),d.discharge_disposition_id.eq(6),d.discharge_disposition_id.isin([2,3,4,5,8,15,22,23,24,27,28,29,30]),d.discharge_disposition_id.eq(7)],['Home','Home health','Facility transfer','Against medical advice'],default='Other/unknown')
    d['admission_source']=np.select([d.admission_source_id.isin([1,2,3]),d.admission_source_id.eq(7),d.admission_source_id.isin([4,5,6,10,18,19,22,25,26])],['Referral','Emergency room','Transfer'],default='Other/unknown')
    for c in ['diag_1','diag_2','diag_3']:d[c+'_group']=d[c].map(diagnosis)
    all_med=list(raw.columns[24:47])
    other=[c for c in all_med if c not in MEDS]
    d['other_diabetes_drug']=np.where(d[other].ne('No').any(axis=1),'Yes','No')
    for c in CAT:
        d[c]=d[c].astype(str).replace({'?':'Unknown','':'Unknown','Unknown/Invalid':'Unknown'})
    for c in ['max_glu_serum','A1Cresult']:
        d[c]=d[c].replace({'None':'Not measured','Unknown':'Not measured'})
    # Grouped splits keep all encounters of a patient in exactly one partition.
    dev_idx,test_idx=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42).split(d,groups=d.patient_nbr))
    dev=d.iloc[dev_idx]; test=d.iloc[test_idx]
    train_idx,tune_idx=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=43).split(dev,groups=dev.patient_nbr))
    frames={'train':dev.iloc[train_idx].copy(),'tune':dev.iloc[tune_idx].copy(),'test':test.copy()}
    groups={k:set(v.patient_nbr) for k,v in frames.items()}
    assert all(not groups[a]&groups[b] for a,b in [('train','tune'),('train','test'),('tune','test')])
    maps={}; pooling={}
    for c in CAT:
        counts=frames['train'][c].value_counts()
        # Pool low-frequency values using TRAIN only. Preserve missingness and
        # source laboratory statuses, and keep age bands categorical.
        threshold=500 if c in ['medical_specialty','payer_code'] else 25
        keep=set(counts[counts>=threshold].index)|({'Unknown','Not measured'}&set(counts.index))
        if c in ['age','max_glu_serum','A1Cresult','change','diabetesMed']:
            keep=set(counts.index)
        pooled=sorted(set(counts.index)-keep)
        vals=sorted(keep|({'Other/rare'} if pooled else set()))
        # Reserved unknown category is included in schema but never fabricated
        # in TRAIN; any unseen categories in later partitions map here.
        if 'Other/rare' not in vals:vals.append('Other/rare')
        mapping={v:str(i) for i,v in enumerate(vals)}
        for k,f in frames.items():
            f[c]=f[c].where(f[c].isin(keep),'Other/rare').map(mapping)
        maps[c]={v:k for k,v in mapping.items()}
        pooling[c]={'threshold_train_count':threshold,'pooled_train_levels':pooled}
    cols=NUM+CAT+[TARGET]
    tr=frames['train']
    schema={'dataset':'Diabetes 130-US hospitals (1999–2008)','version':1,'target':TARGET,
        'numerical_columns':NUM,'integer_columns':NUM,'categorical_columns':CAT,
        'all_columns':cols,'category_levels':{c:list(maps[c]) for c in CAT},
        'category_labels':maps,'numerical_training_bounds':{c:[int(tr[c].min()),int(tr[c].max())] for c in NUM},
        'screening_bounds':BOUNDS,'screening_extra_rule':None,
        'target_labels':{'0':'No recorded readmission within 30 days (NO or >30)','1':'Recorded readmission <30 days'},
        'note':'Encounter-level, patient-grouped split. Source age bands preserved. Categorical codes are nominal unless source semantics indicate order.'}
    OUT.mkdir(parents=True,exist_ok=True)
    for k,f in frames.items():
        assert f[cols].notna().all().all()
        assert set(f[TARGET].unique())=={0,1}
        f[cols].to_csv(OUT/(k+'.csv'),index=False)
    (OUT/'schema.json').write_text(json.dumps(schema,indent=2)+'\n')
    manifest={'version':1,'dataset':'diabetes_v1','source_raw_sha256':sha(RAW),
        'raw_encounters':len(raw),'eligible_encounters':len(d),'excluded_terminal_or_hospice_encounters':len(raw)-len(d),
        'counts':{k:len(f) for k,f in frames.items()},'patient_counts':{k:len(v) for k,v in groups.items()},
        'patient_overlap':0,'split_seeds':[42,43],'split_method':'GroupShuffleSplit by patient_nbr (approximately 60/20/20 patients)',
        'file_hashes':{k:sha(OUT/(k+'.csv')) for k in frames},
        'preprocessing_source_sha256':sha(Path(__file__)),'outcome':schema['target_labels'],
        'excluded_columns':{c:('identifiers' if c in ['encounter_id','patient_nbr'] else 'high missingness' if c=='weight' else 'grouped/derived representation') for c in raw if c not in cols},
        'other_drug_columns':other,'category_pooling_train_only':pooling,
        'integer_decoding':'nearest integer for count variables, no bounds clipping; raw fractional output rate recorded',
        'inherited_screening_criteria':'Excluded discharge codes 11,13,14,19,20,21 (death or hospice); retained repeated encounters, split by patient.',
        'test_usage':'Created once during preparation; reserved from generation and optimisation.'}
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('PREPARED',manifest['counts'],'patients',manifest['patient_counts'],'columns',len(cols),'overlap',manifest['patient_overlap'])
    print('TRAIN readmission prevalence',round(tr[TARGET].mean(),4))
if __name__=='__main__':main()
