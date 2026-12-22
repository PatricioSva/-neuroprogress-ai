"""In-memory validation and research summaries of authorized longitudinal data."""
import sqlite3
import numpy as np
import pandas as pd

REQUIRED = ('subject_id', 'visit_month', 'measure', 'score')

def validate_visits(df):
    missing = set(REQUIRED) - set(df.columns)
    if missing:
        raise ValueError('Missing columns: ' + ', '.join(sorted(missing)))
    if df.empty or len(df) > 100000:
        raise ValueError('File must contain 1 to 100,000 rows.')
    data = df.loc[:, REQUIRED].copy()
    for col in ('subject_id', 'measure'):
        if data[col].isna().any() or (data[col].astype(str).str.strip() == '').any():
            raise ValueError(f'{col} cannot be empty.')
        data[col] = data[col].astype(str).str.strip()
    for col in ('visit_month','score'):
        data[col] = pd.to_numeric(data[col], errors='coerce')
        if not np.isfinite(data[col]).all():
            raise ValueError(f'{col} must contain finite numbers.')
    if (data.visit_month < 0).any():
        raise ValueError('visit_month must be non-negative and measured from baseline.')
    if data.duplicated(['subject_id','visit_month','measure']).any():
        raise ValueError('Duplicate subject, visit month and measure: resolve duplicates before import.')
    return data.sort_values(['subject_id','measure','visit_month']).reset_index(drop=True)

def summaries(data):
    with sqlite3.connect(':memory:') as conn:
        data.to_sql('visits',conn,index=False)
        return pd.read_sql_query('''SELECT measure, COUNT(*) AS observations,
            COUNT(DISTINCT subject_id) AS participants, MIN(visit_month) AS first_month,
            MAX(visit_month) AS last_month FROM visits GROUP BY measure ORDER BY measure''',conn)
