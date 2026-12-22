import pandas as pd
import pytest
from longitudinal import validate_visits, summaries

def test_longitudinal_validation_and_sql():
    # Synthetic values used only in tests, never displayed as real study data.
    x=pd.DataFrame({'subject_id':['A','A','B'],'visit_month':[12,0,0], 'measure':['MMSE']*3,'score':[25,27,29]})
    clean=validate_visits(x)
    assert clean.visit_month.tolist()==[0,12,0]
    summary=summaries(clean)
    assert summary.iloc[0]['participants']==2
    assert summary.iloc[0]['observations']==3

def test_duplicates_and_invalid_values_rejected():
    x=pd.DataFrame({'subject_id':['A','A'],'visit_month':[0,0],'measure':['MMSE','MMSE'],'score':[20,21]})
    with pytest.raises(ValueError, match='Duplicate'): validate_visits(x)
    x.loc[1,'visit_month']=-1
    with pytest.raises(ValueError, match='non-negative'): validate_visits(x)
