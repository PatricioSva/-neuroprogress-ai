from core import history, run_experiment, save_experiment

def test_real_experiment_and_sql_ledger(tmp_path):
    result = run_experiment()
    assert result['train_size'] + result['test_size'] == 1797
    assert result['matrix'].sum() == result['test_size']
    assert 0 <= result['accuracy'] <= 1
    assert 0 <= result['macro_f1'] <= 1
    db = tmp_path / 'test.sqlite3'
    save_experiment(result, db)
    rows = history(db)
    assert len(rows) == 1
    assert rows[0][2] == result['dataset']
    assert rows[0][7] == result['accuracy']
