from streamlit.testing.v1 import AppTest


def test_public_demo_disables_uploads_and_storage(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('NEUROPROGRESS_PUBLIC_DEMO', '1')
    app = AppTest.from_file(str(__import__('pathlib').Path(__file__).resolve().parents[1] / 'public_app.py'), default_timeout=30).run()
    assert not app.exception
    assert not app.get('file_uploader')
    assert any('File uploads are disabled' in text.value for text in app.markdown)
    app.sidebar.radio[0].set_value('SQL experiment log').run()
    assert not app.exception
    assert any('storage is disabled' in text.value for text in app.info)
    assert not (tmp_path / 'data').exists()


def test_public_training_does_not_write_experiment_database(monkeypatch, tmp_path):
    from pathlib import Path

    monkeypatch.chdir(tmp_path)
    app_file = Path(__file__).resolve().parents[1] / 'public_app.py'
    app = AppTest.from_file(str(app_file), default_timeout=45).run()
    app.sidebar.radio[0].set_value('Neural network lab').run()
    app.button[0].click().run(timeout=45)
    assert not app.exception
    assert any(metric.label == 'Test accuracy' for metric in app.metric)
    assert not (tmp_path / 'data').exists()


def test_local_entrypoint_retains_upload(monkeypatch, tmp_path):
    from pathlib import Path

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv('NEUROPROGRESS_PUBLIC_DEMO', raising=False)
    app_file = Path(__file__).resolve().parents[1] / 'app.py'
    app = AppTest.from_file(str(app_file), default_timeout=30).run()
    assert not app.exception
    assert len(app.get('file_uploader')) == 1
