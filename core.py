import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DB_PATH = Path('data/experiments.sqlite3')
SEED = 42

def connect(path=DB_PATH):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute('''CREATE TABLE IF NOT EXISTS experiments (id INTEGER PRIMARY KEY, created_at TEXT NOT NULL, dataset TEXT NOT NULL, model TEXT NOT NULL, seed INTEGER NOT NULL, train_size INTEGER NOT NULL, test_size INTEGER NOT NULL, accuracy REAL NOT NULL, macro_f1 REAL NOT NULL, confusion_matrix TEXT NOT NULL)''')
    return conn

def run_experiment():
    digits = load_digits()
    train, test = train_test_split(np.arange(len(digits.target)), test_size=0.2, random_state=SEED, stratify=digits.target)
    model = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64,), max_iter=400, random_state=SEED, early_stopping=True))
    model.fit(digits.data[train], digits.target[train])
    predictions = model.predict(digits.data[test])
    probabilities = model.predict_proba(digits.data[test])
    return {'dataset': 'scikit-learn digits (non-clinical)', 'model': 'MLP (64 hidden units)', 'seed': SEED, 'train_size': len(train), 'test_size': len(test), 'accuracy': float(accuracy_score(digits.target[test], predictions)), 'macro_f1': float(f1_score(digits.target[test], predictions, average='macro')), 'matrix': confusion_matrix(digits.target[test], predictions, labels=range(10)), 'images': digits.images[test], 'truth': digits.target[test], 'predictions': predictions, 'probabilities': probabilities, 'iterations': model.named_steps['mlpclassifier'].n_iter_, 'loss_curve': model.named_steps['mlpclassifier'].loss_curve_}

def save_experiment(result, path=DB_PATH):
    with connect(path) as conn:
        conn.execute('''INSERT INTO experiments (created_at,dataset,model,seed,train_size,test_size,accuracy,macro_f1,confusion_matrix) VALUES (?,?,?,?,?,?,?,?,?)''', (datetime.now(timezone.utc).isoformat(), result['dataset'], result['model'], result['seed'], result['train_size'], result['test_size'], result['accuracy'], result['macro_f1'], json.dumps(result['matrix'].tolist())))

def history(path=DB_PATH):
    with connect(path) as conn:
        return conn.execute('SELECT id, created_at, dataset, model, seed, train_size, test_size, accuracy, macro_f1 FROM experiments ORDER BY id DESC').fetchall()
