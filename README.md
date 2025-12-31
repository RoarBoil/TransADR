TransADR

This folder contains the minimal code needed to train and evaluate TransADR .

Structure
- `src/model.py`: TransADR encoder with MLM + ADR heads
- `src/data.py`: dataset utilities and type-id mapping
- `src/train.py`: training (optional MLM pretraining + supervised ADR training)
- `src/test.py`: evaluation on the test split

Requirements
- Python 3.9+
- torch
- numpy
- scikit-learn

Train
```bash
python src/train.py \
  --tokenizer artifacts/tokenizer.json \
  --train_npz artifacts/tokenized_train.npz \
  --val_npz artifacts/tokenized_val.npz \
  --test_npz artifacts/tokenized_test.npz \
  --train_csv ../data/1/cleandata/patient_safety_train.csv \
  --val_csv ../data/1/cleandata/patient_safety_val.csv \
  --test_csv ../data/1/cleandata/patient_safety_test.csv \
  --adr_vocab ../data/1/graph_out/vocab.json \
  --output_dir runs/mlm_run \
  --mlm_epochs 5 \
  --device cuda:0
```

Evaluate
```bash
python src/test.py \
  --tokenizer artifacts/tokenizer.json \
  --test_npz artifacts/tokenized_test.npz \
  --test_csv ../data/1/cleandata/patient_safety_test.csv \
  --adr_vocab ../data/1/graph_out/vocab.json \
  --checkpoint runs/mlm_run/best_model_YYYYMMDD_HHMMSS.pt \
  --device cuda:0
```
