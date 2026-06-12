# ToSQL Fine-Tuning

This is a course project for fine-tuning **Qwen2.5-0.5B-Instruct** on a Text-to-SQL task. The project prepares natural-language/SQL pairs, fine-tunes a causal language model, evaluates generated SQL queries, and provides a simple Gradio Web UI for interactive SQL generation.

The goal is to make a small instruction-tuned model better at converting user questions into executable SQL statements.

## Features

- Converts natural-language questions into SQL queries.
- Prepares ChatML-style training and testing data from a larger raw JSON dataset.
- Uses TF-IDF and K-Means clustering to sample a balanced subset of the raw data.
- Fine-tunes Qwen2.5-0.5B-Instruct with Hugging Face Transformers.
- Uses Ray Train to run distributed CPU-based training workers.
- Saves intermediate checkpoints and a final model directory.
- Evaluates checkpoints with SQL syntax validity, exact semantic matching, and keyword-based partial matching.
- Provides a Gradio chat interface for testing the fine-tuned model.
- Supports saving Web UI conversations to local text files.

## Project Structure

```text
.
├── DataPrepare.ipynb      # Data loading, clustering-based sampling, and train/test JSON generation
├── FineTuning.py          # Qwen2.5 fine-tuning with Transformers Trainer and Ray Train
├── evaluate.py            # Checkpoint evaluation for generated SQL quality
├── Website.py             # Gradio Web UI for model interaction
├── Script.sh              # Helper script for running training and evaluation
├── train_messages.json    # Prepared training set, about 2,000 samples
├── test_messages.json     # Prepared test set, about 500 samples
├── Methods.txt            # Notes on three possible data-selection methods
├── Report.pdf             # Project report
├── PPT.pptx               # Project presentation
└── README.md
```

## Main Workflow

### 1. Data Preparation

`DataPrepare.ipynb` reads a large raw JSON dataset from:

```python
file_path = "/data/lab/dir/data.json"
```

The notebook processes up to 20,000 raw samples. Each raw sample contains fields such as:

- `question`
- `sql`
- `db_id`
- `sql_complexity`
- `question_style`
- `external_knowledge`
- `cot`

The notebook then:

1. Extracts the natural-language question text.
2. Converts questions into TF-IDF vectors.
3. Runs K-Means clustering with 20 clusters.
4. Samples data from each cluster to improve coverage of different query styles and domains.
5. Builds message-format training examples:

```json
[
  {"role": "user", "content": "Natural language question"},
  {"role": "assistant", "content": "SELECT ...;"}
]
```

The generated files are:

- `train_messages.json`: about 2,000 training examples
- `test_messages.json`: about 500 testing examples

## Algorithms and Methods

### Data Selection

`Methods.txt` discusses three data-selection strategies:

1. **Rule-based filtering**
   - Uses domain rules, text length, keywords, or other handcrafted conditions.
   - Useful for removing noisy or irrelevant samples.

2. **Clustering-based sampling**
   - Uses TF-IDF features and K-Means clustering.
   - Selects samples from different clusters so the final dataset covers more question patterns.
   - This is the strategy implemented in `DataPrepare.ipynb`.

3. **Uncertainty-based sampling**
   - Uses model prediction uncertainty, such as entropy, to select difficult samples.
   - Useful for focusing training on examples where the model is less confident.

### Fine-Tuning

`FineTuning.py` fine-tunes `Qwen2.5-0.5B-Instruct` as a causal language model.

Main training steps:

1. Load `train_messages.json`.
2. Convert each conversation into a question-SQL text pair.
3. Format each example with an instruction prompt:

```text
[INST] Convert the following natural language question into an SQL query: {question} [/INST]
{sql}
```

4. Tokenize the prompt and SQL output with a maximum sequence length of 512.
5. Use input IDs as labels for causal language modeling.
6. Train with `transformers.Trainer`.
7. Integrate the trainer with Ray Train for multi-worker CPU training.
8. Save checkpoints under `ray_result/Qwen2.5_Trainer`.
9. Save the final model under `final_model`.

Key training settings:

- Base model: `Qwen2.5-0.5B-Instruct`
- Epochs: 6
- Batch size per device: 1
- Gradient accumulation steps: 4
- Learning rate: 0.0005
- Weight decay: 0.01
- Optimizer: `adamw_torch`
- Ray workers: 4
- CPU execution: `use_gpu=False`

### Evaluation

`evaluate.py` evaluates one or more checkpoints on `test_messages.json`.

The script:

1. Loads validation examples.
2. Finds checkpoint directories under `ray_result/Qwen2.5_Trainer`.
3. Optionally evaluates a specific checkpoint.
4. Generates SQL with greedy decoding.
5. Extracts the SQL part from generated model output.
6. Computes evaluation metrics.

Evaluation metrics:

- **Parser syntax accuracy**: checks whether generated SQL can be parsed by `sqlparse`.
- **Semantic accuracy**: exact match after basic SQL normalization.
- **Partial accuracy**: compares SQL keywords such as `SELECT`, `FROM`, `WHERE`, `JOIN`, `GROUP BY`, `ORDER BY`, and `HAVING`; a sample counts as partially correct when keyword overlap is above 80%.

> Note: In the current script, the returned syntax metric key is `parser_syntax_accuracy`, while the final comparison table reads `eval_syntax_accuracy`. If you need the table to show syntax accuracy correctly, those key names should be aligned.

### Web UI

`Website.py` deploys the fine-tuned model with Gradio.

The Web UI supports:

- Chat-style Text-to-SQL interaction.
- Streaming model responses.
- Regenerating the last answer.
- Clearing chat history.
- Saving conversations to `saved_conversations/`.

By default, it launches at:

```text
http://127.0.0.1:8000
```

## Requirements

This project uses Python and the following major libraries:

- `transformers`
- `datasets`
- `torch`
- `ray`
- `evaluate`
- `numpy`
- `scikit-learn`
- `ijson`
- `sqlparse`
- `gradio`

Example installation:

```bash
pip install transformers datasets torch ray evaluate numpy scikit-learn ijson sqlparse gradio
```

## Usage

### 1. Prepare Data

Open and run:

```text
DataPrepare.ipynb
```

Before running it, update the raw dataset path:

```python
file_path = "/path/to/data.json"
```

If you use the provided `train_messages.json` and `test_messages.json`, this step is not required.

### 2. Fine-Tune the Model

Update paths in `FineTuning.py`:

```python
with open("/data/lab/Project2/train_messages.json", "r") as f:
local_model_path = "/data/lab/Project2/Qwen2.5-0.5B-Instruct"
```

Then run:

```bash
python FineTuning.py
```

Expected outputs:

```text
ray_result/Qwen2.5_Trainer/
final_model/
```

The base model files are not included in this repository because of their size. Download `Qwen2.5-0.5B-Instruct` separately and update the model path before training.

### 3. Evaluate Checkpoints

Update paths in `evaluate.py`:

```python
CHECKPOINT_DIR = "/path/to/ray_result/Qwen2.5_Trainer"
VALIDATION_FILE = "/path/to/test_messages.json"
ORIGINAL_MODEL_PATH = "/path/to/Qwen2.5-0.5B-Instruct"
```

Evaluate all checkpoints:

```bash
python evaluate.py
```

Evaluate a specific checkpoint:

```bash
python evaluate.py --checkpoint /path/to/checkpoint
```

Limit evaluation samples:

```bash
python evaluate.py --max_samples 100
```

### 4. Launch the Web UI

Update the final model path in `Website.py`:

```python
model_checkpoint_path = "/path/to/final_model"
```

Then run:

```bash
python Website.py
```

Open:

```text
http://127.0.0.1:8000
```

## Notes

- Several scripts currently contain absolute paths from the original server environment, such as `/data/lab/Project2/...`. Update them before running on another machine.
- The raw dataset and base model are not included in the repository.
- Checkpoints and `final_model/` are not included because they can be large.
- `Script.sh` is intended to run training and evaluation, but it currently references older filenames (`Q1_FineTuning.py` and `Q1_evaluate.py`). Update them to `FineTuning.py` and `evaluate.py` before using the script.
- This repository does not include a license file.

## Project Summary

This project implements a complete Text-to-SQL fine-tuning pipeline:

1. Build a representative training/test split with TF-IDF and K-Means clustering.
2. Fine-tune Qwen2.5-0.5B-Instruct using instruction-style prompts.
3. Evaluate generated SQL using syntax, exact-match, and keyword-overlap metrics.
4. Deploy the trained model through a lightweight Gradio interface.
