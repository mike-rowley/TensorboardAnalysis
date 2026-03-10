# TensorBoard Checkpoint Analyzer

A command-line tool that analyzes TensorBoard training logs to automatically identify the best epochs/steps for model testing.

## Features

- ✅ **Automatic best epoch detection** - Finds the epoch with lowest loss
- ✅ **Top 5 recommendations** - Lists the 5 best checkpoints to test
- ✅ **Stability analysis** - Calculates standard deviation, variance, and loss range
- ✅ **Trend detection** - Identifies if loss is still decreasing or plateauing
- ✅ **Overfitting warnings** - Detects when validation loss increases
- ✅ **Multi-run comparison** - Compare multiple training runs side-by-side
- ✅ **JSON output** - Pipe results to other tools or LLMs
- ✅ **Auto-discovery** - Find all TensorBoard logs in a directory tree

---

## Quick Start

### 1. Create Virtual Environment

```bash
# Navigate to the tool directory
cd /home/m/tbanalysis

# Create virtual environment
python3 -m venv venv

# Activate the virtual environment
# Linux/macOS:
source venv/bin/activate

# Windows (PowerShell):
.\venv\Scripts\Activate.ps1

# Windows (Command Prompt):
.\venv\Scripts\activate.bat
```

### 2. Install Dependencies

```bash
# With venv activated:
pip install -r requirements.txt
```

### 3. Run the Analyzer

```bash
# Analyze a single training run
python tb_analyze.py /path/to/tensorboard/logs

# Analyze and compare multiple runs
python tb_analyze.py /path/to/run1 /path/to/run2 --compare

# Output as JSON (for piping to other tools)
python tb_analyze.py /path/to/logs --json

# Save report to file
python tb_analyze.py /path/to/logs --output report.txt

# Auto-discover all TensorBoard logs in a directory
python tb_analyze.py --scan /parent/directory --compare
```

---

## Installation from Scratch

```bash
# Create directory
mkdir -p ~/tbanalysis
cd ~/tbanalysis

# Create virtual environment
python3 -m venv venv

# Activate
source venv/bin/activate  # Linux/macOS

# Install dependencies
pip install tbparse pandas tabulate

# Save requirements for reproducibility
pip freeze > requirements.txt

# Download the script (or copy tb_analyze.py here)
# cp /path/to/tb_analyze.py .

# Make executable
chmod +x tb_analyze.py

# Test it
python tb_analyze.py /path/to/your/tensorboard/logs
```

---

## Usage Examples

### Single Run Analysis

```bash
python tb_analyze.py /home/m/Simpsons/simpsons13-tb
```

**Output:**
```
============================================================
🏆 BEST EPOCH: 44 (loss = 0.034082)
============================================================

📁 Log directory: /home/m/Simpsons/simpsons13-tb
📊 Loss tag analyzed: loss/epoch
📈 Total Epochs: 50

📋 TOP 5 EPOCHS/STEPS:
╭─────────┬─────────┬────────────╮
│       # │  Epoch │       Loss │
├─────────┼─────────┼────────────┤
│       1 │      44 │   0.034082 │
│       2 │      39 │   0.034657 │
│       3 │       9 │   0.035049 │
│       4 │      24 │   0.035611 │
│       5 │      17 │   0.035891 │
╰─────────┴─────────┴────────────╯

✅ EPOCHS WITHIN 5% OF BEST (4 found):
   Epoch 9: 0.035049
   Epoch 24: 0.035611
   Epoch 39: 0.034657
   Epoch 44: 0.034082

📊 STABILITY METRICS:
   Standard Deviation: 0.002623
   Loss Range:         0.011322
   Coeff. of Var:      0.0675

📈 TREND ANALYSIS:
   End trend: increasing_or_plateau

💡 RECOMMENDATIONS:
   1. Test Epoch 44 first (best loss)
   2. Test Epoch 39 as backup
   3. Consider Epoch 9 for early checkpoint
   ✅ Low variance - training was stable, best epoch is reliable
```

### Compare Multiple Runs

```bash
python tb_analyze.py /home/m/Simpsons/simpsons12-tb /home/m/Simpsons/simpsons13-tb --compare
```

**Output:**
```
======================================================================
🔄 MULTI-RUN COMPARISON
======================================================================

╭────────────────────┬─────────────┬─────────────┬─────────────┬───────────────╮
│ Run                │   Best Iter │   Best Loss │   Std Dev   │   Good Epochs │
├────────────────────┼─────────────┼─────────────┼─────────────┼───────────────┤
│ simpsons12-tb      │          39 │   0.033367 │   0.0035     │            5  │
│ simpsons13-tb      │          44 │   0.034082 │   0.0026     │            4  │
╰────────────────────┴─────────────┴─────────────┴─────────────┴───────────────╯

🏆 BEST LOSS:
   simpsons12-tb - Epoch 39 (0.033367)

📊 MOST STABLE:
   simpsons13-tb - Std Dev 0.002623

📈 LOSS SPREAD:
   Difference: 0.000715 (2.14%)
   ✅ All runs achieved similar performance
```

### Auto-Discovery Mode

If you have many training runs organized in subdirectories:

```bash
# Find all TensorBoard logs under /notebooks/workspace/logs/
python tb_analyze.py --scan /notebooks/workspace/logs/ --compare
```

This will:
1. Search recursively for `events.out.tfevents.*` files
2. Identify parent directories as log folders
3. Analyze each one
4. Generate a comparison report

---

## Command Reference

| Argument | Description |
|----------|-------------|
| `log_dirs` | One or more paths to TensorBoard log directories |
| `--scan DIR` | Auto-discover all TB logs under this directory |
| `--json` | Output as JSON (for piping to other tools) |
| `--output FILE` | Save report to file instead of stdout |
| `--compare` | Generate comparison report for multiple runs |
| `--quiet, -q` | Suppress info messages |

---

## JSON Output Format

When using `--json`, the output is structured for programmatic consumption:

```json
{
  "log_dir": "/home/m/Simpsons/simpsons13-tb",
  "log_name": "simpsons13-tb",
  "loss_tag": "loss/epoch",
  "is_epoch_level": true,
  "total_iterations": 50,
  "best_iteration": 44,
  "best_loss": 0.034082,
  "mean_loss": 0.038861,
  "top_5": [
    {"iteration": 44, "loss": 0.034082},
    {"iteration": 39, "loss": 0.034657},
    {"iteration": 9, "loss": 0.035049},
    {"iteration": 24, "loss": 0.035611},
    {"iteration": 17, "loss": 0.035891}
  ],
  "within_5_pct": [
    {"iteration": 9, "loss": 0.035049},
    {"iteration": 24, "loss": 0.035611},
    {"iteration": 39, "loss": 0.034657},
    {"iteration": 44, "loss": 0.034082}
  ],
  "stability": {
    "std_dev": 0.002623,
    "range": 0.011322,
    "coeff_var": 0.0675
  },
  "trend": "increasing_or_plateau",
  "overfitting_detected": false,
  "analyzed_at": "2026-03-10T13:30:00"
}
```

This format is ideal for:
- Piping to LLM interpretation scripts
- CI/CD integration
- Programmatic checkpoint selection
- Building dashboards

---

## How It Works

1. **Load Data**: Uses `tbparse` to read TensorBoard event files into a pandas DataFrame
2. **Find Loss Tag**: Searches for `loss/epoch`, `validation/loss`, or any loss-related tag
3. **Extract Metrics**: Sorts by step/epoch, finds minimum, calculates statistics
4. **Detect Patterns**: Analyzes trend, stability, and potential overfitting
5. **Generate Report**: Formats results with tables and recommendations

---

## Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| `tbparse` | ≥0.0.1 | TensorBoard event file parser |
| `pandas` | ≥2.0.0 | Data manipulation and statistics |
| `tabulate` | ≥0.9.0 | Pretty table formatting |

Note: `tbparse` is currently in 0.0.x releases (not yet 1.0).

All dependencies are cross-platform and actively maintained.

---

## File Structure

```
/home/m/tbanalysis/
├── README.md           # This file
├── tb_analyze.py       # Main analysis script
├── requirements.txt    # Python dependencies
└── venv/              # Virtual environment (created by you)
```

---

## Piping to LLM (Future Enhancement)

The JSON output is designed for LLM integration:

```bash
# Generate JSON analysis
python tb_analyze.py /path/to/logs --json | \
  python llm_interpret.py --model glm-5:cloud

# Or with OpenAI API
python tb_analyze.py /path/to/logs --json | \
  python llm_interpret.py --provider openai --model gpt-4o
```

This separates concerns:
- **Deterministic analysis**: Pure Python (reproducible)
- **Interpretation**: LLM (natural language, recommendations)

---

## Troubleshooting

### "No loss tag found"

Your TensorBoard logs may use a different tag name. Check available tags:

```python
from tbparse import SummaryReader
reader = SummaryReader('/path/to/logs')
print(reader.scalars['tag'].unique())
```

Then modify the script's `priority_tags` list if needed.

### "Module not found"

Make sure the virtual environment is activated:

```bash
source venv/bin/activate
python tb_analyze.py --help
```

### Slow on large logs

For very large TensorBoard files, consider:
- Using `--json` and redirecting to file
- Running on a machine with more RAM
- Filtering to specific tags in the script

---

## License

MIT License - Free for personal and commercial use.

---

## Author

Generated for OpenClaw workspace - TensorBoard analysis automation.
