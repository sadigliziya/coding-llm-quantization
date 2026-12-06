# What Quantization Costs in Small Coding LLMs

**How much does shrinking a coding LLM hurt it?** We tested four Qwen2.5-Coder models on code
correctness, code security and speed, with and without tools.

`Python` · `C++` · `FastAPI` · `Hugging Face Transformers` · `GPTQ` · `Kaggle GPUs`

## My contribution

This was a three-person project. I built the **accuracy evaluator**
([`accuracy_evaluator/`](accuracy_evaluator)), which measures whether LLM-generated code actually works:

- Runs generated Python and C++ in a subprocess with a timeout, against hidden tests
- Covers **6 benchmarks and 1,521 problems per model**: HumanEval, MBPP, their EvalPlus versions, and
  C++ from MultiPL-E
- Classifies how code fails (wrong answer, syntax error, runtime error, timeout, no code), not just how often
- Compares direct answers with an agentic mode where the model tests its own code first
- Runs offline against a mock server, with a unit test suite

### The bug that made every answer look correct

HumanEval's tests define a `check()` function but never call it, so our grader ran no tests and
**passed everything**. Checking known-correct solutions couldn't reveal this. I added the opposite check:
submit deliberately wrong code and require it to fail. It passed all 164 HumanEval problems, which exposed
the bug. I fixed the loader, reran the affected experiments, and kept both checks as regression tests.

## Results

![Bar chart: 4-bit quantization costs at most 0.8 points on Python benchmarks and 2.5 points on both C++ benchmarks](docs/quantization-cost.svg)

- **8-bit is effectively free:** 75.6% overall vs. 75.7% unquantized.
- **4-bit costs about one point overall,** mostly in C++.
- **Bigger and quantized beats smaller and full-precision:** the 32B 4-bit model reached 78.6%.
- **Self-testing isn't always better:** it helped slightly in C++, but cost the unquantized 7B model 12.2
  points on HumanEval, because it often described its solution without including the code.

<details>
<summary>Full accuracy results</summary>

pass@1 under greedy decoding:

| Benchmark | 7B unquantized | 7B 8-bit | 7B 4-bit | 32B 4-bit |
|---|---|---|---|---|
| HumanEval | 86.6% | 87.2% | 86.0% | 86.6% |
| HumanEval+ | 84.1% | 84.1% | 84.1% | 84.1% |
| MBPP | 82.1% | 82.1% | 81.3% | 87.5% |
| MBPP+ | 71.7% | 71.4% | 71.4% | 76.5% |
| HumanEval-C++ | 76.4% | 76.4% | 73.9% | 81.4% |
| MBPP-C++ | 67.0% | 66.8% | 64.5% | 68.0% |
| **Overall** | **75.7%** | **75.6%** | **74.5%** | **78.6%** |

</details>

## How it works

```mermaid
flowchart LR
    A["Accuracy evaluator<br/>(my part)"] -->|prompt| S["Inference server<br/>FastAPI"]
    B["Security evaluator"] -->|prompt| S
    S --> M["Qwen2.5-Coder<br/>7B / 32B, GPTQ"]
    S -->|generated code| A
    S -->|generated code| B
    A --> T["Hidden tests"]
    B --> V["Security scanners"]
```

## Try it

Requires Python 3.10+. No GPU or model needed:

```bash
pip install numpy
cd accuracy_evaluator
python3 run_demo.py
```

To evaluate a real model on a GPU, run `bash accuracy.sh <model-path>`. For Kaggle, see
[docs/KAGGLE.md](docs/KAGGLE.md).

## Team

| | Responsible for |
|---|---|
| Ziya Sadigli | Accuracy evaluation |
| Cansu Nur Kutlu | Security evaluation |
| Jost Große Perdekamp | Inference server, Kaggle setup, performance metrics |
