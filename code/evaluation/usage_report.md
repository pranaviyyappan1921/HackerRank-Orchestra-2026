# Token Usage and Cost Report

Generated from the final full-dataset agent run (plus VLM creative media indexing) that produced `output.csv`.

- **Requests processed:** 500
- **Inference backend:** Local Ollama (`http://127.0.0.1:11434`, zero API fee)
- **Total model calls:** 918
- **Total input tokens:** 1,829,066
- **Total output tokens:** 272,758
- **Total tokens:** 2,101,824
- **Average tokens per request:** 4,203.65
- **Estimated total cost (USD):** $0.0000
- **Estimated cost per request (USD):** $0.000000
- **Total model inference time (s):** 22,501.94

## Per-Model Breakdown

| Provider | Model | Calls | Input Tokens | Output Tokens | Total Tokens | Avg Tokens/Req | Est. Cost (USD) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ollama | `qwen2.5:7b` | 838 | 1,733,706 | 259,239 | 1,992,945 | 3,985.89 | $0.0000 |
| ollama | `qwen2.5vl:3b` | 80 | 95,360 | 13,519 | 108,879 | 217.76 | $0.0000 |
| **Total** | **All Models** | **918** | **1,829,066** | **272,758** | **2,101,824** | **4,203.65** | **$0.0000** |

## Evaluator Model Usage (Separate Post-Run Audit)

| Provider | Model | Calls | Input Tokens | Output Tokens | Total Tokens | Est. Cost (USD) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ollama | `llama3.2:3b` | 500 | 261,416 | 22,465 | 283,881 | $0.0000 |
| **Total** | **Evaluator** | **500** | **261,416** | **22,465** | **283,881** | **$0.0000** |
