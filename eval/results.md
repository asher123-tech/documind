# DocuMind Evaluation Results

- **Dataset:** `eval/questions.json` (42 answerable, 10 unanswerable)
- **Top-K:** `5`
- **Generation + LLM-as-Judge:** Enabled (`gemini-3.1-flash-lite`)

| Retrieval Mode | Hit Rate@5 | MRR@5 | Faithfulness (Judge) | Correct "I don't know" Rate |
| --- | ---: | ---: | ---: | ---: |
| `vector` | 85.7% | 0.569 | 97.0% (33/42 answered) | 100.0% |
| `bm25` | 88.1% | 0.633 | 97.0% (33/42 answered) | 100.0% |
| `hybrid` | 92.9% | 0.620 | 97.2% (36/42 answered) | 100.0% |
| `hybrid_rerank` | 92.9% | 0.767 | 100.0% (36/42 answered) | 100.0% |

![DocuMind Retrieval and Generation Evaluation](results_chart.png)
