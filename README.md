<div align="center">

# Hi, I'm SHZ (`shz1073-code`)

**Multimodal LLM Application Algorithm & AI Agent Systems Engineer**
*Video Understanding · Single-GPU vLLM Serving · Zero-Leakage Evaluation · Medical AI Systems*

[![Email](https://img.shields.io/badge/Email-shz20221041073%40gmail.com-EA4335?logo=gmail&logoColor=white)](mailto:shz20221041073@gmail.com)
[![GitHub](https://img.shields.io/badge/GitHub-shz1073--code-181717?logo=github&logoColor=white)](https://github.com/shz1073-code)

</div>

---

### Focus Areas

- **Multimodal Video & Medical Perception**: Frozen-vision temporal heads, model-free physical observability gating, real-time fluoroscopy guidewire segmentation, and long-video sliding-window localization on single-GPU budgets.
- **High-Throughput VLM / LoRA Serving**: `vLLM AsyncLLM` serving on RTX 4090 (24 GB), Triton LoRA `split_k=1` kernel tuning & GPU buffer auditing, and 2x2 factorial attribution of continuous-batching vs. prefix-caching output drift.
- **Auditable AI Agent & Bilingual RAG Systems**: Evidence-grounded tool orchestration, zero-leakage CN/EN AST+prompt CI gates, paired Bootstrap / exact McNemar regression harnesses, and bilingual CJK bigram BM25 + RRF retrieval.

---

### Selected Open-Source Repositories

| Repository | Focus | Verified Engineering Highlights |
|---|---|---|
| **[interventional-x](https://github.com/shz1073-code/interventional-x)** | **Flagship Multimodal Video & Medical Agent Harness** | Physical pixel `ObservabilityGate` (55.86% frozen-clip audit), `0.74 GiB` frozen-vision `H1-MLP-Diff` (**48.81%** unseen-rig Macro-F1 (`p=1.41e-4` vs baseline, vs. 4B LoRA 23.26%), ActionFormer-lite **24.09% / 10.35%** `mAP@0.3/@0.5` (`2.17x` jump)), bilingual Doc RAG (**100%** Doc Recall@3 / **98.21%** MRR@3), GRPO reward-hacking vs. Verifiable-DPO study, zero-leakage badcase closure, HTML trace explorer, SQLite Data/Eval Platforms & Release Gates, 111 pure-CPU CI tests |
| **[agent-eval-harness](https://github.com/shz1073-code/agent-eval-harness)** | **Zero-Dependency LLM & Agent Evaluation Library** | Immutable SHA-256 eval runs, paired 1000x cluster Bootstrap 95% CI & exact McNemar test, CN/EN AST+prompt test-set leakage CI linter, bilingual CJK bigram BM25/RRF CLI (`aeh`), SQLite `RunLedger`, declarative `ReleaseGate`, and contamination-safe `BadcaseFlywheel` |
| **[vllm-multimodal-drift-lab](https://github.com/shz1073-code/vllm-multimodal-drift-lab)** | **Single-GPU vLLM Multimodal LoRA & Drift Lab** | RTX 4090 `split_k=1` Triton LoRA configs + bit-exact GPU buffer audit RPC, 2x2 serving drift attribution (**prefix caching `-75 pp` vs. batching `-25 pp`**, peak `178.2 req/min` / `4.88x`), 34-point temporal Pareto & Soft-NMS `mAP@tIoU` |
| **[FreqDec-GWNet](https://github.com/shz1073-code/FreqDec-GWNet)** | **Real-Time Fluoroscopy Guidewire Segmentation** | Frequency-decomposed lightweight perception network for low-contrast X-ray guidewire segmentation (**87.14%** Dice, **77.44%** IoU, **8.64 ms** P50 read-to-output latency on fluoroscopy sequences) |

---

### Engineering Principles

- **Measure before fine-tuning**: Audit data observability, split leakage, and denominator skew before touching weights.
- **Reproducible by construction**: Every benchmark reports exact denominators, paired statistical significance (`Bootstrap 95% CI` / `McNemar p`), and honest negative results alongside wins.
- **CPU-testable GPU systems**: Keep serving guards, retrieval pipelines, statistical harnesses, and localization decoders 100% unit-tested in CI without requiring GPUs or proprietary weights.

---

### Tech Stack

`Python` · `PyTorch` · `vLLM` · `Triton` · `Hugging Face / PEFT` · `FastAPI` · `NumPy` · `OpenCV` · `GitHub Actions` · `Linux / CUDA`
