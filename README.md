# Hi, I'm SHZ (`shz1073-code`)

AI systems & multimodal algorithm engineer focusing on **AI Infrastructure** (single-GPU LLM/VLM serving, verifiable eval/execution infra, post-training RL & verifiers) and **long-video understanding**.

- Contact: [shz20221041073@gmail.com](mailto:shz20221041073@gmail.com)

---

## Reusable AI Infra Suite

| Repository | Infra Layer | What it solves (pure-CPU runnable out of the box) |
|---|---|---|
| **[vllm-multimodal-drift-lab](https://github.com/shz1073-code/vllm-multimodal-drift-lab)** | **Serving Infra** | Hybrid KV-cache & linear-state capacity planner (`kv-plan`), pure-`asyncio` OpenAI SSE TTFT/TPOT/ITL/Goodput benchmarker (`bench`), RTX 4090 `split_k=1` Triton LoRA audit RPC, and 2x2 drift attribution (**prefix caching `-75 pp` vs. batching `-25 pp`**, peak `178.2 req/min`) |
| **[agent-eval-harness](https://github.com/shz1073-code/agent-eval-harness)** | **Eval & Execution Infra** | Zero-dependency Python stdlib toolkit (`aeh`): SHA-256 verified `RunLedger` + fail-closed `ReleaseGate`, paired 1,000x Bootstrap CI & exact McNemar, CN/EN AST leakage CI lint, 4-layer `BadcaseFlywheel` firewall, and crash-safe SQLite WAL `LeaseQueue` |
| **[video-verifier-kit](https://github.com/shz1073-code/video-verifier-kit)** | **Post-Training & RLVR Infra** | CPU-first 3-tier video quality funnel (**-52.8%** L2 GPU calls), zero-cost Expected-Logit VLM de-saturation (`52/72 -> 0/72`), AB/BA position-bias swap audit, GRPO diagnostics, and closed-form strictly unbiased **`SN-RLOO`** policy-gradient estimator (**-33.9% to -41.1%** gradient variance, **-58%** cross-seed SD) |

## Flagship Research & Applied Systems

| Repository | Domain | Verified Algorithmic Highlights |
|---|---|---|
| **[interventional-x](https://github.com/shz1073-code/interventional-x)** | Long-Video TAD, Multimodal RL & Medical Agent | **Zero-param Quality-Anchored Submodular Temporal Decoding** (**2.36× `mAP@0.7`** over ActionFormer-lite `[+0.24, +4.80]`; **`+0.47 pp [+0.08, +1.06]` `mAP@0.7` & `+7.26 pp` AR** over matched Full-Grid Soft-NMS on locked test), exact 1D interval-range prefix-sum operator, **SN-RLOO** exact-oracle gradient study, unsupervised rig centering (**48.81%** unseen-rig F1), bilingual RAG (**100%** Recall@3), 113 CPU CI tests |
| **[FreqDec-GWNet](https://github.com/shz1073-code/FreqDec-GWNet)** | Real-Time Medical Vision | FAST-LiteNet + FFT channel gate + GRU/Mamba physiological state core (**87.14%** Dice, **77.44%** IoU, **8.64 ms** P50 latency) |

---

## Visual Snapshots

<p align="center">
  <a href="https://github.com/shz1073-code/interventional-x">
    <img src="https://raw.githubusercontent.com/shz1073-code/interventional-x/main/assets/tad_v5_submodular_benchmark.png" alt="Zero-Param Quality-Anchored Submodular Temporal Detection Benchmark" width="96%">
  </a>
</p>

<p align="center">
  <a href="https://github.com/shz1073-code/video-verifier-kit">
    <img src="https://raw.githubusercontent.com/shz1073-code/video-verifier-kit/main/assets/gated_pg_oracle_sn_rloo.png" alt="Exact-Oracle Gated Policy Gradient Variance and SN-RLOO" width="48%">
  </a>
  &nbsp;
  <a href="https://github.com/shz1073-code/vllm-multimodal-drift-lab">
    <img src="https://raw.githubusercontent.com/shz1073-code/vllm-multimodal-drift-lab/main/assets/serving_kv_budget_comparison.png" alt="Single-GPU Hybrid KV Capacity Planner" width="48%">
  </a>
</p>

---

## Stack

`Python` · `PyTorch` · `vLLM` · `Triton` · `PEFT / Hugging Face` · `asyncio` · `FastAPI` · `SQLite WAL` · `OpenCV` · `GitHub Actions`
