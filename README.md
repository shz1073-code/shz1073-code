# Hi, I'm SHZ (`shz1073-code`)

AI systems & multimodal algorithm engineer focusing on **Post-Training RLVR & Policy-Gradient Theory**, **Structured Long-Video Perception**, and **Single-GPU AI Serving / Eval Infra**.

- Contact: [shz20221041073@gmail.com](mailto:shz20221041073@gmail.com)

---

## Reusable AI Infra & Post-Training Suite

| Repository | Layer | Verified Capabilities (Pure-CPU Runnable Out of the Box) |
|---|---|---|
| **[video-verifier-kit](https://github.com/shz1073-code/video-verifier-kit)** | **Post-Training & RLVR** | CPU-first 3-tier video verifier funnel (`-52.8%` L2 GPU calls), Expected-Logit de-saturation (`52/72 -> 0/72`), AB/BA log-odds bias audit, exact verifier-gradient risk (`Full-BCE +0.816` vs `BT-Margin +0.567` cosine at 90% win rate), prospective **`Gini-CovShrink-SN`** (`-52.1%` to `-20.3%` exact MSE on 2.98M-param `Qwen3.5-4B` LoRA across `G=2..16`), and strict unique-budget streaming **`DR-GradInfluence`** (`-60.5%` block MSE vs uniform, 10 seeds) |
| **[vllm-multimodal-drift-lab](https://github.com/shz1073-code/vllm-multimodal-drift-lab)** | **Serving Infra** | Hybrid KV-cache & linear-state capacity planner (`kv-plan`), pure-`asyncio` OpenAI SSE TTFT/TPOT/ITL/Goodput benchmarker (`bench`), RTX 4090 `split_k=1` Triton LoRA audit RPC, 2x2 vLLM drift attribution (`-75 pp` prefix caching vs `-25 pp` batching, peak `178.2 req/min`), and `Qwen3.5-4B` single-factor causal drift dissection (vision batching `10.44%` vs LM `4.84%–5.13%`, FP32 vision `-391×` embedding drift, full-FP32 closure `0.0005%–0.0034%`) |
| **[agent-eval-harness](https://github.com/shz1073-code/agent-eval-harness)** | **Eval & Execution Infra** | Zero-dependency Python stdlib toolkit (`aeh`): SHA-256 verified `RunLedger` + fail-closed `ReleaseGate`, paired Bootstrap/McNemar, CN/EN AST leakage CI lint, 4-layer `BadcaseFlywheel` firewall, and crash-safe SQLite WAL `LeaseQueue` |

## Flagship Research & Applied Systems

| Repository | Domain | Verified Algorithmic Highlights |
|---|---|---|
| **[interventional-x](https://github.com/shz1073-code/interventional-x)** | Long-Video TAD, Multimodal RLVR & Medical Agent | **v7 Research Suite**: 16-cell factorial TAD with exact multilabel conditional Bayes survival & power-weighted submodular decoding (`+2.32 pp mAP@0.3`, `+2.89 pp GT50` main effect; exploratory dev `34.38% mAP@0.3`, `67.33% Macro-AR`, `305/402 GT50`, `-70%` dups, 6/7 gates, `cluster_test` locked; v5 locked test `2.36×` `mAP@0.7`), exact 2.98M-param LoRA score Gram (`-52%` to `-20%` MSE) & streaming DR (`-60.5%` MSE), Qwen3.5-4B causal drift dissection, unsupervised rig centering (`48.81%`), bilingual RAG (`100%` Recall@3) |
| **[FreqDec-GWNet](https://github.com/shz1073-code/FreqDec-GWNet)** | Real-Time Medical Vision | FAST-LiteNet + FFT channel gate + GRU/Mamba physiological state core (`87.14%` Dice, `77.44%` IoU, `8.64 ms` P50 latency) |

---

## Visual Snapshots (v7 Research Suite)

<p align="center">
  <a href="https://github.com/shz1073-code/interventional-x">
    <img src="https://raw.githubusercontent.com/shz1073-code/interventional-x/main/assets/v7_tad_factorial_and_dev.png" alt="V7-1 TAD 16-Cell Factorial and Exploratory Dev Tradeoff" width="96%">
  </a>
</p>

<p align="center">
  <a href="https://github.com/shz1073-code/video-verifier-kit">
    <img src="https://raw.githubusercontent.com/shz1073-code/video-verifier-kit/main/assets/v7_lora_rlvr_and_unique_dr.png" alt="V7-2 Exact 2.98M-Param LoRA Gram Risk and Unique-Budget Streaming DR" width="48%">
  </a>
  &nbsp;
  <a href="https://github.com/shz1073-code/vllm-multimodal-drift-lab">
    <img src="https://raw.githubusercontent.com/shz1073-code/vllm-multimodal-drift-lab/main/assets/v7_qwen_hybrid_drift_causal.png" alt="V7-3 Qwen3.5-4B Single-Factor Causal Drift Dissection" width="48%">
  </a>
</p>

---

## Stack

`Python` · `PyTorch` · `vLLM` · `Triton` · `PEFT / Hugging Face` · `asyncio` · `FastAPI` · `SQLite WAL` · `OpenCV` · `GitHub Actions`
