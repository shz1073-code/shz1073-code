# Hi, I'm SHZ (`shz1073-code`)

AI systems & multimodal algorithm engineer focusing on **AI Infrastructure** (single-GPU LLM/VLM serving, verifiable evaluation & execution tooling, post-training reward diagnostics) and **video understanding**.

- Contact: [shz20221041073@gmail.com](mailto:shz20221041073@gmail.com)

---

## Reusable AI Infra Suite

| Repository | Infra Layer | What it solves (all pure-CPU runnable out of the box) |
|---|---|---|
| **[vllm-multimodal-drift-lab](https://github.com/shz1073-code/vllm-multimodal-drift-lab)** | **Serving Infra** | Hybrid KV-cache & linear-state capacity planner (`kv-plan`), pure-`asyncio` OpenAI SSE TTFT/TPOT/ITL/Goodput benchmarker (`bench`), RTX 4090 `split_k=1` Triton LoRA audit RPC, and 2x2 drift attribution (**prefix caching `-75 pp` vs. batching `-25 pp`**, peak `178.2 req/min`) |
| **[agent-eval-harness](https://github.com/shz1073-code/agent-eval-harness)** | **Eval & Execution Infra** | Zero-dependency Python stdlib toolkit (`aeh`): SHA-256 verified `RunLedger` + fail-closed `ReleaseGate`, paired 1,000x Bootstrap CI & exact McNemar, CN/EN AST leakage CI lint, 4-layer `BadcaseFlywheel` firewall, and crash-safe SQLite WAL `LeaseQueue` |
| **[video-verifier-kit](https://github.com/shz1073-code/video-verifier-kit)** | **Post-Training Verifier Infra** | CPU-first 3-tier video quality funnel (**-52.8%** L2 GPU calls), zero-cost softmax Expected-Logit de-saturation (`52/72 -> 0/72` ties), AB/BA position-bias swap audit, GRPO advantage leakage diagnostics, and strict `mine -> eval` `Pointwise-BCE` vs. `BT-Margin-HN` calibration (`vvkit`) |

## Flagship Research & Applied Systems

| Repository | Domain | Highlights |
|---|---|---|
| **[interventional-x](https://github.com/shz1073-code/interventional-x)** | Multimodal Video & Medical Agent | Unsupervised rig centering (**48.81%** unseen-rig F1 vs. 23.26% 4B LoRA), ActionFormer-lite (**24.09% / 10.35%** `mAP@0.3/@0.5`), bilingual RAG (**100%** Doc Recall@3), SQLite data/eval platforms, 111 CPU CI tests |
| **[FreqDec-GWNet](https://github.com/shz1073-code/FreqDec-GWNet)** | Real-Time Medical Vision | FAST-LiteNet + FFT channel gate + GRU/Mamba physiological state core (**87.14%** Dice, **77.44%** IoU, **8.64 ms** P50 latency) |

---

## Visual Snapshots

<p align="center">
  <a href="https://github.com/shz1073-code/video-verifier-kit">
    <img src="https://raw.githubusercontent.com/shz1073-code/video-verifier-kit/main/assets/video_verifier_v2_benchmark.png" alt="Video Verifier 5-Arm Ablation and GRPO Geometry" width="96%">
  </a>
</p>

<p align="center">
  <a href="https://github.com/shz1073-code/vllm-multimodal-drift-lab">
    <img src="https://raw.githubusercontent.com/shz1073-code/vllm-multimodal-drift-lab/main/assets/serving_kv_budget_comparison.png" alt="Single-GPU Hybrid KV Capacity Planner" width="48%">
  </a>
  &nbsp;
  <a href="https://github.com/shz1073-code/agent-eval-harness">
    <img src="https://raw.githubusercontent.com/shz1073-code/agent-eval-harness/main/assets/agent_eval_infra_v04.png" alt="Agent Eval Harness v0.4.0 Infra" width="48%">
  </a>
</p>

---

## Stack

`Python` · `PyTorch` · `vLLM` · `Triton` · `PEFT / Hugging Face` · `asyncio` · `FastAPI` · `SQLite WAL` · `OpenCV` · `GitHub Actions`
