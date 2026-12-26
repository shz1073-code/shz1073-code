# Hi, I'm SHZ (`shz1073-code`)

AI systems & multimodal algorithm engineer focusing on **Post-Training RLVR & Policy-Gradient Theory**, **Structured Long-Video Perception**, and **Single-GPU AI Serving / Eval Infra**.

- Contact: [shz20221041073@gmail.com](mailto:shz20221041073@gmail.com)

---

## Reusable AI Infra & Post-Training Suite

| Repository | Layer | Verified Capabilities (Pure-CPU Runnable Out of the Box) |
|---|---|---|
| **[video-verifier-kit](https://github.com/shz1073-code/video-verifier-kit)** | **Post-Training & RLVR** | CPU-first 3-tier video verifier funnel (`-52.8%` L2 GPU calls), Expected-Logit de-saturation (`52/72 -> 0/72`), AB/BA log-odds bias decomposition (`32.8×` positional dominance), exact verifier-gradient error propagation (`Full-BCE +0.816` vs `BT-Margin +0.567` cosine at identical 90% win rate), **`DR-GradInfluence`** selective auditing (`-10.7%` to `-19.4%` conditional MSE vs uniform), and strictly unbiased **`SN-RLOO` / `Gini-CovShrink-SN`** (`-19.6%` exact variance vs `SN-RLOO` at `G=16`) |
| **[vllm-multimodal-drift-lab](https://github.com/shz1073-code/vllm-multimodal-drift-lab)** | **Serving Infra** | Hybrid KV-cache & linear-state capacity planner (`kv-plan`), pure-`asyncio` OpenAI SSE TTFT/TPOT/ITL/Goodput benchmarker (`bench`), RTX 4090 `split_k=1` Triton LoRA audit RPC, 2x2 vLLM drift attribution (`-75 pp` prefix caching vs `-25 pp` batching, peak `178.2 req/min`), and 32-layer `Qwen3.5-4B` Transformers BF16 reference drift profile |
| **[agent-eval-harness](https://github.com/shz1073-code/agent-eval-harness)** | **Eval & Execution Infra** | Zero-dependency Python stdlib toolkit (`aeh`): SHA-256 verified `RunLedger` + fail-closed `ReleaseGate`, paired Bootstrap/McNemar, CN/EN AST leakage CI lint, 4-layer `BadcaseFlywheel` firewall, and crash-safe SQLite WAL `LeaseQueue` |

## Flagship Research & Applied Systems

| Repository | Domain | Verified Algorithmic Highlights |
|---|---|---|
| **[interventional-x](https://github.com/shz1073-code/interventional-x)** | Long-Video TAD, Multimodal RLVR & Medical Agent | **v6 3-Pillar Research**: exact finite-group LOO covariance decomposition & autoregressive EOS sequence oracles (`Length-Norm-GRPO cos = 0.914–0.919`), exact rational 3-threshold 1D interval-range operators (`{0.3, 0.5, 0.7}`) & CV-selected decoupled ordered-survival TAD (`cluster_dev` `mAP@0.3 32.14% [+1.50,+12.49]`, `mAP@0.5 19.54%`, `mAP@0.7 7.60%`; v5 locked `cluster_test` `2.36×` `mAP@0.7` over ActionFormer-lite), unsupervised rig centering (`48.81%`), bilingual RAG (`100%` Recall@3) |
| **[FreqDec-GWNet](https://github.com/shz1073-code/FreqDec-GWNet)** | Real-Time Medical Vision | FAST-LiteNet + FFT channel gate + GRU/Mamba physiological state core (`87.14%` Dice, `77.44%` IoU, `8.64 ms` P50 latency) |

---

## Visual Snapshots (v6 Research Suite)

<p align="center">
  <a href="https://github.com/shz1073-code/interventional-x">
    <img src="https://raw.githubusercontent.com/shz1073-code/interventional-x/main/assets/v6_p1_covshrink_and_seq_oracle.png" alt="Pillar 1 Covariance-Aware LOO Shrinkage and Autoregressive Sequence Oracles" width="96%">
  </a>
</p>

<p align="center">
  <a href="https://github.com/shz1073-code/interventional-x">
    <img src="https://raw.githubusercontent.com/shz1073-code/interventional-x/main/assets/v6_p2_tad_structured_dev.png" alt="Pillar 2 Decoupled Ordered-Survival and 3-Threshold Submodular TAD" width="48%">
  </a>
  &nbsp;
  <a href="https://github.com/shz1073-code/video-verifier-kit">
    <img src="https://raw.githubusercontent.com/shz1073-code/video-verifier-kit/main/assets/v6_p3_verifier_grad_and_qwen32l.png" alt="Pillar 3 Verifier Gradient Alignment and Qwen3.5-4B 32L Probe" width="48%">
  </a>
</p>

---

## Stack

`Python` · `PyTorch` · `vLLM` · `Triton` · `PEFT / Hugging Face` · `asyncio` · `FastAPI` · `SQLite WAL` · `OpenCV` · `GitHub Actions`
