# Hi, I'm SHZ (`shz1073-code`)

AI systems & multimodal algorithm engineer building **model-agnostic post-training RLVR algorithms**, **deterministic agent evaluation infrastructure**, and **causal inference-serving diagnostics**.

- Contact: [shz20221041073@gmail.com](mailto:shz20221041073@gmail.com)

---

## Evergreen AI Infra & Algorithm Portfolio

Four focused repositories, each answering one permanent engineering question independent of foundation-model churn:

| Repository | Permanent Question | Verified Highlights (Pure-CPU Runnable Out of the Box) |
|---|---|---|
| **[agent-eval-harness](https://github.com/shz1073-code/agent-eval-harness)** (`v0.5.0`) | *Can I trust this agent enough to release it?* | **Zero-dependency Python stdlib (`aeh`)**: anytime-valid betting e-process `SequentialReleaseGate` (SQLite WAL, WoR, 1,000-trial continuous-peeking audit FPR `0.011 <= 0.05`), Rogan-Gladen noisy-judge calibration & exact binomial power planner (`n=365 -> 710` at `TPR=TNR=0.90`), 3-mode `ReplayEngine` + 9 fault classes (`77.8% -> 0.0%` silent false completion on `interventional-x`), SHA-256 verified `RunLedger`/`ReleaseGate`, 4-layer `BadcaseFlywheel`, CN/EN AST leakage CI lint, SQLite WAL `LeaseQueue` |
| **[video-verifier-kit](https://github.com/shz1073-code/video-verifier-kit)** (`v0.5.0`) | *Can I trust the reward signal & gradient I am optimizing?* | **Pure-NumPy core (`vvkit`, optional `[video]` OpenCV)**: zero-pilot Rao-Blackwellized **`Inclusion-PG`** (`-52.6%` H1 / `-49.4%` real 2.98M `Qwen3.5-4B` LoRA exact score-Gram MSE below infeasible `OracleGamma-SN` at `G=16`, exhaustive $6^4=1,296$ parity `<5e-16`; LoRA 60-step dev F1 `0.3206`, `+5.44 pp` vs. SFT), honest `Online-EB` failure-boundary audit, arbitrary-`(K, M)` expected-logit calibration + ECE/Brier/AB-BA swap audit, unique-budget streaming `DR-GradInfluence` (`-60.5%` MSE) |
| **[vllm-multimodal-drift-lab](https://github.com/shz1073-code/vllm-multimodal-drift-lab)** (`v0.8.0`) | *Can I accelerate inference without silently changing behavior?* | **Serving stability lab (`mm-drift-lab`)**: single-factor `CausalDriftDissector`, confidence-bounded `StabilityRouter`, auto-HF-config (`--hf-config`) KV-cache & hybrid linear-state planner (GQA/Hybrid/MLA/MoE/VLM), pure-`asyncio` chunked/reasoning/Poisson SSE benchmarker, RTX 4090 `split_k=1` audit RPC, and real `Qwen3.5-4B` `2x3` causal dissection proving **FP32 vision + `b=4` LLM** (`+26.1%` speed, `0/64` flips) strictly Pareto-dominates BF16 (`3.1–4.7%` flips) & prefix-cache drift (`-75 pp`) |
| **[interventional-x](https://github.com/shz1073-code/interventional-x)** (`v8.0.0`) | *Can these mechanisms survive a difficult real-world application?* | **Flagship medical video & agent case study (`ix`)**: Evidence-Aware planner state machine (`77.8% -> 0.0%` silent false completion, `25% -> 75%` transient recovery), `31.9x` faster exact `two_stage_excl` submodular TAD decoder (`2.36x` locked-test `mAP@0.7`), unsupervised rig centering (`48.81%` Macro-F1 on unseen rigs at `0.74 GiB`), physical `ObservabilityGate` (blocking `55.86%` pixel-frozen clips), bilingual CJK RAG (`100%` Recall@3) |

Also see **[FreqDec-GWNet](https://github.com/shz1073-code/FreqDec-GWNet)** for real-time frequency-guided fluoroscopy guidewire segmentation (`87.14%` Dice, `77.44%` IoU, `8.64 ms` P50 latency).

---

## Verified Empirical Snapshots (`v8` Evergreen Release)

<p align="center">
  <a href="https://github.com/shz1073-code/video-verifier-kit">
    <img src="https://raw.githubusercontent.com/shz1073-code/video-verifier-kit/main/assets/v8_inclusion_pg_dominance.png" alt="Inclusion-PG Exact Score-Gram Dominance and Online RLVR" width="96%">
  </a>
</p>

<p align="center">
  <a href="https://github.com/shz1073-code/agent-eval-harness">
    <img src="https://raw.githubusercontent.com/shz1073-code/agent-eval-harness/main/assets/v8_agent_fault_attribution.png" alt="Deterministic ReplayEngine 9-Scenario Fault Attribution" width="48%">
  </a>
  &nbsp;
  <a href="https://github.com/shz1073-code/vllm-multimodal-drift-lab">
    <img src="https://raw.githubusercontent.com/shz1073-code/vllm-multimodal-drift-lab/main/assets/v8_serving_causal_dissection.png" alt="Real Qwen3.5-4B Precision x Batching Causal Serving Dissection" width="48%">
  </a>
</p>

---

## Stack

`Python` · `PyTorch` · `vLLM` · `Triton` · `PEFT / Hugging Face` · `asyncio` · `FastAPI` · `SQLite WAL` · `OpenCV` · `GitHub Actions`
