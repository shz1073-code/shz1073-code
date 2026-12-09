# Hi, I'm SHZ (`shz1073-code`)

Multimodal LLM algorithm and AI systems engineer working on **video understanding**, **single-GPU vLLM serving**, **reliable agent evaluation**, and **real-time medical imaging**.

- Contact: [shz20221041073@gmail.com](mailto:shz20221041073@gmail.com)

---

## Open-Source Projects

| Project | What it solves | Highlights |
|---|---|---|
| **[interventional-x](https://github.com/shz1073-code/interventional-x)** | End-to-end fluoroscopy video understanding & grounded medical agent on one RTX 4090 | Unsupervised rig centering (**48.81%** unseen-rig F1 vs. 23.26% 4B LoRA), ActionFormer-lite (**24.09% / 10.35%** `mAP@0.3/@0.5`), bilingual RAG (**100%** Doc Recall@3), SQLite data/eval platforms, 111 CPU CI tests |
| **[agent-eval-harness](https://github.com/shz1073-code/agent-eval-harness)** | Zero-dependency Python library & CLI (`aeh`) for trustworthy LLM/Agent evaluation | Paired 1,000x Bootstrap CI & exact McNemar, CN/EN AST+prompt leakage CI lint, CJK bigram BM25/RRF, SQLite `RunLedger`, `ReleaseGate`, contamination-safe `BadcaseFlywheel` |
| **[vllm-multimodal-drift-lab](https://github.com/shz1073-code/vllm-multimodal-drift-lab)** | Auditing structured-output drift in single-GPU vLLM multimodal LoRA serving | RTX 4090 `split_k=1` Triton configs + GPU buffer RPC audit, 2x2 factorial attribution (**prefix caching `-75 pp` vs. batching `-25 pp`**, peak `178.2 req/min`), frozen-vision temporal tools |
| **[FreqDec-GWNet](https://github.com/shz1073-code/FreqDec-GWNet)** | Real-time low-contrast X-ray guidewire segmentation & motion decoupling | FAST-LiteNet + FFT channel gate + GRU/Mamba physiological state core (**87.14%** Dice, **77.44%** IoU, **8.64 ms** P50 latency) |

---

## Visual Snapshots

<p align="center">
  <a href="https://github.com/shz1073-code/interventional-x">
    <img src="https://raw.githubusercontent.com/shz1073-code/interventional-x/main/assets/system_architecture.png" alt="Interventional-X Architecture" width="94%">
  </a>
</p>

<p align="center">
  <a href="https://github.com/shz1073-code/vllm-multimodal-drift-lab">
    <img src="https://raw.githubusercontent.com/shz1073-code/vllm-multimodal-drift-lab/main/assets/serving_drift_2x2.png" alt="vLLM 2x2 Serving Drift" width="47%">
  </a>
  &nbsp;
  <a href="https://github.com/shz1073-code/agent-eval-harness">
    <img src="https://raw.githubusercontent.com/shz1073-code/agent-eval-harness/main/assets/eval_harness_overview.png" alt="Agent Eval Harness" width="47%">
  </a>
</p>

---

## Stack

`Python` · `PyTorch` · `vLLM` · `Triton` · `PEFT / Hugging Face` · `FastAPI` · `SQLite` · `OpenCV` · `GitHub Actions`
