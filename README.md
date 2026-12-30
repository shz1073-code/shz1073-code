# Hi, I'm SHZ (`shz1073-code`)

AI systems & multimodal algorithm engineer building **model-agnostic post-training RLVR algorithms**, **deterministic agent evaluation infrastructure**, and **causal inference-serving diagnostics**.

- Contact: [shz20221041073@gmail.com](mailto:shz20221041073@gmail.com)

## Projects

| Repository | V9 highlights |
|---|---|
| [agent-eval-harness](https://github.com/shz1073-code/agent-eval-harness) `v0.6.0` | Standard-library MCP replay and drift monitoring. With a threshold of 100, E-SR averaged 125.6 steps to a false alarm and 22.1 steps to detect an abrupt 15 pp drop in simulation. |
| [video-verifier-kit](https://github.com/shz1073-code/video-verifier-kit) `v0.6.0` | On 192 Qwen3.5-4B LoRA development clips at G=16, the logit shift reduced weighted sparse gradient MSE by 60.5% vs OracleGamma-SN and ordinal graded MSE by 90.1% vs RLOO. |
| [vllm-multimodal-drift-lab](https://github.com/shz1073-code/vllm-multimodal-drift-lab) `v0.9.0` | On 64 RTX 4090 development clips, FP32 vision reduced top-1 flips from 4 to 0 against the batch-one reference. Throughput fell from 13.61 to 10.02 clips/s and peak allocation rose 637.8 MiB. |
| [interventional-x](https://github.com/shz1073-code/interventional-x) `v8.0.0` | Medical-video research case study covering action recognition, evidence verification, agent fault recovery and temporal localization. |

Also see **[FreqDec-GWNet](https://github.com/shz1073-code/FreqDec-GWNet)** for real-time frequency-guided fluoroscopy guidewire segmentation (`87.14%` Dice, `77.44%` IoU, `8.64 ms` P50 latency).

## V9 measurements

[![Gradient error and temperature exploration](https://raw.githubusercontent.com/shz1073-code/video-verifier-kit/main/assets/v9_generalized_inclusion_pg.png)](https://github.com/shz1073-code/video-verifier-kit)

[![Drift detection delays and MCP replay](https://raw.githubusercontent.com/shz1073-code/agent-eval-harness/main/assets/v9_mcp_and_edetector.png)](https://github.com/shz1073-code/agent-eval-harness)

[![Vision precision, throughput and GPU memory](https://raw.githubusercontent.com/shz1073-code/vllm-multimodal-drift-lab/main/assets/v9_fp32_vision_guard.png)](https://github.com/shz1073-code/vllm-multimodal-drift-lab)

## Stack

`Python` · `PyTorch` · `vLLM` · `Triton` · `PEFT / Hugging Face` · `asyncio` · `FastAPI` · `SQLite WAL` · `OpenCV` · `GitHub Actions`
