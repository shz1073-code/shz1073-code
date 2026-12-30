# Hi, I'm SHZ (`shz1073-code`)

AI systems & multimodal algorithm engineer building **model-agnostic post-training RLVR algorithms**, **deterministic agent evaluation infrastructure**, and **causal inference-serving diagnostics**.

- Contact: [shz20221041073@gmail.com](mailto:shz20221041073@gmail.com)

## Projects

| Repository | V10 highlights |
|---|---|
| [agent-eval-harness](https://github.com/shz1073-code/agent-eval-harness) `v0.7.0` | Standard-library abstention and OTLP export. At a 5% target and n=100, simulated CRC risk was 2.95% at 84.4% answer coverage. |
| [video-verifier-kit](https://github.com/shz1073-code/video-verifier-kit) `v0.7.0` | On 192 Qwen3.5-4B LoRA clips at G=4, logit-shifted WOR-HT cut weighted gradient MSE by 79.8% versus shifted iid inclusion. |
| [vllm-multimodal-drift-lab](https://github.com/shz1073-code/vllm-multimodal-drift-lab) `v1.0.0` | RTX 4090 margin routing on 64 held-out unpadded clips reached 12.72 clips/s with 1 flip. Static FP32 vision reached 10.11 with none. |
| [interventional-x](https://github.com/shz1073-code/interventional-x) `v8.0.0` | Medical-video research case study covering action recognition, evidence verification, agent fault recovery and temporal localization. |

Also see **[FreqDec-GWNet](https://github.com/shz1073-code/FreqDec-GWNet)** for real-time frequency-guided fluoroscopy guidewire segmentation (`87.14%` Dice, `77.44%` IoU, `8.64 ms` P50 latency).

## V10 measurements

[![Sampling without replacement and gradient error](https://raw.githubusercontent.com/shz1073-code/video-verifier-kit/main/assets/v10_wor_gumbel_pg.png)](https://github.com/shz1073-code/video-verifier-kit)

[![Answer coverage and risk under distribution shift](https://raw.githubusercontent.com/shz1073-code/agent-eval-harness/main/assets/v10_conformal_otel.png)](https://github.com/shz1073-code/agent-eval-harness)

[![Adaptive precision and seven-model capacity estimates](https://raw.githubusercontent.com/shz1073-code/vllm-multimodal-drift-lab/main/assets/v10_adaptive_precision.png)](https://github.com/shz1073-code/vllm-multimodal-drift-lab)

## Stack

`Python` · `PyTorch` · `vLLM` · `Triton` · `PEFT / Hugging Face` · `asyncio` · `FastAPI` · `SQLite WAL` · `OpenCV` · `GitHub Actions`
