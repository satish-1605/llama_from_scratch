# LLaMA-Style Decoder-Only Language Model From Scratch

**An End-to-End PyTorch Implementation of a LLaMA-Style Large Language Model**

Building a decoder-only Transformer-based Large Language Model from scratch using PyTorch, covering model architecture, distributed pretraining, inference optimization, parameter-efficient fine-tuning, supervised fine-tuning, and preference optimization.

The primary objective of this project is to develop a practical and mathematical understanding of modern LLM architectures and training techniques by implementing their core components rather than relying entirely on existing high-level frameworks.

---

## 1. Project Overview

This project implements an educational LLaMA-style decoder-only language model from scratch.

It follows the complete lifecycle of an LLM:

- Transformer architecture design and implementation.
- Tokenization and pretraining dataset preparation.
- Causal language modeling and next-token prediction.
- GPU-based model training and checkpointing.
- Distributed Data Parallel (DDP) training.
- FlashAttention implementation and benchmarking.
- Autoregressive text generation and inference optimization.
- KV Cache and long-context extension using YaRN.
- LoRA and QLoRA parameter-efficient fine-tuning.
- Supervised Fine-Tuning (SFT).
- Reward modeling and preference optimization using RLHF/PPO and DPO.
- Model evaluation, ablation studies, and performance analysis.

The project emphasizes understanding the underlying mathematics, implementing the algorithms, validating them through tests, and documenting experimental results.

## 2. Project Objectives

The key objectives are:

1. Understand and implement the complete architecture of a modern decoder-only Transformer.
2. Build a functional language model using PyTorch without depending on a prebuilt LLM architecture.
3. Understand the mathematical foundations behind attention, normalization, positional embeddings, and language modeling.
4. Implement and experiment with distributed training and attention optimization.
5. Understand inference bottlenecks and implement KV caching and long-context techniques.
6. Implement LoRA and QLoRA for parameter-efficient fine-tuning.
7. Build an instruction-following model using Supervised Fine-Tuning.
8. Explore human preference alignment through RLHF/PPO and DPO.
9. Develop an end-to-end understanding of modern LLM post-training workflows.

## 3. Model Configuration

The project uses a compact educational LLaMA-style model designed to make implementation, experimentation, and debugging practical.

| Configuration | Value |
|---|---:|
| Architecture | Decoder-only Transformer |
| Model Parameters | ~21.7 Million |
| Number of Layers | 6 |
| Hidden Dimension | 384 |
| Attention Heads | 6 |
| Key-Value Heads | 2 |
| Head Dimension | 64 |
| Intermediate Dimension | 1024 |
| Vocabulary Size | 32,000 |
| Maximum Sequence Length | 512 |
| Normalization | RMSNorm |
| Positional Encoding | RoPE |
| Activation | SwiGLU |
| Attention | Grouped Query Attention (GQA) |
| Attention Bias | Disabled |
| MLP Bias | Disabled |
| Embeddings | Tied Input/Output Embeddings |
| Normalization Epsilon | 1e-5 |
| RoPE Theta | 10,000 |
| Tokenizer | TinyLlama Tokenizer |

**Note:** This is an educational implementation, not an attempt to reproduce the scale or performance of production LLaMA models.

## 4. Overall Development Strategy

The project follows a progressive implementation strategy.

### Step 1: Build the complete base architecture

Implement the fundamental components of a modern decoder-only Transformer:

- Token and positional embeddings.
- RMSNorm.
- Residual connections.
- Rotary Positional Embeddings (RoPE).
- Grouped Query Attention (GQA).
- Causal attention masking.
- SwiGLU feed-forward network.
- Transformer decoder blocks.

### Step 2: Make the model trainable

Develop the complete training infrastructure:

- Next-token prediction objective.
- Causal language modeling loss.
- Optimizer and learning-rate scheduler.
- Gradient clipping and accumulation.
- GPU training.
- Checkpoint saving and restoration.
- Validation and overfitting experiments.

### Step 3: Optimize and scale training

Introduce training performance optimizations:

- Distributed Data Parallel (DDP).
- FlashAttention.
- Multi-GPU training.
- Training throughput and performance benchmarking.
- FSDP concepts.

### Step 4: Pretrain the base model

Train the implemented model on the prepared TinyStories dataset.

Perform actual multi-GPU pretraining experiments and evaluate training and validation loss.

### Step 5: Optimize inference

Implement efficient autoregressive generation:

- Greedy and sampling-based generation.
- KV Cache.
- Cached versus non-cached inference comparison.
- YaRN-based long-context extension.
- Context-length benchmarking.

### Step 6: Post-training and alignment

Extend the pretrained model with modern post-training techniques:

- LoRA.
- QLoRA with NF4 quantization.
- Supervised Fine-Tuning.
- Reward Model training.
- RLHF/PPO.
- Direct Preference Optimization (DPO).

### Step 7: Evaluation and finalization

Compare the different model stages, document experiments, analyze limitations, and prepare the project for technical interviews and portfolio presentation.

---

## 5. Project Roadmap and Technical Documentation

All technical explanations, mathematical derivations, implementation details, and experimental documentation are maintained separately under the `DOCS/` directory.

Each phase below links to its corresponding technical documentation.

### Phase 1 — Model Architecture

**Tasks 1–12 | Building the complete Transformer architecture**

Implement the complete decoder-only LLM architecture.

| Task | Topic | Documentation |
|---|---|---|
| 01 | Project Configuration and Model Setup | [00 - Model Configuration](DOCS/Phase%201%20%E2%80%94%20Model%20Architecture/00_model_configuration.md) |
| 02 | Tokenization and Data | [01 - Tokenization and Data](DOCS/Phase%201%20%E2%80%94%20Model%20Architecture/01_tokenization_and_data.md) |
| 03 | Pretraining Dataset Preparation | [02 - Pretraining Dataset Preparation](DOCS/Phase%201%20%E2%80%94%20Model%20Architecture/02_pretraining_dataset_preparation.md) |
| 04 | Embeddings and LM Objective | [03 - Embeddings and LM Objective](DOCS/Phase%201%20%E2%80%94%20Model%20Architecture/03_embeddings_and_lm_objective.md) |
| 05 | Causal LM Loss | [04 - Causal LM Loss](DOCS/Phase%201%20%E2%80%94%20Model%20Architecture/04_causal_lm_loss.md) |
| 06 | RMSNorm, Residual Connections and Weight Initialization | [05 - RMSNorm and Residual Connections](DOCS/Phase%201%20%E2%80%94%20Model%20Architecture/05_RMSNorm_Residual_Connections_Weight_Initi.md) |
| 07 | Rotary Positional Embeddings | [06 - RoPE](DOCS/Phase%201%20%E2%80%94%20Model%20Architecture/06_RoPE_imp.md) |
| 08 | Multi-Head Attention | [07 - Multi-Head Attention](DOCS/Phase%201%20%E2%80%94%20Model%20Architecture/07_mha_attn.md) |
| 09 | Grouped Query Attention | [08 - GQA](DOCS/Phase%201%20%E2%80%94%20Model%20Architecture/08_GQA_imp.md) |
| 10 | Causal Masking and Attention Computation | [09 - Causal Attention](DOCS/Phase%201%20%E2%80%94%20Model%20Architecture/09_Causal_Masking_Attention_Comp.md) |
| 11 | SwiGLU Feed-Forward Network | [10 - SwiGLU](DOCS/Phase%201%20%E2%80%94%20Model%20Architecture/10_swiglu_ffn.md) |
| 12 | Transformer Block and Decoder Integration | [11 - Transformer Block](DOCS/Phase%201%20%E2%80%94%20Model%20Architecture/11_transformer_block.md) |
|  | Complete Decoder-Only LLM | [12 - Decoder-Only LLM](DOCS/Phase%201%20%E2%80%94%20Model%20Architecture/12_Decoder-Only_LLM.md) |

**Expected Output:** A complete, functional LLaMA-style decoder-only language model.

### Phase 2 — Training Infrastructure

**Tasks 13–17 | Making the model trainable and scalable**

| Task | Topic | Documentation |
|---|---|---|
| 13 | GPU Training Infrastructure | [13 - GPU Training](DOCS/Phase%202%20%E2%80%94%20Training%20Infrastructure/13_gpu_training.md) |
| 14 | Checkpointing and Validation | [14 - Checkpointing](DOCS/Phase%202%20%E2%80%94%20Training%20Infrastructure/14_Checkpointing.md) |
| 15 | Distributed Data Parallel | [15 - DDP](DOCS/Phase%202%20%E2%80%94%20Training%20Infrastructure/15_ddp.md) |
| 16 | FlashAttention | [16 - FlashAttention](DOCS/Phase%202%20%E2%80%94%20Training%20Infrastructure/16_flash_attn.md) |
| 17 | Full DDP Pretraining Experiments | [17 - DDP Pretraining](DOCS/Phase%202%20%E2%80%94%20Training%20Infrastructure/17_ddp_pretraining.md) |

**Expected Output:** A pretrained base language model with multi-GPU training support.

### Phase 3 — Inference Optimization

**Tasks 18–20 | Efficient autoregressive inference**

| Task | Topic | Documentation |
|---|---|---|
| 18 | Autoregressive Text Generation | [18 - Inference Optimization](DOCS/Phase%203%20%E2%80%94%20Inference%20Optimization/18_inference_optimization.md) |
| 19 | Key-Value Cache | [19 - KV Cache](DOCS/Phase%203%20%E2%80%94%20Inference%20Optimization/19_kv_cache.md) |
| 20 | YaRN and Long-Context Extension | [20 - YaRN](DOCS/Phase%203%20%E2%80%94%20Inference%20Optimization/20_YaRN.md) |

**Expected Output:** A pretrained model with optimized autoregressive inference and extended context capabilities.

### Phase 4 — Parameter-Efficient Fine-Tuning

**Tasks 21–23 | LoRA and QLoRA**

| Task | Topic | Documentation |
|---|---|---|
| 21 | LoRA Mathematics and Concepts | [21 - LoRA](DOCS/Phase%204%20%E2%80%94%20Parameter-Efficient%20Fine-Tuning/21_lora.md) |
| 22 | LoRA Implementation and Fine-Tuning | [22 - LoRA Implementation](DOCS/Phase%204%20%E2%80%94%20Parameter-Efficient%20Fine-Tuning/22_lora_implementation.md) |
| 23 | QLoRA and NF4 Quantization | [23 - QLoRA](DOCS/Phase%204%20%E2%80%94%20Parameter-Efficient%20Fine-Tuning/23_qlora.md) |

**Expected Output:** A pretrained model capable of parameter-efficient fine-tuning using LoRA and QLoRA.

### Phase 5 — Supervised Fine-Tuning

**Tasks 24–27 | Building an instruction-following model**

| Task | Topic | Documentation |
|---|---|---|
| 24 | SFT Dataset and Chat Templates | [24 - SFT](DOCS/Phase%205%20%E2%80%94%20Supervised%20Fine-Tuning/24_sft.md) |
| 25 | Assistant-Only Loss Masking | [25 - SFT Loss Masking](DOCS/Phase%205%20%E2%80%94%20Supervised%20Fine-Tuning/25_sft_lossmasking.md) |
| 26 | SFT Training and Evaluation | [26 - SFT Training and Evaluation](DOCS/Phase%205%20%E2%80%94%20Supervised%20Fine-Tuning/26_sft_train_eval.md) |
| 27 | SFT Checkpoint and Baseline Comparison | [27 - SFT Checkpoint](DOCS/Phase%205%20%E2%80%94%20Supervised%20Fine-Tuning/27_sft_checkpoint.md) |

**Expected Output:** An instruction-following model built through supervised fine-tuning.

### Phase 6 — Preference Optimization

**Tasks 28–31 | Reward modeling and alignment**

| Task | Topic | Documentation |
|---|---|---|
| 28 | Preference Dataset Preparation | [28 - Preference Dataset](DOCS/Phase%206%20%E2%80%94%20Preference%20Optimization/28_Preference_dataset_prep.md) |
| 29 | Reward Model Implementation | [29 - Reward Model](DOCS/Phase%206%20%E2%80%94%20Preference%20Optimization/29_reward_model.md) |
| 30 | RLHF and PPO | [30 - RLHF](DOCS/Phase%206%20%E2%80%94%20Preference%20Optimization/30_rlhf.md) |
| 31 | Direct Preference Optimization | [31 - DPO](DOCS/Phase%206%20%E2%80%94%20Preference%20Optimization/31_dpo.md) |

**Expected Output:** A preference-optimized model using reward-based and direct preference optimization approaches.

### Phase 7 — Advanced Topics and Finalization

**Tasks 32–34 | Evaluation, parallelism and portfolio finalization**

| Task | Topic | Documentation |
|---|---|---|
| 32 | Base vs LoRA vs SFT vs DPO Evaluation | [32 - Model Comparison and Ablation](DOCS/Phase%207%20%E2%80%94%20Advanced%20Topics%20and%20Finalization/32_base_lora_sft_dpo.md) |
| 33 | Advanced Parallelism Concepts | [33 - Parallelism](DOCS/Phase%207%20%E2%80%94%20Advanced%20Topics%20and%20Finalization/33_parallelism.md) |
| 34 | Architecture and Final Documentation | [34 - Architecture](DOCS/Phase%207%20%E2%80%94%20Advanced%20Topics%20and%20Finalization/34_architecture.md) |

Advanced topics include:

- Fully Sharded Data Parallel (FSDP).
- Tensor Parallelism.
- Pipeline Parallelism.
- Context Parallelism.
- Group Relative Policy Optimization (GRPO).

**Expected Output:** A fully documented LLM implementation with experiments, architectural diagrams, evaluation results, and interview preparation material.

---

## 6. Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning Framework | PyTorch |
| GPU Acceleration | CUDA |
| Distributed Training | PyTorch Distributed, DDP |
| Attention Optimization | SDPA, Triton, FlashAttention |
| Quantization | bitsandbytes, NF4 |
| Fine-Tuning | LoRA, QLoRA |
| Tokenization | SentencePiece |
| Data Processing | NumPy, PyTorch |
| Logging | Loguru |
| Testing | Pytest |
| Experiment Tracking | TensorBoard |
| Model Serialization | PyTorch Checkpoints, Safetensors |

## 7. Dataset and Pretraining

The initial pretraining experiments use the TinyStories dataset.

The dataset is tokenized using the TinyLlama tokenizer and processed into fixed-length sequences for causal language modeling.

The training pipeline supports:

- Training and validation splits.
- Dataset tokenization and packing.
- Next-token prediction.
- Batched training.
- Gradient accumulation.
- Validation loss and perplexity evaluation.
- Model checkpointing and restoration.

The dataset and model sizes are intentionally kept manageable to allow experimentation with architecture and training techniques on accessible GPU hardware.

## 8. Training and Experimental Setup

The project includes GPU-based experiments and distributed training.

Hardware used during experiments includes:

- NVIDIA RTX 4090 GPUs (multi-GPU DDP experiments).
- NVIDIA RTX A4000 (QLoRA implementation and validation).
- CPU environment for development and unit testing.

Experiments focus on:

- Training and validation loss.
- Model convergence.
- GPU memory utilization.
- Training throughput.
- Attention implementation performance.
- Cached versus non-cached inference.
- Context-length behavior.
- Fine-tuning parameter efficiency.
- Quantization correctness.

Experimental results are documented alongside the relevant implementation sections under `DOCS/`.

## 9. Key Implementation Highlights

The following components are implemented as part of this project:

**Architecture**
- LLaMA-style decoder-only Transformer.
- Grouped Query Attention.
- Rotary Positional Embeddings.
- RMSNorm.
- SwiGLU.
- Residual connections.
- Causal attention masking.

**Training**
- Custom causal language modeling training pipeline.
- Gradient accumulation and clipping.
- Checkpoint management.
- Distributed Data Parallel.
- FlashAttention experimentation.
- Multi-GPU pretraining.

**Inference**
- Autoregressive text generation.
- KV Cache implementation.
- YaRN-based context extension.
- Inference benchmarking.

**Post-Training**
- LoRA adapter injection.
- QLoRA with NF4 quantization.
- Supervised Fine-Tuning.
- Reward modeling.
- PPO/RLHF.
- DPO.

## 10. Project Structure

```text
LLAMA_STYLE_SCRATCH/
│
├── README.md
│
├── DOCS/
│   ├── Phase 1 — Model Architecture/
│   ├── Phase 2 — Training Infrastructure/
│   ├── Phase 3 — Inference Optimization/
│   ├── Phase 4 — Parameter-Efficient Fine-Tuning/
│   ├── Phase 5 — Supervised Fine-Tuning/
│   ├── Phase 6 — Preference Optimization/
│   └── Phase 7 — Advanced Topics and Finalization/
│
├── src/
│   ├── models/
│   ├── training/
│   ├── inference/
│   └── ...
│
├── tests/
│
├── configs/
│
├── scripts/
│
├── artifacts/
│
├── requirements.txt
│
└── ...
```

*Note: The directory structure above is a high-level representation. Refer to the repository for the complete implementation structure.*

## 11. Development Methodology

Each implementation milestone follows a consistent development workflow:

1. **Understand:** Study the mathematical foundations and underlying concepts.
2. **Implement:** Develop the component using PyTorch.
3. **Validate:** Write unit tests and integration tests.
4. **Experiment:** Run actual training, inference, or performance experiments.
5. **Document:** Record mathematical explanations, implementation decisions, results, and limitations.

The goal is not simply to make the model run, but to understand why each component exists, how it works, and what trade-offs it introduces.

## 12. Project Status

The project is being developed incrementally across seven phases.

Completed implementation milestones include:

- Base Transformer architecture.
- GPU training and checkpointing.
- Distributed Data Parallel implementation.
- FlashAttention experimentation.
- Multi-GPU pretraining.
- Autoregressive generation.
- KV Cache.
- YaRN and long-context experiments.
- LoRA implementation and fine-tuning.
- QLoRA implementation, quantization validation, and smoke training.

**Current development focus:** Completing QLoRA experimentation and moving into Supervised Fine-Tuning.

The remaining milestones include SFT, reward modeling, RLHF/PPO, DPO, model comparisons, and final project documentation.

## 13. Learning Outcomes

This project is designed to demonstrate practical understanding of:

- Transformer architecture and attention mechanisms.
- LLM pretraining fundamentals.
- PyTorch model implementation.
- GPU-based training and memory optimization.
- Distributed training with DDP.
- Attention optimization and inference acceleration.
- Parameter-efficient fine-tuning.
- Quantization and low-memory model training.
- Supervised fine-tuning.
- Preference optimization and alignment.
- LLM evaluation and experimentation.

## 14. Intended Audience

This project is particularly relevant to understanding the responsibilities and technical foundations of:

- LLM Research Engineer.
- Applied LLM Engineer.
- Post-Training Research Engineer.
- LLM Training Engineer.
- Machine Learning Research Engineer.

It serves as a practical learning and portfolio project demonstrating an end-to-end understanding of modern LLM development.

---

## 15. Final Goal

The ultimate goal is to build, train, optimize, and fine-tune a complete LLaMA-style decoder-only language model while developing a strong understanding of the mathematics, algorithms, engineering decisions, and trade-offs involved in modern LLM systems.

**Build from scratch. Understand the mathematics. Implement the algorithms. Validate through experiments. Document everything.**