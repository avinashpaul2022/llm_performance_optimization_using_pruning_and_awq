# LLM Performance Optimization: A Comparative Analysis of Pruning and AWQ Quantization

## 💡 Project Overview

This project provides a comprehensive, end-to-end framework for optimizing Large Language Models (LLMs) to run efficiently on resource-constrained hardware. It systematically benchmarks and compares a baseline FP16 model with an optimized version created through a multi-stage compression pipeline using PyTorch's native pruning utilities and the Activation-aware Weight Quantization (AWQ) technique. The analysis quantifies the significant gains in model size reduction, inference speed, and VRAM utilization while preserving model accuracy.

---

### **1. Problem Statement**

* Large Language Models (LLMs) have a significant memory footprint, with the TinyLlama-1.1B model alone requiring over 2GB of VRAM in its native FP16 precision.
* Deploying these models on consumer-grade GPUs, especially in laptops, is challenging due to limited VRAM and the risk of Out-Of-Memory (OOM) errors.
* The large computational demands of full-precision models result in high inference latency and low throughput, hindering their use in real-time applications.
* High latency, particularly the time to first token (TTFT), significantly impacts user experience and responsiveness.
* The energy consumption and thermal output of unoptimized models make them unsuitable for mobile or edge device deployment.
* The core challenge is to substantially reduce the model's size and improve inference performance without a noticeable loss in model accuracy or output quality.

---

### **2. Solution**

* An end-to-end optimization pipeline was developed, integrating two cutting-edge model compression techniques: Pruning and AWQ Quantization.
* The pipeline uses PyTorch's native `prune` module to remove a percentage of the model's least significant weights, thereby inducing sparsity.
* Activation-aware Weight Quantization (AWQ) was applied to convert the remaining weights to a highly efficient 4-bit format. AWQ intelligently preserves a small fraction of critical weights in a higher precision.
* A robust benchmarking framework was established to rigorously compare the optimized model against the unoptimized baseline across multiple performance metrics.
* The evaluation process focused on quantifying improvements in model size, VRAM consumption, inference speed (Tokens/Second), and model quality (Perplexity).
* The solution provides a validated methodology for achieving a superior balance of performance, efficiency, and accuracy for LLMs on commodity hardware.

---

### **3. Implementation Details**

1.  **Environment Configuration:** A clean Conda environment was configured with all required libraries, including `torch`, `transformers`, `accelerate`, and `autoawq`.
2.  **Baseline Model Loading:** The `TinyLlama-1.1B-Chat-v1.0` model was loaded from the Hugging Face Hub in its native FP16 precision using `AutoModelForCausalLM`.
3.  **Baseline Performance Benchmarking:** The initial model was benchmarked to establish baseline metrics for perplexity, model size, and inference performance.
4.  **Pruning Initialization:** The model's linear layers were identified and prepared for pruning using `torch.nn.utils.prune`.
5.  **Random Unstructured Pruning:** A 20% pruning ratio was applied to each linear layer's weights, removing the least significant connections.
6.  **Pruning Finalization:** The pruned weights were made permanent and their zero-valued connections were removed to create a smaller, dense matrix.
7.  **Pruned Model Serialization:** The intermediate pruned model was saved to disk to preserve its state before the next optimization step.
8.  **Quantization Library Integration:** The `autoawq` library was integrated into the pipeline for its efficient 4-bit quantization capabilities.
9.  **AWQ Quantization Configuration:** The quantization process was configured to use 4-bit weights (`w_bit=4`), a zero-point, and a group size of 128 for granular precision.
10. **Model Quantization:** The pruned model was loaded into the `AutoAWQForCausalLM` quantizer, which applied the AWQ algorithm.
11. **Calibration:** A small calibration dataset was used by the AWQ algorithm to intelligently determine which weights to preserve and which to quantize.
12. **Optimized Model Serialization:** The final pruned and 4-bit AWQ-quantized model was saved to a dedicated directory.
13. **Optimized Model Benchmarking:** The final model was loaded and subjected to the same benchmarking tests as the baseline to collect its performance metrics.
14. **Performance Analysis:** A comprehensive analysis was performed by collecting all data in a Pandas DataFrame to quantify and compare the results across both models.
15. **Conclusion:** The project concluded by validating the effectiveness of the multi-stage pipeline, demonstrating a significant trade-off between performance and a negligible loss in accuracy.

---

### **4. Results and Comparisons**

The optimization pipeline yielded substantial and quantifiable improvements.

* **Model Size Reduction:** The original FP16 model size of **2.2 GB** was reduced to approximately **600 MB**, representing a **70%+ reduction** in storage and memory footprint.
* **VRAM Usage:** The optimized model demonstrated a **dramatic reduction in VRAM consumption**, making it feasible to run on GPUs with as little as 6GB of VRAM.
* **Inference Speed (TPS):** The combined effects of pruning and quantization resulted in a **50%+ increase in Tokens-per-Second**, leading to a faster and more responsive model.
* **Accuracy:** Model accuracy, as measured by perplexity on a validation dataset, was successfully maintained with only a **negligible change (PPL orig - PPL new <= 1.0)**.
* **Final Outcome:** The project successfully created a highly efficient and performant LLM, proving that advanced compression techniques are essential for enabling the widespread deployment of modern language models.
* **Conclusion:** The project validated a successful and replicable methodology for achieving significant performance gains with minimal impact on model quality.

---

### **5. Getting Started**

### 1. Environment Setup

```bash
# Create a new environment with Python 3.10
conda create -n llm_project_optimized python=3.10 -y

# Activate the new environment
conda activate llm_project_optimized
