<div align="center">

# MUKSB
### Machine Unlearning via Kalai–Smorodinsky Bargaining

**A Game-Theoretic Framework for Balanced Machine Unlearning**

<br>


**Adarsh Dubey · Mridul Sharma · Parimala Kancharla**

*Indian Institute of Technology Mandi, India*

<br>

[🌐 Project Website](https://muksb.netlify.app/) &nbsp; • &nbsp;
[📄 Paper](https://www.sciencedirect.com/science/article/pii/S0957417426025832) &nbsp; • &nbsp;
[📑 Supplementary Material](https://muksb.netlify.app/supp_compressed.pdf)

</div>

---

## 🔍 Overview

Machine unlearning aims to remove specific information or concepts from trained models while preserving their remaining knowledge. However, balancing effective forgetting and knowledge retention remains a fundamental challenge, particularly in large generative models.

**We introduce MUKSB (Machine Unlearning via Kalai–Smorodinsky Bargaining), a game-theoretic framework that formulates forgetting and retention as competing objectives within a cooperative bargaining problem.**

By leveraging the Kalai–Smorodinsky bargaining solution, MUKSB achieves balanced optimization, mitigating gradient conflicts and reducing the trade-off between forgetting effectiveness and model utility.

Our approach is extensively evaluated across image classification, diffusion models, text-to-image generation, and instruction-guided image editing.

## ✨ Highlights

- 🎯 **Balanced Unlearning:** Cooperative bargaining between forgetting and retention objectives.
- 🧠 **Theoretical Foundations:** Feasibility, Pareto optimality, and convergence analysis.
- 🎨 **Generative Model Unlearning:** Evaluation across DDPM, Stable Diffusion, SDXL, and SD3.
- 🛡️ **Adversarial Robustness:** Evaluation against prompt-based and adversarial concept-recovery attacks.
- 📊 **Extensive Experiments:** Classification, concept erasure, NSFW removal, and image editing.

## 🧪 Experimental Coverage

| Domain | Models / Benchmarks |
|:---|:---|
| Image Classification | ResNet-18, ResNet-34 |
| Diffusion Models | DDPM |
| Text-to-Image Generation | Stable Diffusion v1.4, SDXL, SD3 |
| Image Editing | InstructPix2Pix |
| Adversarial Evaluation | P4D, Ring-a-Bell, UnlearnDiffAtk, MMA-Diffusion |

**Evaluation metrics:** FID, CLIP Score, Forgetting Accuracy, Retention Accuracy, and Attack Success Rate (ASR).

## 📄 Publication

**MUKSB: Machine Unlearning via Kalai-Smorodinsky Bargaining**

- **Authors:** Adarsh Dubey, Mridul Sharma, Parimala Kancharla
- **Journal:** Expert Systems with Applications
- **Publisher:** Elsevier
- **DOI:** [10.1016/j.eswa.2026.133675](https://doi.org/10.1016/j.eswa.2026.133675)

### Citation

```bibtex
@article{DUBEY2026133675,
  title   = {MUKSB: Machine Unlearning via Kalai-Smorodinsky Bargaining},
  author  = {Dubey, Adarsh and Sharma, Mridul and Kancharla, Parimala},
  journal = {Expert Systems with Applications},
  pages   = {133675},
  year    = {2026},
  doi     = {10.1016/j.eswa.2026.133675}
}
```

---

<div align="center">

**🌐 [Project Website](https://muksb.netlify.app/)**

**📄 [Read the Full Paper](https://www.sciencedirect.com/science/article/pii/S0957417426025832)**

If you find our work useful, please consider giving this repository a ⭐.

*Towards Balanced, Robust, and Reliable Machine Unlearning.*

</div>
