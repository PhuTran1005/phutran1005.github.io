---
layout: home
permalink: /
title: "Tran Dinh Phu"
author_profile: true
redirect_from: 
  - /about/
  - /about.html
---

<section class="home-section home-intro" aria-labelledby="home-title" markdown="1">

<p class="home-eyebrow">Ph.D. Student &middot; KAIST</p>
<h1 id="home-title">{{ page.title }}</h1>

I am a Ph.D. student in Computer Science at the [Korea Advanced Institute of Science and Technology (KAIST)](https://www.kaist.ac.kr/en/), advised by Prof. [Daeyoung Kim](https://www.deal.kaist.ac.kr/members/director) in the [DEAL Lab](https://www.deal.kaist.ac.kr/). I received my M.S. in Computer Science from KAIST (Feb 2025) under the same advisor, and my B.E. in Control Engineering & Automation from the [Hanoi University of Science and Technology (HUST)](https://hust.edu.vn/en/) in 2022, graduating in the top 1% of my program.

My research centers on **low-level vision** — image & video super-resolution, restoration, and enhancement — and **efficient multimodal learning** — audio-visual understanding and reasoning. I build systems that see, restore, and understand visual content at scale.

<p class="home-contact">
  <a href="{{ site.cv_pdf | relative_url }}?v={{ site.cv_updated | remove: '-' }}"><strong>Curriculum Vitae (PDF)</strong></a>
  <a href="mailto:phutx2000@kaist.ac.kr">phutx2000@kaist.ac.kr</a>
  <a href="mailto:phutx2000@gmail.com">phutx2000@gmail.com</a>
</p>

</section>

<section class="home-section" aria-labelledby="research-interests" markdown="1">

## Research Interests

- **Image & Video Restoration / Enhancement** — efficient restoration architectures, diffusion-based generative super-resolution that addresses the trade-off between perceptual and fidelity quality, temporal consistency modeling, and foundation models for image and video enhancement.
- **Vision–Audio Multimodal Learning** — audio-visual question answering, long-form video understanding, multimodal reasoning, and agentic AI systems; parameter-efficient adaptation of foundation models, cross-modal representation learning, and scalable reasoning over long-horizon audio-video content.
- **Model Generalization & Regularization** — robust optimization with Sharpness-Aware Minimization (SAM), federated learning, and regularization techniques such as SWA for improving robustness, fairness, and training stability under limited data and compute budgets.
- **Emerging Research Directions** — post-training multimodal large language models (MLLMs) to improve reasoning on complex visual and multimodal tasks.

</section>

<section class="home-section home-news" aria-labelledby="news" markdown="1">

## News

<div class="home-section__scroll" tabindex="0" role="region" aria-label="News updates" markdown="1">

| Date | Update |
|---|---|
| **Dec 2026** | 🎉 [**FalOTS**](https://arxiv.org/abs/2612.12503) accepted at **ICLR 2027** |
| **2026** | 🎉 [**EnComp**](https://arxiv.org/abs/2603.09222) accepted at **AACL 2026 (Main, Oral)** |
| **Jun 2026** | 🎉 **FreqOrtho-SR** and **MedCAGD** accepted at **ECCV 2026** |
| **May 2026** | 🎉 **Efficient Encoder-Only Context Compression** accepted at **ICML 2026 Workshop** |
| **Feb 2026** | 🎉 **SAT** accepted at **CVPR 2026** |
| **2025** | 🏆 Awarded the **Hyundai Global Scholarship** for graduate study (5 slots/cycle) |
| **Jun 2025** | 🎉 [VSRM](https://arxiv.org/abs/2506.22762) accepted at **ICCV 2025** |
| **Feb 2025** | 🎓 Completed my **M.S. in Computer Science** at KAIST |
| **Dec 2024** | 🎉 [VieBookRead](https://arxiv.org/abs/2410.13305) accepted at **AAAI 2025** |
| **Jul 2024** | 🎉 [CPAT](https://arxiv.org/abs/2407.16232) accepted at **BMVC 2024** |

</div>

</section>

<section class="home-section home-publications" aria-labelledby="selected-publications" markdown="1">

## Selected Publications

<div class="home-section__scroll" tabindex="0" role="region" aria-label="Selected publications list" markdown="1">

Full list on [Google Scholar](https://scholar.google.com/citations?user=peeXHDYAAAAJ&hl=en) · [Semantic Scholar](https://www.semanticscholar.org/author/Dinh-Phu-Tran/2312396668) · [all publications](/publications/). <u>Underlined</u> = me; \* denotes equal contribution.

---

**FalOTS: Orthogonal Target-Aware SAM for Federated Active Learning Under Global Class Imbalance**<br>
<u>Dinh Phu Tran</u>, Seon Kwon Kim, Thao Do, Dam Hoang Phuong, Minh Son Hoang, Saad Wazir, Seungmin Yang, Daeyoung Kim<br>
Accepted at **ICLR 2027**<br>
![ICLR 2027](https://img.shields.io/badge/ICLR-2027-blue?style=flat-square)
[[arXiv](https://arxiv.org/abs/2612.12503)] [[Code](https://github.com/PhuTran1005/FalOTS)]

---

**EnComp: Lightweight Encoder-Only Context Compression for Retrieval-Augmented Question Answering**<br>
Thao Do, <u>Dinh Phu Tran</u>, An Vo, Seon Kwon Kim, Daeyoung Kim<br>
Accepted at **AACL 2026 (Main, Oral)**<br>
![AACL 2026](https://img.shields.io/badge/AACL-2026-blue?style=flat-square)
[[paper](https://arxiv.org/pdf/2603.09222)]

---

**SAT: Selective Aggregation Transformer for Image Super-Resolution**  
<u>Dinh Phu Tran</u>, Thao Do, Saad Wazir, Seongah Kim, Seon Kwon Kim, Daeyoung Kim  
*IEEE/CVF Conf. on Computer Vision and Pattern Recognition (**CVPR**), Findings Track*, 2026<br>
![CVPR 2026](https://img.shields.io/badge/CVPR-2026-blue?style=flat-square)

{% assign sat = site.publications | where: "permalink", "/publication/2026-06-01-sat" | first %}
{% include publication-links.html publication=sat %}

---

**FreqOrtho-SR: Frequency-Guided Orthogonal Expert Learning for Real-World Image Super-Resolution**  
Minh Son Hoang\*, <u>Dinh Phu Tran</u>\*, Quyen Nguyen Duc, Dam Hoang Phuong, Daeyoung Kim  
*European Conf. on Computer Vision (**ECCV**)*, 2026  
![ECCV 2026](https://img.shields.io/badge/ECCV-2026-blue?style=flat-square)

{% assign freqortho_sr = site.publications | where: "permalink", "/publication/2026-09-01-freqortho-sr" | first %}
{% include publication-links.html publication=freqortho_sr %}

---

**MedCAGD: Context-Aware Gated Decoder for Efficient Medical Image Segmentation**<br>
Saad Wazir, Patrick Vibild, <u>Dinh Phu Tran</u>, Seongah Kim, Daeyoung Kim  
*European Conf. on Computer Vision (**ECCV**)*, 2026  
![ECCV 2026](https://img.shields.io/badge/ECCV-2026-blue?style=flat-square)

{% assign medcagd = site.publications | where: "permalink", "/publication/2026-09-02-medcagd" | first %}
{% include publication-links.html publication=medcagd %}

---

**VSRM: A Robust Mamba-Based Framework for Video Super-Resolution**  
<u>Dinh Phu Tran</u>, Dao Duy Hung, Daeyoung Kim  
*International Conf. on Computer Vision (**ICCV**)*, 2025  
[![ICCV 2025](https://img.shields.io/badge/ICCV-2025-blue?style=flat-square)](https://openaccess.thecvf.com/content/ICCV2025/papers/Tran_VSRM_A_Robust_Mamba-Based_Framework_for_Video_Super-Resolution_ICCV_2025_paper.pdf)
[[paper](https://arxiv.org/pdf/2506.22762)] [[project page](/projects/vsrm/)]

---

**Reference-Based Post-OCR Processing with LLM for Precise Diacritic Text in Historical Document Recognition** (VieBookRead)  
Thao Do, <u>Dinh Phu Tran</u>, An Vo, Daeyoung Kim  
*AAAI Conf. on Artificial Intelligence (**AAAI**), Social Track*, 2025  
[![AAAI 2025](https://img.shields.io/badge/AAAI-2025-blue?style=flat-square)](https://ojs.aaai.org/index.php/AAAI/article/view/35012)
[[paper](https://arxiv.org/pdf/2410.13305)] [[code](https://github.com/thaodod/VieBookRead)]

---

**Channel-Partitioned Windowed Attention and Frequency Learning for Single Image Super-Resolution** (CPAT)  
<u>Dinh Phu Tran</u>, Dao Duy Hung, Daeyoung Kim  
*British Machine Vision Conference (**BMVC**)*, 2024  
[![BMVC 2024](https://img.shields.io/badge/BMVC-2024-blue?style=flat-square)](https://bmvc2024.org/proceedings/432/)
[[paper](https://arxiv.org/pdf/2407.16232)]

---

Also under review: *Knowing When to Answer: Adaptive Confidence Refinement for Reliable Audio-Visual Question Answering* and *TB-AVA: Text as a Semantic Bridge for Audio-Visual Parameter Efficient Finetuning*. Patent (under review): *Video Super-Resolution Technique Leveraging Spatial-Temporal Mamba Architecture*.

</div>

</section>

<section class="home-section home-honors" aria-labelledby="honors-awards" markdown="1">

## Honors & Awards {#honors-awards}

<div class="home-section__scroll" tabindex="0" role="region" aria-label="Honors and awards list" markdown="1">

- **Hyundai Global Scholarship** for graduate study (5 slots per admission cycle) — 2025–2029
- **KAIST Scholarship** for the Ph.D. program (full tuition & fees) — 2025–2029
- **KAIST Scholarship** for the M.S. program (full tuition & fees) — 2023–2025
- **Best Bachelor Thesis Award**, HUST — 2022
- **Scholarship Encouraging Study** (Level A, highest) — 2020–2021, 2021–2022
- **Nitori International Scholarship** — 2019–2020
- High school **valedictorian** — 2018

</div>

</section>

<section class="home-section" aria-labelledby="academic-service" markdown="1">

## Academic Service

**Conference Reviewer** — AAAI 2026–2027, CVPR 2026, ECCV 2026, ICML 2026, NeurIPS 2026

</section>

<section class="home-section" aria-labelledby="talks" markdown="1">

## Talks

{% assign cs632_2026 = site.talks | where: "permalink", "/talks/2026-cs632-super-resolution" | first %}

- **[KAIST, Fall 2026]** [{{ cs632_2026.title }}]({{ cs632_2026.permalink | relative_url }}) — CS632 *Embedded Operating Systems* · [Slides ({{ cs632_2026.slides_format }}, {{ cs632_2026.slides_size }})]({{ cs632_2026.slidesurl | relative_url }})
- **[KAIST, Fall 2025]** Invited talk at CS632 *Embedded Operating Systems* — Super-Resolution Applications

</section>

<section class="home-section" aria-labelledby="blog-posts" markdown="1">

## Blog Posts

- [Dynamic Window Transformers: Adapting Attention Across Scales and Shapes]({{ '/posts/2026/10/dynamic-window-transformers/' | relative_url }}) — *Oct 2026*
- [CSWin Transformer: How Cross-Shaped Windows Connect an Image]({{ '/posts/2026/10/cswin-transformer-cross-shaped-windows/' | relative_url }}) — *Oct 2026*
- [Sharpness-Aware Minimization for Computer Vision: From Loss Geometry to Practice]({{ '/posts/2026/10/sharpness-aware-minimization-computer-vision/' | relative_url }}) — *Oct 2026*
- [Gated DeltaNet and Gated DeltaNet-2: How Recurrent Models Edit Their Memory]({{ '/posts/2026/10/gated-deltanet-and-gated-deltanet-2/' | relative_url }}) — *Oct 2026*
- [Mamba in Computer Vision: From Selective State Spaces to Image and Video Restoration]({{ '/posts/2026/10/mamba-in-computer-vision/' | relative_url }}) — *Oct 2026*
- [Single Image Super-Resolution with Transformer-Based Architectures: A Deep Dive](/posts/2025/06/transformer-sisr/) — *Jun 2025*

</section>
