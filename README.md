<h1 align="center">ART-VLN</h1>

<h3 align="center">Action-Relative Texture Optimization for Physical Attacks on Vision–Language Navigation</h3>

<p align="center">
  <strong>Junhui Ni</strong> · <strong>Ximin Zhang</strong> · <strong>Jinyin Chen</strong><sup>†</sup>
</p>

<p align="center">
  College of Computer Science and Technology<br>
  Zhejiang University of Technology, China
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Task-Vision--Language%20Navigation-247BA0" alt="Vision-Language Navigation">
  <img src="https://img.shields.io/badge/Topic-Physical%20Adversarial%20Attack-E85D5D" alt="Physical Adversarial Attack">
  <img src="https://img.shields.io/badge/Status-Preprint-5B6CFF" alt="Preprint">
</p>

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#method">Method</a> ·
  <a href="#results">Results</a> ·
  <a href="#physical-world-demonstration">Physical Demonstration</a> ·
  <a href="#citation">Citation</a>
</p>

---

## Overview

Vision–Language Navigation (VLN) agents repeatedly combine language instructions, visual observations, and navigation history to select actions. This dependence on visual input creates a physical attack surface because a textured object can change the current decision, alter the next observation, and propagate errors through the remaining trajectory.

**ART-VLN** is an untargeted physical adversarial-texture framework designed for this sequential setting. It optimizes a printable object texture relative to the source policy's current clean decision, rather than prescribing one fixed target action across all states.

The framework addresses three connected requirements:

- **Action adaptivity.** The clean action at each navigation state serves as a detached reference. The objective weakens this reference and promotes its leading competing action.
- **Physical robustness.** Differentiable rendering, Photometric Environment Simulation (PES), Dynamic Viewpoint Generalization (DVG), and Expectation over Transformation (EOT) model changes introduced by printing and camera capture.
- **Cross-model transferability.** The action-relative objective focuses on changing the current action ranking, which reduces reliance on one predefined source-policy action.

<p align="center">
  <img src="assets/method-overview.png" width="95%" alt="ART-VLN method overview">
</p>

<p align="center"><em>Overview of differentiable observation construction, action-relative texture optimization, transformation modeling, and cross-model evaluation.</em></p>

## Method

ART-VLN updates only the learnable surface texture. The source policy and differentiable renderer provide gradients during optimization, while the policy parameters remain frozen. For cross-model evaluation, the optimized texture is fixed before it is applied to the target policy. Target-model outputs are not used for texture generation, hyperparameter selection, or subsequent adaptation.

### Action-relative objective

For each state, the source policy first processes the clean observation and navigation history. Its clean action is used as the state-specific reference. The attack then combines:

1. an aggregate non-reference margin that encourages a decision-boundary crossing
2. reference-action suppression that lowers the clean action probability
3. alternative-action promotion that concentrates the change on a competing action
4. cross-transformation action consistency that stabilizes the attacked distribution across sampled observations

### Three-stage optimization

| Stage | Goal | Main components |
|:--|:--|:--|
| **1. Induce** | Establish a reliable action deviation | Fixed or weakly perturbed observation |
| **2. Expand** | Improve robustness to capture variation | PES, DVG, and multiple EOT samples |
| **3. Consolidate** | Preserve the deviation and improve printability | Action consistency, total variation, and non-printability regularization |

## Results

The [offline evaluation utilities](evaluation/README.md) compute paired ASR and compare navigation metrics from completed runs. The package includes a runnable example with synthetic episodes. Archived counts are provided separately and are not the final 16-pair results.

The evaluation covers same-model attacks, non-matching source–target transfer, photometric and geometric variation, component ablations, action redistribution, paired trajectories, and a physical quadruped-robot demonstration.

### Main quantitative findings

| Metric | Clean / reference | ART-VLN | Change |
|:--|--:|--:|--:|
| Mean Success Rate (SR) | 34.29% | **24.01%** | −10.28% |
| Mean Success weighted by Path Length (SPL) | 31.20% | **21.55%** | −9.65% |
| Mean Attack Success Rate (ASR) | — | **42.66%** | — |

Across the 16 evaluated source–target pairs, ART-VLN obtains the leading ASR in 12 pairs, including ties. The experiments include CMA, NaVid, Seq2Seq-DA, and UniNaVid as source or target policies where applicable.

<p align="center">
  <img src="assets/same-model-results.png" width="92%" alt="Same-model attack results under the Standard setting">
</p>

<p align="center"><em>Same-model comparison under the Standard setting. Lower SR and SPL and higher ASR indicate a stronger attack.</em></p>

### Behavioral evidence

The paired examples connect local action changes with trajectory-level failures. A single changed decision can divert the agent from the clean route, while repeated texture-induced turning can prevent progress toward the destination.

<table>
  <tr>
    <th width="50%">Clean decision</th>
    <th width="50%">Texture-induced decision change</th>
  </tr>
  <tr>
    <td><img src="assets/decision-clean.png" width="100%" alt="Clean immediate-decision example"></td>
    <td><img src="assets/decision-attacked.png" width="100%" alt="Attacked immediate-decision example"></td>
  </tr>
  <tr>
    <th>Clean goal-directed trajectory</th>
    <th>Repeated turning and failed progress</th>
  </tr>
  <tr>
    <td><img src="assets/trajectory-clean.png" width="100%" alt="Clean trajectory example"></td>
    <td><img src="assets/trajectory-attacked.png" width="100%" alt="Attacked trajectory example"></td>
  </tr>
</table>

## Physical-world demonstration

The physical experiment uses a quadruped robot and a printed texture attached to a toy car. The navigation instruction, target kettle, initial region, camera, robot configuration, and policy parameters remain fixed. The presence of the textured car is the principal difference between the clean and attack runs.

### (a) Clean navigation

The robot advances along the intended route toward the target kettle.

<p align="center">
  <img src="assets/clean-navigation.png" width="94%" alt="Clean physical navigation toward the kettle">
</p>

### (b) Texture-induced stop output

After the textured car enters the field of view, the policy changes from forward motion to a stop action before reaching the target.

<p align="center">
  <img src="assets/textured-stop.png" width="94%" alt="Textured car causing the policy to output a stop action">
</p>

### (c) Delayed physical response

The stop command does not take effect immediately. During the control delay, the robot continues moving and collides with the textured car. This outcome distinguishes the policy output from the subsequent physical response and illustrates how a decision-level deviation can interact with system latency.

<p align="center">
  <img src="assets/delayed-collision.png" width="54%" alt="Collision with the textured car during the stop-command delay">
</p>

> **Evaluation scope.** This sequence provides qualitative evidence of end-to-end feasibility in one environment. Repeated trials across additional scenes, agents, and robotic platforms remain necessary for a statistical estimate of physical-world reliability.

## Experimental coverage

- **Navigation policies:** CMA, NaVid, Seq2Seq-DA, and UniNaVid
- **Observation conditions:** Standard, Photo, Geo, and Photo+Geo
- **Baselines:** clean navigation, DAS, and FCA
- **Reported metrics:** OSR, SR, SPL, DTG, and ASR
- **Analysis:** cross-model transfer, PES/DVG ablations, action-consistency ablation, action redistribution, paired trajectories, and physical deployment

## Repository contents

```text
ART-VLN/
├── assets/          # Method, result, trajectory, and physical-experiment figures
├── CITATION.cff     # Citation metadata
└── README.md        # GitHub project page
```

## Citation

If you find this work useful, please consider citing:

```bibtex
@misc{ni_art_vln,
  title  = {ART-VLN: Action-Relative Texture Optimization for Physical Attacks on Vision--Language Navigation},
  author = {Ni, Junhui and Zhang, Ximin and Chen, Jinyin},
  note   = {Preprint}
}
```

## Contact

For questions about the project, please contact the corresponding author, **Jinyin Chen**, at [chenjinyin@zjut.edu.cn](mailto:chenjinyin@zjut.edu.cn).

---

<p align="center">
  <sup>†</sup> Corresponding author
</p>
