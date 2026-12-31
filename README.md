<div align="center">

<h1>ICLDuo: Dual-System Robotic In-Context Learning<br>via Human-to-Robot Video Translation</h1>

<p>
  Ziyu&nbsp;Wei<sup>1</sup>&emsp;
  Ziqin&nbsp;Wang<sup>1</sup>&emsp;
  Liyao&nbsp;Wang<sup>1</sup>&emsp;
  Yulu&nbsp;Gao<sup>1</sup>&emsp;
  Bo&nbsp;Wang<sup>2</sup>&emsp;
  Zhigang&nbsp;Li<sup>2</sup>&emsp;
  Si&nbsp;Liu<sup>1,&dagger;</sup>
</p>

<p>
  <sup>1</sup> Beihang University, Beijing, China&emsp;
  <sup>2</sup> Huawei Technologies Ltd., Beijing, China<br>
  <sub><sup>&dagger;</sup> Corresponding author</sub>
</p>

<p>
  <a href="https://arxiv.org/abs/2612.48670"><img src="https://img.shields.io/badge/arXiv-2612.48670-B31B1B.svg?logo=arxiv&amp;logoColor=white" alt="arXiv 2612.48670"></a>
  <a href="https://arxiv.org/pdf/2612.48670"><img src="https://img.shields.io/badge/Paper-PDF-EC1C24.svg" alt="Paper PDF"></a>
  <a href="#release-plan"><img src="https://img.shields.io/badge/Code-Coming_Soon-F58220.svg?logo=github&amp;logoColor=white" alt="Code Coming Soon"></a>
  <a href="#release-plan"><img src="https://img.shields.io/badge/Checkpoints-Coming_Soon-FFD21E.svg?logo=huggingface&amp;logoColor=black" alt="Checkpoints Coming Soon"></a>
  <a href="#license"><img src="https://img.shields.io/badge/License-TBA-3B82F6.svg" alt="License to be announced"></a>
</p>

<a href="assets/fig1.png"><img src="assets/fig1.png" width="100%" alt="Figure 1. ICLDuo translates a human demonstration into a robot reference video and uses live camera observations to predict actions. The charts compare success rates on RoboTwin and three real-world tasks."></a>

</div>

## Overview

**ICLDuo** lets a robot follow a task demonstrated in a human video. **ICLDuo-Brain** uses the robot’s initial view to translate the demonstration into a reference video for the current scene. **ICLDuo-Act** combines that reference with live observations to predict future video frames and action chunks.

The two modules learn from different data. Brain trains on human–robot video pairs, while Act trains on robot videos with recorded actions. In **SceneDuo**, several tasks share the same initial scene, so the robot must use the demonstration to identify the intended task.

On seven unseen RoboTwin tasks, ICLDuo achieves **60.05%** mean success, **13.10 percentage points** above the strongest baseline. On the real robot, it achieves **73.3%** on Selective Object Placement, **46.7%** on Drawing, and **66.7%** on Blocks Alignment.

## Release Plan

- [x] Paper on arXiv ([arXiv:2612.48670](https://arxiv.org/abs/2612.48670) · [PDF](https://arxiv.org/pdf/2612.48670))
- [ ] Training and inference code (*Coming Soon*)
- [ ] Pretrained ICLDuo-Brain and ICLDuo-Act checkpoints (*Coming Soon*)

## Citation

```bibtex
@misc{wei2026iclduo,
  title         = {{ICLDuo}: Dual-System Robotic In-Context Learning via Human-to-Robot Video Translation},
  author        = {Wei, Ziyu and Wang, Ziqin and Wang, Liyao and Gao, Yulu and Wang, Bo and Li, Zhigang and Liu, Si},
  year          = {2026},
  eprint        = {2612.48670},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.48670}
}
```

## License

We will publish the license terms for the code and checkpoints with their release.
