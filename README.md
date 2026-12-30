<div align="center">
  <h1>ICLDuo: Dual-System Robotic In-Context Learning<br>via Human-to-Robot Video Translation</h1>
  <p>
    Ziyu Wei<sup>1</sup>,
    Ziqin Wang<sup>1</sup>,
    Liyao Wang<sup>1</sup>,
    Yulu Gao<sup>1</sup>,
    Zhigang Li<sup>2</sup>,
    Bo Wang<sup>2,†</sup>,
    and Si Liu<sup>1,†</sup>
  </p>
  <p><sup>1</sup> Beihang University &nbsp;·&nbsp; <sup>2</sup> Huawei Technologies Ltd.<br>
  <sup>†</sup> Corresponding authors</p>
  <p>
    <img alt="Code coming soon" src="https://img.shields.io/badge/Code-Coming%20Soon-F58220?logo=github">
    <img alt="Checkpoints coming soon" src="https://img.shields.io/badge/Checkpoints-Coming%20Soon-FFD21E?logo=huggingface&amp;logoColor=black">
  </p>
</div>

## Overview

ICLDuo lets robots learn a task from a human video demonstration at test time. **ICLDuo-Brain** translates the demonstration into a robot reference video adapted to the robot's current scene. **ICLDuo-Act** follows that reference and uses live observations to predict future video frames and action chunks.

The two modules can train on different sources of supervision. Brain learns from human–robot video pairs, while Act learns from robot videos with recorded actions. We also introduce **SceneDuo**, a dataset in which different tasks share the same initial scene. The shared scenes encourage the model to infer the intended task from the demonstration.

## Release status

- [ ] Training and inference code · **Coming Soon**
- [ ] Pretrained checkpoints · **Coming Soon**
