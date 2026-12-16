<p align="center">
  <img src="assets/casia-mais-drl.png" width="500" alt="CASIA · State Key Laboratory of Multimodal Artificial Intelligence Systems (SKL-MAIS) · DRL CASIA">
</p>

<h1 align="center">TrustLoco: Robust Quadrupedal Parkour<br>via Trust-Aware Vision-Proprioception Fusion</h1>

<p align="center">
  <a href="https://shengqianchen.github.io/TrustLoco/media/outdoor.mp4"><img src="assets/trustloco.webp" width="100%" alt="TrustLoco · AAAI 2027 Main Technical Track. Unitree Go2-W on the 500 m outdoor route. Watch the field trial."></a>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.23745"><img src="assets/links/paper.svg" alt="Paper on arXiv" height="40"></a>
  <a href="https://shengqianchen.github.io/TrustLoco/"><img src="assets/links/project.svg" alt="Project page" height="40"></a>
  <a href="#robot-trials"><img src="assets/links/trials.svg" alt="Robot trials" height="40"></a>
  <a href="#quick-start"><img src="assets/links/start.svg" alt="Quick start" height="40"></a>
  <a href="#citation"><img src="assets/links/cite.svg" alt="Citation" height="40"></a>
</p>

**TrustLoco** combines trusted depth cues with proprioception to anticipate terrain before contact. When no depth patch is trusted, the same policy relies on proprioception to keep climbing.

> In [real-world trials (Figure 4)](https://shengqianchen.github.io/TrustLoco/#hardware), the Unitree Go2-W climbed a **0.80 m platform with 95% success** under global degradation and crossed a **0.90 m gap with 85% success** under local degradation. Each condition was tested in 20 independent trials.

## Robot trials

<table>
  <tr>
    <td align="center" valign="top" width="33%">
      <a href="https://shengqianchen.github.io/TrustLoco/media/clean.mp4"><img src="assets/trials/clear.webp" alt="Go2-W climbs the marked platform with an unobstructed camera." width="360"></a>
      <br><strong>0.80 m platform</strong>
      <br><a href="https://shengqianchen.github.io/TrustLoco/media/clean.mp4">Clean</a>
    </td>
    <td align="center" valign="top" width="33%">
      <a href="https://shengqianchen.github.io/TrustLoco/media/partial.mp4"><img src="assets/trials/gap.webp" alt="Go2-W jumps the gap with foliage obstructing part of the camera." width="360"></a>
      <br><strong>0.90 m gap</strong>
      <br><a href="https://shengqianchen.github.io/TrustLoco/media/partial.mp4">Locally degraded</a>
    </td>
    <td align="center" valign="top" width="33%">
      <a href="https://shengqianchen.github.io/TrustLoco/media/platform.mp4"><img src="assets/trials/platform.webp" alt="Go2-W climbs onto the platform with the camera covered." width="360"></a>
      <br><strong>0.80 m platform</strong>
      <br><a href="https://shengqianchen.github.io/TrustLoco/media/platform.mp4">Globally degraded</a>
    </td>
  </tr>
  <tr>
    <td align="center" valign="top" width="33%">
      <a href="https://shengqianchen.github.io/TrustLoco/media/stairs.mp4"><img src="assets/trials/stairs.webp" alt="Go2-W ascends a flight of stairs with all depth patches masked." width="360"></a>
      <br><strong>Staircase</strong>
      <br><a href="https://shengqianchen.github.io/TrustLoco/media/stairs.mp4">Globally degraded</a>
    </td>
    <td align="center" valign="top" width="33%">
      <a href="https://shengqianchen.github.io/TrustLoco/media/outdoor.mp4#t=4.8"><img src="assets/trials/grass.webp" alt="Go2-W moves through dense grass, shown at three times the recorded speed." width="360"></a>
      <br><strong>Tall grass</strong>
      <br><a href="https://shengqianchen.github.io/TrustLoco/media/outdoor.mp4#t=4.8">Playback · 3×</a>
    </td>
    <td align="center" valign="top" width="33%">
      <a href="https://shengqianchen.github.io/TrustLoco/media/outdoor.mp4#t=14"><img src="assets/trials/rock.webp" alt="Go2-W climbs and descends a rock at the recorded speed." width="360"></a>
      <br><strong>0.65 m rock</strong>
      <br><a href="https://shengqianchen.github.io/TrustLoco/media/outdoor.mp4#t=14">Playback · 1×</a>
    </td>
  </tr>
</table>

[**Watch outdoor excerpts ↗**](https://shengqianchen.github.io/TrustLoco/media/outdoor.mp4) · In the deployment shown in Figure 6, the Go2-W covered approximately **500 m in 12 minutes** without retraining or manual controller switching. The route included tall grass, wet soil, rubberized pavement, stairs and a 0.65 m rock under changing light.

## Paper highlights

- **Visual Trust Estimator (VTE).** The patch memory bank compares each region with clean features from the same image position. The autoencoder checks the whole frame using reconstruction and gradient errors.
- **Trust-Conditioned Fusion (TCF).** Attention combines trusted depth patches with proprioceptive history. When VTE rejects every patch, attention uses only proprioceptive features.
- **Student-Centric Teacher–Student training (SC-TS).** The student learns in every simulated environment. The shared actor gradually shifts from teacher features to student features, and the scan encoder is then frozen.

### When does the robot need depth?

[Table 1](https://shengqianchen.github.io/TrustLoco/#courses) compares the same policy with and without visual input on three simulated courses. With all depth patches masked (**TrustLoco (GD)**), gap success fell from **98.9% to 0.0%**, while step success changed from **99.4% to 99.3%**.

<a href="https://shengqianchen.github.io/TrustLoco/#courses"><img src="assets/courses.svg" width="100%" alt="Simulated course success for TrustLoco versus TrustLoco (GD), with every depth patch masked in GD. Gap 98.9% versus 0.0%, step 99.4% versus 99.3%, staircase 92.4% versus 98.0%."></a>

<p align="center">
  <a href="https://shengqianchen.github.io/TrustLoco/#corruption">Depth corruption results</a> &nbsp;·&nbsp;
  <a href="https://shengqianchen.github.io/TrustLoco/#hardware">Hardware results</a> &nbsp;·&nbsp;
  <a href="https://shengqianchen.github.io/TrustLoco/#framework">Interactive architecture</a>
</p>

<details>
<summary><strong>Training and inference (Figure 2)</strong></summary>

[![Training and inference architecture](assets/framework.png)](https://shengqianchen.github.io/TrustLoco/#framework)

</details>

## Quick start

### Training

```bash
python -m trustloco train --out runs/go2w --seed 0
```

## Citation

**AAAI 2027 · Main Technical Track** &nbsp;·&nbsp; [arXiv:2612.23745](https://arxiv.org/abs/2612.23745) &nbsp;·&nbsp; [BibTeX file](https://shengqianchen.github.io/TrustLoco/trustloco.bib)

Shengqian Chen<sup>&#42;†</sup>, Zijie Zhao<sup>&#42;</sup>, Jifan Liu<sup>&#42;</sup>, Xiaoxu Wang, En Wang, Zhonghong Ye, Yuanheng Zhu<sup>‡</sup>, Dongbin Zhao<sup>‡</sup>, Guoxiong Wu, Chenfei Wang, Yifei Zhan

<sup>&#42;</sup> Equal contribution &nbsp;·&nbsp; <sup>†</sup> Project leader &nbsp;·&nbsp; <sup>‡</sup> Corresponding authors

```bibtex
@inproceedings{chen2027trustloco,
  title     = {{TrustLoco}: Robust Quadrupedal Parkour via Trust-Aware Vision-Proprioception Fusion},
  author    = {Chen, Shengqian and Zhao, Zijie and Liu, Jifan and Wang, Xiaoxu and Wang, En and Ye, Zhonghong and Zhu, Yuanheng and Zhao, Dongbin and Wu, Guoxiong and Wang, Chenfei and Zhan, Yifei},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027},
  eprint    = {2612.23745},
  archivePrefix = {arXiv},
  primaryClass = {cs.RO},
  url       = {https://arxiv.org/abs/2612.23745}
}
```

## License and acknowledgments

TrustLoco’s training code builds on the Concurrent Teacher–Student (CTS) implementation in [wty-yy/go2_rl_lab](https://github.com/wty-yy/go2_rl_lab), available on its [Isaac Gym branch](https://github.com/wty-yy/go2_rl_lab/tree/gym). We also thank the contributors to [legged_gym](https://github.com/leggedrobotics/legged_gym) and [rsl_rl](https://github.com/leggedrobotics/rsl_rl).

TrustLoco’s additions are available under [CC BY-NC 4.0](LICENSE) for noncommercial use. Third-party components retain their [original licenses](NOTICE.md).
