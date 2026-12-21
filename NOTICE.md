# Attribution and component licenses

TrustLoco builds on the [Concurrent Teacher–Student (CTS)](https://arxiv.org/abs/2405.10830) implementation in [wty-yy/go2_rl_lab](https://github.com/wty-yy/go2_rl_lab). The original Isaac Gym code is available on the [gym branch](https://github.com/wty-yy/go2_rl_lab/tree/gym), which includes the `go2_cts` task. TrustLoco adds student-centric scheduling, trust-conditioned fusion, visual trust estimation and Go2W parkour training.

| Component | Source and terms |
| --- | --- |
| go2_rl_lab | [Wu Tianyang and contributors](https://github.com/wty-yy/go2_rl_lab/tree/gym). The [upstream license](licenses/go2_rl_lab.txt) includes the MIT notice and the BSD-3-Clause notice for Unitree's `unitree_rl_gym`. |
| Extreme Parkour | The Go2W source archive includes the [Extreme Parkour](https://github.com/chengxuxin/extreme-parkour) notice. We retain its [original attribution](licenses/extreme-parkour.txt) and [CC BY-NC 4.0 terms](https://creativecommons.org/licenses/by-nc/4.0/). |
| Legged Gym | [ETH Zurich and NVIDIA contributors](https://github.com/leggedrobotics/legged_gym). Original [BSD-3-Clause notice](legged_gym/LICENSE). |
| RSL RL | [ETH Zurich and NVIDIA contributors](https://github.com/leggedrobotics/rsl_rl). Original [BSD-3-Clause notice](rsl_rl/LICENSE). |
| Go2W model | [Unitree Robotics Go2W description](https://github.com/unitreerobotics/unitree_ros/tree/master/robots/go2w_description). The [BSD notice](legged_gym/resources/robots/go2w_30_unitree/LICENSE) is retained. The simulator model includes the camera assembly. Primitive visuals mirror the collision shapes so external mesh files are unnecessary. |

Additional dependency notices are retained in [legged_gym](legged_gym/licenses/dependencies/) and [rsl_rl](rsl_rl/licenses/dependencies/).

The README displays the [Institute of Automation, Chinese Academy of Sciences](https://ia.cas.cn/gkjj/xxbs/), the [State Key Laboratory of Multimodal Artificial Intelligence Systems](https://mais.ia.ac.cn/) and DRL CASIA logos.

[NVIDIA Isaac Gym](https://developer.nvidia.com/isaac-gym) and [NVIDIA Warp](https://github.com/NVIDIA/warp) are external dependencies distributed under their own terms. The project illustration is from the [TrustLoco project page](https://shengqianchen.github.io/TrustLoco/#framework).
