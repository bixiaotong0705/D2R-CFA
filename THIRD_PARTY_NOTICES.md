# Third-party notices

## Dynamic upsampling

The local DySample checkout supplies the dynamic upsampler. The project adapter retains the upstream offset prediction and supplies the deterministic bilinear sampling path used during training. The upstream code is copyright (c) 2023 Wenze Liu and is distributed under the MIT license. [Pinned source](https://github.com/tiny-smart/dysample/blob/81a1de5caa95d55a0f5488425fa53ec7ef47f8f0/dysample.py) · [MIT license](https://github.com/tiny-smart/dysample/blob/81a1de5caa95d55a0f5488425fa53ec7ef47f8f0/LICENSE)

Wenze Liu, Hao Lu, Hongtao Fu, and Zhiguo Cao. “Learning to Upsample by Learning to Sample.” ICCV 2023, pp. 6027–6037. [Paper](https://openaccess.thecvf.com/content/ICCV2023/html/Liu_Learning_to_Upsample_by_Learning_to_Sample_ICCV_2023_paper.html)

## Channel interaction

The lateral fusion adapter applies the CIFusion channel interaction from CMFADet to the paired P3 and P4 feature maps and combines its two outputs. The CIFusion class comes from the local checkout specified in the setup instructions. Its upstream source file carries an AGPL-3.0 header. [Pinned source](https://github.com/Yooyoo95/CMFADet/blob/5151bcc20277b15487caa05080100701527483bd/ultralytics/nn/modules/block.py#L1351)

Chushi Yu and Yoan Shin. “A Cross-Modality Feature Adaptive Interaction Approach for RGB-Infrared Object Detection in Aerial Imagery.” IEEE Transactions on Geoscience and Remote Sensing, vol. 64, 2026. [Paper](https://doi.org/10.1109/TGRS.2026.3657379)

## Detection backbone and teacher distillation

The detector uses the dual-stream additive-fusion configuration and offline dual-teacher distillation from M2D-LIF. Its local checkout supplies the modified Ultralytics YOLOv8 detector and training runtime. The checkout’s Ultralytics package metadata declares AGPL-3.0. [Pinned checkout](https://github.com/Zhao-Tian-yi/M2D-LIF/tree/210c7ca22b7670e7d4629cca995427bf7e74653f) · [Package metadata](https://github.com/Zhao-Tian-yi/M2D-LIF/blob/210c7ca22b7670e7d4629cca995427bf7e74653f/pyproject.toml#L32) · [Ultralytics license](https://github.com/ultralytics/ultralytics/blob/main/LICENSE)

Tianyi Zhao, Boyang Liu, Yanglei Gao, Yiming Sun, Maoxun Yuan, and Xingxing Wei. “Rethinking Multi-modal Object Detection from the Perspective of Mono-Modality Feature Learning.” ICCV 2025, pp. 6364–6373. [Paper](https://openaccess.thecvf.com/content/ICCV2025/html/Zhao_Rethinking_Multi-modal_Object_Detection_from_the_Perspective_of_Mono-Modality_Feature_ICCV_2025_paper.html)
