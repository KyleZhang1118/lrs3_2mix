# 素材与衍生音频授权范围

## 生成代码

本项目原创生成代码、配置和文档采用 Apache License 2.0，见 [LICENSE](LICENSE) 和 [NOTICE](NOTICE)。
第三方依赖仍适用各自的许可证。

代码许可不授予 LRS3 原始音视频、转写等上游素材的额外权利，也不将这些素材重新授权为 Apache-2.0。
`lists/` 保存复现所需的 source 索引、固定配对和生成参数，不包含音视频；清单的发布不改变所引用素材的授权。

## 原始素材

使用者须自行合法获取 LRS3，并遵守获取和使用素材时适用的许可、协议及权利人要求。
本仓库不附带 LRS3 原始音视频或转写文件。

LRS3 发布方的[完整许可说明](https://mm.kaist.ac.kr/datasets/lip_reading/files/license.txt)同时写明：

- 数据集以研究用途提供，并提及 Creative Commons BY 4.0。
- 原始及裁剪视频的版权仍属于原权利人。
- TED 来源内容须尊重 TED 使用条款及 Creative Commons BY-NC-ND 4.0。
- 数据集的修改和再分发也须遵循适用条件。

因此应阅读完整条款，不能仅凭代码仓库的 Apache-2.0，或仅凭其中一项 Creative Commons 标记，
推定素材已获得商业使用、修改或再分发许可。

相关上游说明：

- [LRS3 数据集页面](https://mm.kaist.ac.kr/datasets/lip_reading/)
- [LRS3 完整许可说明](https://mm.kaist.ac.kr/datasets/lip_reading/files/license.txt)
- [TED 使用条款](https://www.ted.com/about/our-organization/our-policies-terms/ted-com-terms-of-use)
- [TED Talks 使用政策](https://www.ted.com/about/our-organization/our-policies-terms/ted-talks-usage-policy)

## 衍生音频

脚本生成的 mixture、source、early/full 混响音频，以及经过截断、补零等处理的版本，
均不包含在本仓库代码的 Apache-2.0 授权范围内。
运行本项目或对素材做混合、卷积等处理，不代表已获得原素材的额外授权。

使用、公开发布、再分发或商业利用这些音频之前，须依据实际获得素材时的适用授权，
确认原权利人允许相应行为，并遵守适用的署名及其他条件。本项目不代替原权利人授予这些权限。

使用 LRS3 时应按其发布页面要求引用原始数据集工作：
T. Afouras, J. S. Chung, A. Zisserman, *LRS3-TED: a large-scale dataset for visual speech recognition*, 2018.
