# 26Mosquito — 项目记忆

> 这个文件是跨聊天、跨设备的共享记忆。Claude Code 每次开新对话会自动读取它。
> 每次有重要进展、决定或踩坑后更新这里，然后 `git commit` + `git push`，其他设备 `git pull` 即可同步。

## ⭐ 新对话先看这里（最后更新：2026-12-01）
- **当前状态**：species 分类做了三个模型，最终候选是**紧边框的“只用蚊子”模型**（`runs\20261110_160414`，只在 Windows 笔记本上）：val acc 0.972，背景泄漏已基本消除。**test 还没用**
- ⚠️ **2026-12-01 和顾问开会后，CV 方案要大改**：对方实验室有 8–10 万只蚊子的标注库和训练好的模型，建议我们站在他们基础上做，并把 pipeline 改成 **YOLO 分割 → 裁剪 → 分类**、分类器从 ResNet-50 换成 EfficientNet / ConvNeXt。完整整理见 `Sichen/notes/advisor_meeting_2026-12-01.md`
- **汇报材料**：`Sichen/species_classification/results/weekly_summary_2026-11-10.md`（英文一页总结）、`results/slides_outline_2026-11-10.md`（中文幻灯片大纲）；详细数字在 `results/README.md`
- **2026-12-02 进展**：D 的 Mac 部分做完了（自动标注、检测器、裁剪、多 backbone 框架），见 `results/detect_then_classify_2026-12-02.md`
- **2026-12-02 续**：用合成方式加入了其他蚊种（Pise）和苍蝇（Ong 2022）→ 检测器在有干扰虫子的图上 mAP50 0.755 → 0.982，真实 Ong 图上无退化
- **2026-12-02 汇报材料**：`results/slides_outline_2026-12-02.md`（中文幻灯片大纲，讲会议之后的全部改动） + `results/figures_2026-12-02/`（9 张配图，图上文字是英文，可直接贴 PPT）
- **2026-12-08 模糊/分辨率测试**（旧整图模型，val）：分辨率下限约 36 px 胸部长度（320 px 宽，约 11 px/mm 估算）；模糊比分辨率更要命（σ ≥ 8 原图像素任何分辨率都不达标）。结果和说明见 `results/blur_resolution_2026-12-08/README.md`；给负责选相机的队友的网页是同目录的 `camera_resolution_floor.html`（也发布成了 claude.ai artifact）。相机候选：ELP IMX577 + 5–50 mm 可调光圈（推荐，F5.6，待确认最近对焦距离） vs ELP IMX317 3.6 mm（景深不够）。chamber 2 × 3.44 in、深 0.7 in，蚊子可能在任何深度
- **下一步**：① 在 Windows 上跑 `scripts/compare_backbones.py`（6 组，Mac 要 6–8 小时）；② 完整训练检测器（50 epoch，现在只训了 3 个）；③ A/B 发邮件；④ C 是 test 收尾
- **Win ↔ Mac 通讯**：`Sichen/species_classification/HANDOFF.md`，开新对话时先 `git pull` 再看里面有没有给本机的请求
- **和用户的协作方式**：
  - 用中文回答（用户要英文时再用英文）；项目文档（README、汇报材料等）用英文
  - 一步一步带着做，讲清楚原理；不要一次生成一整套复杂代码
  - 每做完一步都说明下一步要做什么，等用户同意后再继续
  - 有进展就更新本文件；commit/push 之前先问用户

## 项目概况
- JHU Mechanical Engineering Senior Design（2026），仓库：https://github.com/SichenDeng/26Mosquito（**公开仓库**）
- 目标：用于 mosquito **mark–release–recapture (MRR)** 的自动捕捉 + 标记装置；需求文档见仓库根目录 `README.md`（SR-5：物种准确率 ≥70%，要在装置拍的图上验证）
- Sichen 负责 **imaging + computer vision**（`Sichen/` 是个人工作目录）；其他成员分工待补充
- 相机：Raspberry Pi 相机拍照 → 传到电脑**离线**处理（不需要实时推理，也不需要部署到 Pi）
- 完整 imaging pipeline 最终包括：检测/计数、mosquito vs non-mosquito、marked vs unmarked、species
- 装置目前**还没有拍出照片**

## 当前阶段：species classification（二分类）
- 类别：*Aedes aegypti*（yellow fever mosquito）vs *Aedes albopictus*（Asian tiger mosquito）
- 输入：一张只含单只蚊子的图；**现在的模型要求先抠图**（背景换成固定颜色），输出：物种 + 分数
- 先用公开数据训练，先不考虑标记粉；等装置有照片后再测真实表现，必要时用自己的数据 fine-tune
- 原则：
  - **公开数据上的表现 ≠ 装置上的表现**，两者要分开报告
  - softmax 分数不能当作"未知物种 / 非蚊子"的检测依据
  - 每次只改一个变量做对照实验
  - **test 只在最终模型上跑一次**；选模型、调参都只看 val
  - 准确率高不代表模型在看蚊子：要用 Grad-CAM 和去背景实验检查
- 设备：Mac（M3）用来学习/整理数据/调试；Windows 笔记本（RTX 4070 Laptop，8 GB 显存）用来训练

## 目录结构（`Sichen/species_classification/`）
| 路径 | 作用 |
|---|---|
| `scripts/download_ong2021.py` | 从 Kaggle 下载原图（需要 Kaggle token；会被限流，所以用 2 个线程并带重试） |
| `scripts/make_splits.py` | 按蚊子编号分组划分 → `data/splits.csv` |
| `scripts/resize_images.py` | 原图缩到 800×600 → `data/processed/ong2021_800/` |
| `scripts/make_masked_images.py` | 抠图，背景换成固定颜色 → `data/processed/ong2021_800_masked_tight/`（不在 git 里，Windows 上约 6 分钟） |
| `dataset.py` | `MosquitoDataset(split, transform, image_dir)`、`build_transforms(train)`、`eval_transform(...)`、`CLASSES` |
| `train.py` | `python train.py [--image-dir <相对路径>]`，输出 `runs/<时间>/best.pt`（里面记录了 `image_dir`）和 `history.csv` |
| `evaluate.py` | `python evaluate.py <ckpt> [--split test]` → `runs/<时间>/eval_<split>/`；默认用 checkpoint 训练时的图片目录 |
| `predict.py` | `python predict.py <ckpt> <图片或文件夹...> [--out x.csv]`（对抠图模型要先传抠好的图） |
| `gradcam.py` | `python gradcam.py <ckpt> [--split test] [--n 8] [--layer layer4]` → `runs/<时间>/gradcam_<split>_<layer>/`（需要先跑 evaluate.py） |
| `scripts/make_yolo_labels.py` | 用抠图自动生成 YOLO 分割标注（弱标注，无需手标）→ `data/processed/yolo_seg/`，约 1.5 分钟，要 OpenCV |
| `scripts/make_crops.py` | 从**原图**按框裁剪 → `ong2021_crops/`（43 MB）和 `ong2021_crops_masked/`（20 MB），384×384；要 `data/raw/` |
| `scripts/train_detector.py` | 训 YOLO 分割检测器 → `runs_detector/<name>/`（不在 git 里） |
| `scripts/detect_on_photo.py` | 把检测器跑在任意照片上并画出结果（`--trim-dark` 去截图黑边） |
| `scripts/make_synthetic_mixed.py` | 把外部数据集的虫子抠出来贴到 Ong 背景上：蚊子带标注（含 Pise 的 Culex/Anopheles），苍蝇不带标注 → 写进 `yolo_seg/` |
| `scripts/compare_backbones.py` | 6 组对照：3 个 backbone × 裁剪/抠图裁剪，超参数完全相同；`--dry-run` 只打印命令 |
| `background_test.py` | 抠图函数（`segment`、`keep_mosquito` 等）+ 去背景实验：`python background_test.py <ckpt> [--split val]` → `runs/<时间>/background_test_<split>/`，6 种改图条件下的 acc/recall/AUC、分数分布、抠图检查图（GPU 上约 2 分钟） |
| `results/figures_2026-12-02/` | 汇报用配图（9 张，1.8 MB，在 git 里）；生成脚本是一次性的，没有保留 |
| `results/` | 从 `runs/` 挑出来的结果（不含 `best.pt`），在 git 里；`README.md` 是完整数字，`weekly_summary_2026-11-10.md` 是汇报用总结，`slides_outline_2026-11-10.md` 是中文幻灯片大纲 |
| `data/splits.csv` | 列为 path, species, specimen_id, split（在 git 里） |
| `data/processed/ong2021_800/` | 1,200 张 800×600 的图，108 MB（在 git 里，带 README 写明来源和许可） |
| `data/processed/ong2021_800_masked*/` | 抠图后的图（不在 git 里，可以用脚本重新生成）。`_masked` 是旧版 8 px 边框，`_masked_tight` 是现在用的 |
| `data/raw/ong2021/` | 原图，4.5 GB（**不在 git 里**；Mac 和 Windows 都有，用 `scripts/download_ong2021.py` 从 Kaggle 下载，需要 token，`--split val` 只下 val） |
| `runs/` | 训练输出（不在 git 里，`best.pt` 约 94 MB，只在 Windows 上） |

`Sichen/notes/` 放会议记录等文字材料（在 git 里），目前有 `advisor_meeting_2026-12-01.md`。

另外还有 `Sichen/yolo_learning/`：早期学习 YOLO 的练习目录，只有 Mac 上的 `.venv`（Python 3.9、torch 2.8、ultralytics）。Mac 上的 species_classification 目前借用这个 venv。

## 环境配置
- **Mac**：`Sichen/species_classification` 下运行 `../yolo_learning/.venv/bin/python <脚本>`（device = mps）
- **Windows（RTX 4070）**：用 conda 环境 `mosquito`（Python 3.11，位置 `C:\anaconda3\envs\mosquito`）。conda 不在 PowerShell 的 PATH 里，要从开始菜单打开 **Anaconda Prompt**；不要用系统默认的 `python`（3.8.6）。首次配置：
  1. `git pull`
  2. `conda create -n mosquito python=3.11 -y`，然后 `conda activate mosquito`，再 `cd /d` 到 `Sichen\species_classification`
  3. `python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126`，然后 `python -m pip install -r requirements.txt`（驱动支持到 CUDA 12.5，如果下一步不通过，换成 `cu124` 重装）
  4. 检查：`python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"`，应该输出 `True` 和 4070 的型号。如果是 False，先排查驱动和 CUDA 版本，不要直接训练
  5. 训练最终版本：先 `python scripts\make_masked_images.py`，再 `python train.py --image-dir data/processed/ong2021_800_masked_tight`；如果报 CUDA out of memory，加 `--batch-size 8`
  6. `python evaluate.py runs\<运行文件夹>\best.pt --split val`
  - 环境里没有 scipy / OpenCV，图像处理都用 numpy + PIL + torch 写的

## 数据：Ong et al. 2021（Sci Rep 11:9908）
- Kaggle `pradeepisawasan/aedes-mosquitos`，CC BY-NC-SA 4.0（使用时需注明出处，非商业，相同方式共享）
- 用 **Raspberry Pi NoIR v2 相机**拍摄，距离 2.5 cm，白色背景，LED 照明，雌蚊 >12 天龄（和我们的装置最接近）
- Kaggle 原始结构：`{sp}_{0,90,180,270}[_testing]/{sp}{N}{a-d}.jpg`。90/180/270 是旋转副本，**只下载了 `_0` 和 `_0_testing`**
- **同一个编号 N 的 a–d 是同一只死蚊子被翻动后拍的 4 张**（两个物种都看图确认过：腿的形态、碎屑位置都对得上）
- ⚠️ 官方的 testing 划分有泄漏（同一只蚊子的其他照片在 train 里），所以**不使用官方划分**
- 我们的划分：seed=42，按蚊子分组，各物种分层，比例 70/15/15。共 1,200 张 / 301 只蚊子：
  - train：211 只，840 张（每类 420）
  - val：45 只，180 张（aegypti 88 / albopictus 92）
  - test：45 只，180 张（aegypti 92 / albopictus 88）
  - val/test 都很小：错 1 只蚊子（4 张）准确率就差约 2%，1–2 个百分点的差别没有意义
- 图像特点：
  - 3280×2464 分辨率；蚊子只占画面宽度的 15–20%；**不少蚊子不在画面中央**
  - 背景偏蓝紫色、有横向条纹（NoIR 色偏）
  - ⚠️ **两个物种的背景有系统差异**（很可能是分批拍的）：只看背景就能完全分开两类（AUC 1.000）。整体亮度、颜色这些简单统计单项只有 AUC 0.3–0.7，所以差异更可能在纹理、碎屑或底板上。按蚊子分组也防不住这种泄漏
- 备用外部测试集：Ong & Ahmad 2022 Sci Data "Mosquito-on-human-skin"（Mendeley `zw4p9kj6nt/2`，CC BY 4.0），每类 250 张 landing + 250 张 smashed，背景是人手皮肤，用来做 domain shift 检查
- 不采用的数据集：Mosquito Alert 2023（训练集里 aegypti 只有 38 张）；AMID v1（物种和来源高度相关，而且其中 WHO 部分就是 skin 数据集，合并会重复）；Pise 2022（没有 albopictus）

## 模型和训练设置
- torchvision **ResNet-50**，ImageNet 预训练权重（IMAGENET1K_V2），最后一层换成 2 类
- `CLASSES = ["aegypti", "albopictus"]`（输出 0 = aegypti，1 = albopictus）
- 输入 **512×384**（宽×高，保持 4:3），用 ImageNet 的 mean/std 归一化
- 训练增强：水平/垂直翻转，亮度和对比度各 ±20%（不做强烈颜色变化或模糊，以免破坏白色鳞片特征）
- 两个阶段：冻结 backbone 只训练 fc 5 epoch（AdamW，lr 1e-3）→ 全部解冻 finetune 15 epoch（lr 1e-4）
- batch size 16；按 **val loss 最低**保存 `best.pt`（存了 arch、classes、input_size、mean、std、image_dir、epoch）
- 抠图（`background_test.py` 的 `segment`）：用大半径模糊估计局部背景亮度 → 比背景暗 30 以上的像素找出蚊子（取最大连通块）→ 向周围比背景暗 12 以上、且相连的像素生长（能跨过 6 px 的白环）→ 只保留暗像素并补洞 → 外扩 2 px。背景统一填 `FILL_COLOR = (99, 126, 212)`

## detect-then-classify pipeline（2026-12-02，详见 `results/detect_then_classify_2026-12-02.md`）
- `train.py` 加了 `--arch`（resnet50 / efficientnet_v2_s / convnext_tiny）、`--input-size`、`--tag`；`load_checkpoint` 按 checkpoint 里的 arch 重建，所以 `evaluate.py` / `predict.py` 不用改
- 检测器 `yolo11n-seg`，1 个类别 `mosquito`（不分物种，以后加 Culex/Anopheles 不用重训）。Ong val 上 3 个 epoch 就到 mask mAP50 **0.987**
- 裁剪中位数 **1,744 原始像素** → 384×384，没有一张需要放大。送进网络的蚊子长轴从中位数 214 px 变成 310 px（**1.45× 线性，2.1× 像素量**），而且是原图的真实细节。Ong 是特写所以提升有限；蚊子在画面里越小提升越大（占 1/8 画面时整图路线只剩约 79 px）
- 抠图加了 cv2 快路径（连通域），和原实现逐像素一致，**快约 600 倍**（9.3 秒 → 0.015 秒/张）；原实现保留作回退（Windows conda 没装 OpenCV）

### 外部数据集（2026-12-02 加入，`data/external/`，不在 git 里）
- [Ong & Ahmad 2022 蝇类](https://doi.org/10.6084/m9.figshare.19607193.v2)：5 属、**25 只标本**、224×224、针插、影棚白光。CC BY 4.0，56 MB
- [Pise 2022](https://data.mendeley.com/datasets/88s6fvgg2p/4)：Culex/Anopheles/Aedes，**44 张真图**（宣传的 2640 张是增强副本），3000×4000，白布背景。CC BY，115 MB
- ⚠️ **都不能直接混进训练集**：相机和背景都和 Ong 不同，直接混合只会教模型分辨相机。所以抠出来贴到 Ong 背景上（`make_synthetic_mixed.py`）
- **蚊子也必须用同样方式贴**，否则"有粘贴痕迹"= "不是目标"，模型学这个捷径就行了
- Pise 44 张只有 22 张抠图成功，失败的大多是 Culex（虫体比背景估计的模糊半径大）；缩放只能多救 2 张
- 检测器结果：真实 Ong val 无变化（0.985），含干扰虫子的图 0.755 → **0.982**；原始苍蝇图误检率 86% → **55.5%**（仍然偏高）

## 三个模型（2026-11-09/10，详细数字见 `results/README.md`）
| 运行 | 训练图片 | val acc（图 / 蚊子） | 只留背景时 AUC | 说明 |
|---|---|---|---|---|
| `20261109_181015` | 原图 | 1.000 / 1.000（test 0.978） | **1.000** | 主要靠背景判断，结果不能当作物种识别能力 |
| `20261109_203751` | 抠图 + 8 px 背景边框 | 0.983 / 0.978 | 0.953 | 热区移到蚊子上，但边框里的背景还在泄漏 |
| **`20261110_160414`** | 抠图 + 2 px | **0.972 / 0.978** | **0.584** | **最终候选**，泄漏基本消除 |

- 发现过程：baseline test 0.978 → Grad-CAM 热区多在背景上 → 去背景实验：只留背景 acc 0.939 / AUC 1.000，只留蚊子时 albopictus recall 只有 0.30 → 确认靠背景
- 8 px 模型的边框测试：只留边框（纯背景）AUC 0.858，只留边框形状 0.614 → 边框纹理在泄漏；去掉边框 acc 0.972 → 0.928
- 紧边框模型：错 5 张（aegypti_139 两张，它在 8 px 模型里也错；aegypti57d、albopictus26c、albopictus47a）；热区在虫体或腿上；**原图输入只有 0.594**，所以用在装置上必须先抠图；训练时 val 波动较大（epoch 10 掉到 0.65）
- 2 px 下的边框测试没有意义（边框紧贴蚊子，测到的是蚊子自己的边缘和轮廓），判断泄漏要看“只留背景”那一项

## 顾问会议（2026-12-01）—— CV 方案要大改
完整整理：`Sichen/notes/advisor_meeting_2026-12-01.md`（含机械组的警告和设计流程批评）。要点：

- **对方实验室有 8–10 万只蚊子的标注图像库 + 训练好的模型**，并愿意给我们死蚊子标本（insectary 有 Culex quinquefasciatus、Anopheles gambiae、An. stephensi、Ae. aegypti、Ae. albopictus）。建议不要从零训练
- 两条路线：① 改我们的光学/背景去贴合他们的数据域 → 他们的模型几乎直接可用（阻力最小）；② 域不同就从他们的模型做 transfer learning / domain adaptation，同时用标本快速建域内数据集
- **为什么必须做物种识别**：Florida 的 trap 里约 **95% 不是 Aedes**（多为 Culex）。标记非目标物种会污染 *Ae. aegypti* 的 MRR 估计
- **pipeline 改成两段**：YOLO（最新版，segmentation）检测分割 → **只把 bounding box 裁剪图**送进分类器。整图进网络会被 downsample 到约 300×300，一只蚊子只剩约 25×20 px，胸部花纹直接糊掉
- **换分类器**：ResNet-50 "so 2010s"；试 **EfficientNet (V1/V2)**（他们自己在用）和 **ConvNeXt(-Nano)**（transformer 思想但能在 Pi 上本地跑）。ViT 跑不动在 Pi 上 → 要云端推理 + 蜂窝模块
- **不需要单只隔离、不需要高 FPS**：一图多只可以处理，判断标准是"人看这张图能不能毫无疑义地数清并判种"；pseudo real-time（每分钟一帧）够用，**要高分辨率不要高帧率**
- **域迁移技巧**：把他们库里的图合成地加一层假网纱（fake mesh overlay），模拟蚊子停在我们网上的样子
- **误差预算**：物种误判带来的误差远小于 MRR 的 sampling error；可以向顾问要计数/误差传播的仿真
- **成像构型建议**：相机放进气口中央朝下，底部细网纱兼 trap door，**风扇开着时拍**（蚊子被压在网上，等于温和固定）；网后放同色实心背板 → 单一纯色背景，抠图几乎零成本。⚠️ 粉是绿色 → 背景不要用绿色
- **Pi camera 有长焦（narrow FOV）镜头配件**，对焦约 12–18 inch，VecTech 的 IDX 一代就用它：景深厚，整只蚊子都在焦内，不需要 focus stacking。我们腔体约 4 inch，相机可以放进气口
- 新订的那个相机可能太大装不进进气口；现有 Pi 相机 4K @ ~13 FPS 已经够

## 已做的决定
- 2026-11-03：数据选 Ong 2021（唯一一个两类平衡、用 Pi 相机拍、有完整物种标签的数据集）
- 2026-11-03：baseline **先不裁剪**（用户发现很多蚊子不在画面中央）。用 512×384 来尽量保留细节；裁剪留作之后的对照实验
- 2026-11-04：**先跑 baseline，暂不做色差校正**（两个物种色偏相同，校正对公开数据的结果影响不大；它主要影响 domain shift，留到 Step 5 做对照实验）
- 2026-11-04：模型用 ResNet-50 + 纯 PyTorch 训练循环（为了学原理）；YOLO-cls 和 Transformer 暂不考虑
- 2026-11-09：把 `data/processed/` push 到 GitHub（108 MB，加了来源和许可 README），方便 Windows 直接 pull
- 2026-11-09：Windows 用 conda 环境（系统 Python 是 3.8，太旧）
- 2026-11-09：发现背景泄漏后，**改为只用抠好的蚊子训练**；抠图背景用固定颜色（每张图自己的背景色带一点物种信息）
- 2026-11-10：抠图边框从 8 px 缩到 2 px（8 px 边框仍有泄漏）
- 2026-11-10：结果挑选后放进 `results/` 进 git；`best.pt` 太大（约 94 MB）、又是公开仓库，不放
- test 集保留到最终模型只跑一次；之前的诊断实验都在 val 上做
- 2026-12-01（会议结论，待落实）：pipeline 改成 **YOLO 分割 → 裁剪 → 分类**；分类器试 EfficientNet / ConvNeXt；优先向顾问拿数据集和模型，不再只靠公开数据从零训练。这同时推翻了 2026-11-04 的"YOLO-cls 和 Transformer 暂不考虑"（YOLO 现在用来做分割而不是分类）和"baseline 先不裁剪"（现在确定要裁剪）

## 当前进度 / 下一步
- [x] 数据集调研 → 下载 → 去重 → 按蚊子分组划分 → 缩图
- [x] `dataset.py` / `train.py` / `evaluate.py` / `predict.py`，Mac 上 smoke test 通过
- [x] Step 2：Windows 上完整训练 baseline
- [x] Step 3：分析结果 → Grad-CAM + 去背景实验发现背景泄漏 → 抠图重新训练两次（见“三个模型”）
- [x] Step 4：`predict.py` 单张、多张、文件夹预测都确认能用（2026-11-09）
- [x] Step 5（2026-12-01）：和顾问开会，拿到 CV 方案的外部意见 → 见"顾问会议"一节
- [ ] **A. 向顾问要 8–10 万只的数据集 + 训练好的模型的访问权限**（杠杆最高，而且有等待时间，所以要早发；**但不阻塞 D**）
- [ ] **B. 向 insectary 要死蚊子标本**（Culex、Anopheles 各几只），在我们自己的背景下拍，建域内数据集 + 有非目标物种可测
- [ ] **C. 用最终模型（`runs\20261110_160414`）在 test 上只跑一次**，给现在这条线收尾 ← 等用户同意
- [x] D1–D3（2026-12-02，Mac）：自动标注 → 检测器 → 裁剪，全部跑通；见 `results/detect_then_classify_2026-12-02.md`
- [ ] **D4：在 Windows 上跑 `python scripts\compare_backbones.py`**（6 组，Mac 要 6–8 小时）
- [ ] D5：在 Windows 上完整训练检测器 `python scripts\train_detector.py --epochs 50`（Mac 每 epoch 288 秒）
- [ ] D（旧描述）：搭新 pipeline：YOLO segmentation → 裁剪 → 分类器；在裁剪图上对比 ResNet-50 / EfficientNet-V2 / ConvNeXt-Nano（只看 val）。**可以马上开始**：`background_test.py` 的 `mosquito_mask()` 能给 1,200 张图自动生成 mask/框，直接当 YOLO 的标注用，不需要手标。注意保持两处可替换：图片目录（`--image-dir` 已经是参数）和类别表（`CLASSES` 现在硬编码成 2 类，拿到顾问多物种数据时要改成可配置）
- [ ] E. 查 Pi camera 的长焦镜头配件（IDX 用的那种），决定相机位置和要不要 focus stacking
- [ ] F. 向顾问要计数/误差传播的仿真；读 smart trap 文献和专利（IDX 等）
- [ ] G. 旧的 Step 6：domain shift 检查（skin 数据集；装置照片单独报告）— 优先级降低，被 A/B 取代大半
- 需要和团队讨论：
  - 采集自己的数据时，两种蚊子要在**同一批次、同一背景下交替拍摄**，否则模型会学到拍摄批次而不是物种
  - 成像背景用**单一纯色且不能是绿色**（粉是绿的）；纯色背景让抠图几乎零成本，但会偏离顾问数据库的域 → 要配合 A/B
  - 要不要改成 overhead 相机 + 网纱底板（兼 trap door）+ 风扇开着时拍的构型
  - 本地推理（EfficientNet / ConvNeXt）vs. 云端推理（ViT + 蜂窝模块）→ 影响整机架构和功耗；**Pi 才是功耗瓶颈，不是风扇**
  - 色差问题的长期方案：装置上固定光照和白平衡，用中性背景；考虑不用 NoIR，改用带红外滤片的普通 Pi 相机
  - 转达机械组：**无叶风扇可能是坑**（顾问组浪费了 2–3 个月，吸入侧行为和吹出侧不同），有叶风扇会打伤蚊子腿 → 学吸尘器（叶片在下游 + 上游网纱）；吸力用压力剖面对比 BG-Sentinel + dust/glitter chamber 验证

## 踩坑记录
- `.gitignore` 里中间带斜杠的模式（如 `data/raw/`）**只匹配仓库根目录**，要写成 `**/data/raw/`
- Kaggle 单文件下载并发太多会触发 HTTP 429；它返回的 Retry-After（5–10 秒）不够，要用指数退避
- 用 `--limit-batches` 做 smoke test 时，val 只跑了前几个 batch，而 `splits.csv` 按物种排序，所以只评估到了 aegypti，准确率会虚高到 100%。**类别不平衡时只看 accuracy 会被误导**，要看每类的 recall 和混淆矩阵
- Kaggle 原数据里有 3 个 `- Copy.jpg` 重复文件（aegypti29b/30d/32b），`make_splits.py` 会跳过它们
- **准确率高 ≠ 模型在看对的地方**：baseline 的 test 0.978 主要来自背景。按个体分组划分防不住“整个类别共有”的背景差异
- 对没见过的图（比如没有蚊子的图），模型可能全判成同一类：除了 accuracy，还要看 AUC 和每类 recall
- Grad-CAM 的 layer4 一格约 32 px，看不出 8 px 边框这种细的泄漏，要靠改输入的实验来测
- 边框测试第一版把浅色腿节、白环也算进了“边框”，结果偏高；做这类测试时要先看图，确认改出来的图里真的只剩想测的东西
- PIL 不能对浮点（`F` 模式）的图做高斯模糊；纯 Python 逐像素做形态学操作太慢（val 要 10 分钟），改用 torch 的 max_pool / avg_pool 在 GPU 上算
- 按名字排序找最新的 `runs/` 子文件夹时，`background_test_val` 这种非时间戳的名字会排到最后
- **腿上的白环会把 mask 里的腿打断成虚线**，`findContours` 于是把虫体当成"最大轮廓"，框漏掉大部分腿（IoU 只有 0.77）。先做半径 8 的闭运算再取轮廓，IoU 升到 0.94
- **`keep_background` 在大洞中心会填出纯黑块**：它靠模糊周围背景来填，洞比模糊半径大时中心拿不到权重，被 clip 成 0 → 改用 `cv2.inpaint`
- 做合成数据时，背景板要把原来那只蚊子的 mask **多扩十几像素**再擦，否则淡的腿尖残留下来、又没有标注，等于教模型忽略细腿
- 截图有黑色 letterbox 边时，抠图会把整张黑边当成最大暗区 → 先裁掉（`detect_on_photo.py --trim-dark`）
- **`data/splits.csv` 是 CRLF 行尾**：在 shell 里用 `awk -F, '$4=="val"'` 筛选永远匹配不到（`$4` 实际是 `val\r`），Python 的 `csv` 模块会自动去掉 `\r`，所以训练脚本一直没暴露这个问题 → 先 `tr -d '\r' < data/splits.csv | awk ...`
- `python -I`（isolated 模式）会把脚本自己所在目录从 `sys.path` 里移掉，所以 `blur_resolution_test.py` 这种 import 同目录模块（`background_test`）的脚本不能加 `-I`
- **整图直接进分类网络会浪费分辨率**：网络内部 downsample 到约 300×300，蚊子本身只剩约 25×20 px，物种级的细节（胸部花纹）就没了 → 必须先检测裁剪再分类（顾问 2026-12-01）

## 更新日志
- 2026-11-01：创建本文件
- 2026-11-03：补充项目背景；完成数据集调研、下载、划分
- 2026-11-04：写好训练、评估、预测脚本，Mac 上 smoke test 通过
- 2026-11-09：数据 push 到 GitHub；重新整理本文件，方便在 Windows 上开新对话时接上
- 2026-11-09：Windows 改用 conda 环境；完成 baseline 训练和 test 评估
- 2026-11-09/10：Grad-CAM 和去背景实验发现 baseline 靠背景判断；只用蚊子重新训练两次（8 px、2 px 边框）；结果整理到 `results/`
- 2026-11-10：重写本文件的进度部分；写本周汇报总结 `results/weekly_summary_2026-11-10.md`
- 2026-12-01：和顾问 + client 开会，整理成 `Sichen/notes/advisor_meeting_2026-12-01.md`；据此改写本文件的下一步（CV 方案转向 YOLO 裁剪 + EfficientNet/ConvNeXt，并优先拿顾问的数据集和模型）
- 2026-12-02：做完 D 的 Mac 部分（自动标注、检测器、裁剪、多 backbone 框架）；抠图加 cv2 快路径快 600 倍
- 2026-12-02：加入外部数据集（Ong 2022 蝇类 + Pise 2022 其他蚊种），用合成方式贴到 Ong 背景；检测器对干扰虫子的误检大幅下降
- 2026-12-02：代码和裁剪图 push 到 GitHub；写 12-02 的幻灯片大纲和 9 张配图；把裁剪带来的分辨率提升改成准确数字（长轴 214 → 310 px，1.45× 线性 / 2.1× 像素，不是原来写的约 190 → 310）
- 2026-12-06：Windows 要跑模糊/分辨率测试但没有原图也没有 Kaggle token → Mac 导出两个 zip（`val_raw_preview.zip` 44 MB / `val_raw.zip` 726 MB，都不进 git）；`blur_resolution_test.py` 改成只检查这次真正要打开的图，`--preview` 用 44 MB 的包就够；发现 `splits.csv` 的 CRLF 坑。完整测试建议改在 Mac 上跑（`best.pt` 94 MB 往东 < 原图 726 MB 往西），见 `HANDOFF.md`
- 2026-12-08：Windows 自己从 Kaggle 下载了全部原图（HANDOFF 里请 Mac 跑的请求取消）；`blur_resolution_test.py` 完成完整网格（7 宽度 × 10 σ × 2 种 mask）+ 低分辨率补扫 + 按胸部像素算下限 + 置信区间图；整理到 `results/blur_resolution_2026-12-08/`；根据 chamber 尺寸比较两款 ELP 相机
