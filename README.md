# ComfyUI MiniMax H3 GH + RefMod（一体化合并版）

把下面两个插件合并为**一个插件**：

| 原插件 | 作者 | 内容 |
| --- | --- | --- |
| [Goohai-MiniMax-H3_Integration](https://github.com/goohai/Goohai-MiniMax-H3_Integration) | 孤海 FOTO | `MiniMax-H3 智能一体化(GH)`、适配器、T8 双时钟采样器、AV 解码、分块二次采样、Latent 放大 |
| [ComfyUI-MiniMaxH3Mod](https://github.com/Luisacaotica/ComfyUI-MiniMaxH3Mod) | Luisa (luisacaotica) | RefMod（无训练参考模块）：创建 / 保存 / 加载 / 检查 / 强度曲线 / Apply / 素材库 |

并完成了两处**节点级整合**：

1. 把 `Load H3 RefMods`（RefMod 加载器）合并进 `MiniMax-H3 智能一体化` 节点；
2. 给一体化节点新增一个**合并后的 `mods` 输出**（`H3_REF_MODS`）。

> 安装后请删除旧的 `Goohai-MiniMax-H3_Integration` 和 `ComfyUI-MiniMaxH3Mod`，否则同名节点会冲突。

---

## 1. 安装

把整个 `ComfyUI-MiniMaxH3-GH-Unified` 文件夹放进 `ComfyUI/custom_nodes/`，重启 ComfyUI。

```
ComfyUI/custom_nodes/ComfyUI-MiniMaxH3-GH-Unified/
```

依赖：

```bash
pip install -r requirements.txt
```

RefMod 文件保存在 `ComfyUI/models/refmods/`（会自动创建；旧版 `models/mods/` 和插件自带 `mods/` 仍可读取）。

### 本地视觉模型路径（提示词优化器）

本地视觉模型放在 **`ComfyUI/models/llm/`**（`llm`/`LLM` 大小写均可）：

- transformers 模型：带 `config.json` 的文件夹；
- GGUF：`.gguf` 文件（`mmproj-*.gguf` 视觉投影会按模型名自动匹配）。

也支持：

- `--base-directory` / `extra_model_paths.yaml` 的模型目录（以 ComfyUI 的 `models_dir` 为准）；
- 在 `extra_model_paths.yaml` 里注册 `llm` 文件夹；
- 环境变量显式指定（多路径用系统分隔符）：

```bat
:: Windows
set MINIMAX_H3_LLM_DIR=D:\models\LLM;E:\models\llm
```

```bash
# Linux
export MINIMAX_H3_LLM_DIR=/data/models/LLM:/data/models/llm
```

> 合并版修复了“本地视觉模型列表始终为空”：原 GH 包按 `../../models` 推断模型目录，合并后文件深了一层，会错误指向 `custom_nodes/models`。现在优先使用 ComfyUI 的 `models_dir`，并保留旧相对路径回退。

---

## 2. 长视频多段续接（已实现）

一体化节点新增第三个模式 **长视频分段**，配一个 **MiniMax-H3 长视频分段采样(GH)** 节点即可出长视频。

### 2.1 面板里怎么配

1. 打开一体化节点 → 点第三个模式按钮 **长视频分段**；
2. 顶部工具条：
   - `分段数量`：1–8；
   - `运行范围`：A–B（只跑选中段，其余段标为“跳过”，配置仍保留）；
   - `续接重叠帧`：1–20（默认 20），取上一段末尾 N 帧作为下一段起点，输出时裁掉这 N 帧；
3. 每段卡片：
   - 时长 2–30 秒；
   - 独立提示词（点击素材徽标插入该段标签，编号每段独立）；
   - 每段参考上限：**6 图 / 2 视频 / 3 音频**，可各段不同；
   - 每段最多 **8 个 RefMod**（带强度，占用视频标签）；
   - 每段 **4 个 LoRA 槽位**，只有模型强度（不需要 CLIP 强度）；
   - `复制上一段` 可继承素材与 LoRA，适合连续镜头。

### 2.2 输出与接线

一体化节点新增 `segments` 输出（`MINIMAX_H3_SEGMENTS`）。接线只有 3 根：

```
[Load Diffusion Model] ─────────────▶ MiniMax-H3 长视频分段采样(GH)
[一体化节点].segments ──────────────▶        │
                                             ├─ frames ─┐
                                             ├─ audio ──┴─▶ VHS_VideoCombine
                                             ├─ last_frame（可选）
                                             └─ report / segment_info（可选）
```

- `frames`：所有执行段按顺序拼接（24fps）；
- `audio`：所有执行段音频拼接；
- `last_frame`：最后一段尾帧，可用于外部继续接；
- `report` / `segment_info`：每段种子、帧数、起止帧号。

### 2.3 规则与限制

- 第 N 段默认自动用第 N-1 段末尾帧作首帧：范围首段用本段上传的首帧（没有则纯参考/文生）；
- 范围从中间开始时，请把上一段的尾帧上传为该段首帧（或用其他节点先出续接首帧）；
- 由于续接首帧是额外关键帧，**运行范围首段之后的分段，参考图标签从 `<Picture 2>` 开始**（`<Picture 1>` 是自动续接帧），面板会显示“续接帧”徽标；修改运行范围后请检查各段标签；
- 每段 LoRA 只 patch 该段的 MODEL，不会串到其他段；
- 步数 / shift / sampler / scheduler 全局统一；
- 分段间可释放文本编码器与缓存（默认开启，省显存但每段会重新加载 CLIP）；
- 音频直接拼接，段间不做交叉淡化；帧级续接可能有轻微跳变，后续可加 tail-latent 续接。

### 2.4 LoRA 列表为空/找不到路径

- LoRA 必须放在 ComfyUI 的 `models/loras/`（或 `extra_model_paths.yaml` 注册的 loras 目录）；
- 面板会优先读取 ComfyUI 自己的节点定义（`LoraLoaderModelOnly` / `LoraLoader`）里的 `lora_name` 列表，因此自定义 loras 路径也能识别；
- 新放入文件后点分段卡片右上角的 **↻** 刷新列表；
- 更新插件后请**重启 ComfyUI**（Python 侧新增了长视频采样节点）。

> 细节与已知边界见 [docs/LONG_VIDEO_SEGMENTS_DESIGN.md](docs/LONG_VIDEO_SEGMENTS_DESIGN.md)。

---

## 3. 一体化节点的新 UI：RefMod 自动绑定视频标签

打开 `MiniMax-H3 智能一体化 + RefMod + 长视频(GH)`，切到 **全能参考** 模式，素材区下方新增 **RefMods** 面板：

- 点击 **＋ 添加 RefMod** → 弹出 RefMod 素材库（读取 `/refmods/library`，支持搜索、刷新）；
- 选中后自动完成三件事：
  1. 追加到 RefMod 列表末尾；
  2. **自动插入对应视频标签**：`mod_1 → <Video 1>`、`mod_2 → <Video 2>` ……；
  3. 若当前是首尾帧模式，自动切到全能参考模式（RefMod 只在参考模式下生效）。
- 卡片上可直接调 **强度**（5%–100%）、查看所属标签、点击卡片重新插入标签、`×` 删除；
- 强度不设 0：若想停用某个 RefMod，请删除该行，否则它占用的 `<Video n>` 会与后端注入数量不一致；
- Bundle 类型的 RefMod（`Save H3 RefMod Bundle` 保存的多参考文件）会按其中的**视觉成员数**占用多个连续视频标签，卡片显示为 `<Video 1–3>` 这样的区间；纯音频 Bundle 不会出现在候选列表中；
- 删除中间的 RefMod 时，后面的 RefMod 与已上传参考视频的 `<Video n>` 标签会自动顺延，不会出现空号。

### 标签顺序

RefMod 占据视频标签序列的**开头**，已上传的参考视频排在其后：

```
mod_1 → <Video 1>
mod_2 → <Video 2>
ref_video_1 → <Video 3>
ref_video_2 → <Video 4>
```

因此无论是否上传参考视频，**mod1 永远占用视频 1、mod2 永远占用视频 2**；新增/删除已上传视频不会改变 RefMod 的标签。

### 新增的合并输出

节点现在的输出：

| 输出 | 类型 | 说明 |
| --- | --- | --- |
| `>` | `MiniMax` | 原来的私有管道，接 `MiniMax-H3 适配器(GH)` 使用 |
| `mods` | `H3_REF_MODS` | 所有 RefMod 行合并后的有序列表（与节点内部注入的完全一致） |

`mods` 可直接接：

- `Save H3 RefMods` / `Save H3 RefMod Bundle`（导出为 bundle）；
- `H3 RefMod Step Curve`、`Inspect H3 RefMod` 等只读节点；
- 其他需要 `H3_REF_MODS` 的自定义节点。

> ⚠️ 一体化节点**已经把这些 RefMod 注入条件**了。不要再把同一个 `mods` 输出接到 `Apply H3 RefMod` / `H3 RefMod Text Encode`，否则同一个参考会被注入两次。

---

## 4. 后端行为（与 UI 一致）

- RefMod 以**原生 ref2va 参考**的方式注入：`minimax_refs` + `cond_video_latents`，与官方参考视频走同一条 DiT 路径；
- 每个 RefMod 都按 `<Video n>` 呈现给 Qwen 视觉编码器：
  - `kind = video` 的 RefMod 直接使用其视频潜空间；
  - `kind = image` 的 RefMod 会以**单帧视频**（`latent_t = 1`）注入，`PackedLayout` 的时间轴与单帧图像完全一致，因此标签与张量始终对齐；
- **只加载视觉成员**：bundle 中的音频成员、纯音频 RefMod 在整合节点里会被跳过（它们无法占用视频标签），加载器 `Load H3 RefMods` 仍可加载音频 RefMod；
- 如果磁盘上的 bundle 在添加后被修改（视觉成员数变化），执行会报错并要求重新添加该行，避免标签错位；
- 强度直接叠加在 `H3RefMod.ref_block(strength)` 上（向模糊副本混合），与 RefMod 的强度语义一致；
- 最多 8 个 RefMod 行（bundle 行可包含多个视频标签）；首尾帧模式下不会注入，报告里会给出 warning；
- `copies`（重复份数）在整合节点中已取消：每个 RefMod 固定对应一个视频标签。需要多份请使用独立的 `Load H3 RefMods` + `Apply H3 RefMod`。

---

## 5. 节点清单

### 一体化 / GH 节点（节点 ID 不变，旧工作流可直接打开）

| 节点 | 说明 |
| --- | --- |
| `MiniMaxH3IntegrationGH` | 智能一体化 + RefMod + 合并 `mods` 输出 |
| `MiniMaxH3IntegrationAdapterGH` | 拆分私有管道 |
| `MiniMaxH3DualClockT8GH` | T8 双时钟采样 |
| `MiniMaxH3AVDecodeT8GH` | 音视频联合解码 |
| `GoohaiMinimaxH3TiledSampler` | 二采分块采样器 |
| `GoohaiMinimaxH3LatentUpscalerGH` | Latent 分块放大 |
| `MiniMaxH3LongVideoRunnerGH` | 长视频分段采样（1–8 段续接） |

### RefMod 节点（原样保留）

`Create H3 RefMod`、`Create H3 RefMod Master`、`Create H3 Audio RefMod`、`Load H3 RefMods`、
`Load H3 RefMod Axis`、`Load H3 RefMod Folder`、`Apply H3 RefMod`、`H3 RefMod Text Encode`、
`H3 RefMod Step Curve`、`Fix H3 RefMod Config`、`Inspect H3 RefMod`、`Save H3 RefMods`、
`Save H3 RefMod Bundle`、`Collect H3 RefMod Masks`、`Continuum RefMod Bridge`、`Disarm H3 RefMod Bridge`。

> `Load H3 RefMods` 仍然保留，用于旧工作流、音频 RefMod、`copies` 等场景；新工作流直接用一体化节点即可。

---

## 6. 合并的技术说明

两个插件的节点 API 不同：RefMod 使用 V1（`NODE_CLASS_MAPPINGS`），GH 使用 V3（`comfy_entrypoint` + `io.ComfyNode`）。ComfyUI 一个模块只能走其中一条注册路径，因此本插件：

- 在同一个 `NODE_CLASS_MAPPINGS` 中同时注册 **RefMod 的 V1 节点**和 **GH 的 V3 节点类**（ComfyUI 执行器原生支持在 V1 映射中执行 V3 类）；
- GH 模块保持原样放在 `gh/`，RefMod 模块放在 `refmod/`，避免两个包都有的 `core.py` / `nodes.py` 重名；
- 前端合并为单个 `web/js/minimax_h3_unified.js`（GH 面板 + RefMod 节点 UI + 素材库弹窗）；
- 语言文件合并到 `locales/`。

---

## 7. 致谢与许可

- GH 一体化、T8 双时钟、分块采样、Latent 放大：© 孤海 FOTO / goohai，GPL-3.0-or-later；
- RefMod（无训练参考模块）：© Luisa (luisacaotica)，MIT；
- 本合并版本按 GPL-3.0-or-later 发布，详见 `LICENSE` 与 `THIRD_PARTY_NOTICES.md`。
