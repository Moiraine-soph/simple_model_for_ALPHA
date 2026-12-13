# ALPHA 反氢磁阱 —— MuJoCo 三维结构（细节完善版）

依据论文 W. Bertsche et al., *A magnetic trap for antihydrogen confinement*,
Nucl. Instr. and Meth. A **566** (2006) 746–756 构建。

本版按论文正文逐项核对了**方位角信息、重叠方式、内部精细结构**，修正了初版中
过于简化的部分。所有修改均可在 `build_trap.py` 的注释中找到对应论文章节。

## 一、细节核对表（论文 → 模型）

### 1. 方位角信息

| 论文原文要点 | 章节 | 模型实现 |
|---|---|---|
| 八极场为 cos4θ 分布，8 个极每 45° 电流反号 | 2.1.2、2.3 | 8 个极均匀分布在 0°/45°/…/315°；相邻极用橙/蓝区分电流方向 |
| “azimuthally staggering adjacent layers by 45°”，同时“reversing the winding direction”，使两端环向电流逐层反向，抵消轴向场 | 2.3 | **8 层，每层整体转过 45°**；第 L 层第 j 极电流符号 = sign[cos(4θ)] = (−1)^(j+L)。净效果：同一方位角处**各层电流同向叠加**（轴向视图里同一扇区 8 层同色，橙/蓝严格交替成 8 个极），同时两端环向电流逐层反向抵消轴向场。**这是最关键修正**——早一版误用 (−1)^j，使奇数层反号、自身抵消，八极特征被抹平 |
| 调整每层匝数与匝间距，使 cos4θ 尽量纯、抑制 cos12θ 谐波 | 2.3 | 每层每极匝数取论文给出的 11,11,13,13,15,15,15,15；匝间距按 `电缆直径/该层半径` 自动计算 |
| Fig.5 的三个截面分别位于 +22.5° / 0° / −22.5°；±22.5° 鞍点处存在反氢逃逸“漏孔” | 2.3.2 | **4 个红点标记**（z=±137 mm、θ=±22.5°、r=23 mm），轴向视图中可见 |
| 一对引线在 r=44 mm 处以相反方向载 750 A，产生偶极误差场 | 2.7 | 两根紫色细线，位于 r=44 mm，间距为一根电缆直径 |

### 2. 重叠方式

| 论文原文要点 | 章节 | 模型实现 |
|---|---|---|
| 镜像线圈“placed ... outward so they overlap only the end turns of the octupole”，避免压在直线段上导致骨架受压过大 | 2.3.2 | 镜像线圈中心 z=±137 mm，轴向宽度约 34.7 mm（30 匝×1.156 mm），仅覆盖八极端部（八极半长 175 mm） |
| 镜像区骨架加厚到 2.5 mm（八极主体为 1.25 mm 316LN） | 2.3.1、2.3.2 | 两端各有一段 2.5 mm 厚的半透明骨架筒 |
| 大直径外螺线管“surrounding the mirror and octupole”，产生 1 T 本底场 | 2.5 | 外螺线管半径 60 mm、长 700 mm，包围整个磁阱组件 |
| 小直径内螺线管“adjacent to one of the mirrors”，叠加成 300 mm 长的 3 T 反质子捕获区 | 2.5 | 内螺线管从 z=−155 mm 延伸到 −455 mm（300 mm），紧靠 −z 侧镜像线圈，半径 43.5 mm |
| 探测器“just outside the magnet coils” | 2.1.3 | 半径 76 mm 的半透明外壳，位于线圈外侧 |

### 3. 内部精细结构

| 论文原文要点 | 章节 | 模型实现 |
|---|---|---|
| 7 股绞缆，含绝缘与 B-stage 环氧外径 1.156 mm；NbTi 丝嵌在铜基体中 | 2.2、Fig.3 | 所有导线截面半径取 0.578 mm（1.156/2），电缆直径在参数中显式定义 |
| 八极共 8 层；每层每极匝数 11,11,13,13,15,15,15,15 | 2.3 | 8 层×8 极，逐层按该匝数生成轴向导线，共 864 根，合并为 16 个 mesh |
| 蛇形(serpentine)绕法，而非常见的 racetrack | 2.3、Fig.4 | 相邻极在两端交替用圆弧连接；层间用深灰跨接线过渡 |
| 镜像线圈 4 层×30 匝，中心间距 274 mm，750 A | 2.4 | 2 个镜像线圈，各 4 层，每层 30 个圆环，共 240 匝 |
| 内螺线管 8 层，远端“adding several extra turns and two layers”补偿场衰减 | 2.5 | 8 层主体 + 远端 2 个附加层（每层 8 匝） |
| 径向堆叠：电极内壁 22.5 mm；骨架 1.25 mm；真空壁；八极直接绕在真空壁上 | 2.3.1 | 由内到外依次建出电极(22.5–22.75)、骨架(22.75–24.0)、真空壁(24.0–25.0)、八极内半径 25.0 mm |
| 彭宁阱分段电极 | 2.1.1 | 4 段电极筒，段间留缝 |
| 等离子体半径 r₀ ≈ 0.2 r_w ≈ 4.5 mm | 2.1.2 | 品红半透明细柱，半径 4.5 mm |

## 二、如何用 PyCharm 运行

复用已配置的解释器（含 MuJoCo 4.0.0）：
`C:\Users\HP\PycharmProjects\WelcomeScreen\.venv`

1. PyCharm 打开本目录 `C:\Users\HP\PycharmProjects\ALPHA_MuJoCo_Trap`。
2. 若解释器未自动识别：`File → Settings → Project → Python Interpreter` →
   `Add Interpreter → Existing environment`，路径填
   `C:\Users\HP\PycharmProjects\WelcomeScreen\.venv\Scripts\python.exe`。
3. 右键 `build_trap.py` → `Run 'build_trap'`。脚本会生成 `alpha_trap.xml`、
   四张预览图，并打开 MuJoCo 交互窗口。

```bash
python build_trap.py                # 生成 + 渲染 + 交互窗口
python build_trap.py --no-viewer    # 只生成模型与预览图
python build_trap.py --viewer-only  # 只打开交互窗口
```

交互操作：左键旋转、滚轮缩放、右键平移；数字键 `1/2/3` 切换预设相机
`cam_iso`/`cam_side`/`cam_axial`。

## 三、颜色对照

| 颜色 | 含义 |
|---|---|
| 橙 / 蓝轴向细线 | 八极电流两个方向（cos4θ 相邻极反号；层间错开 45°） |
| 深灰短棒 | 八极层间跨接线（蛇形过渡） |
| 金黄圆环 | 镜像线圈（4 层×30 匝） |
| 深铜色大圆环 | 外螺线管（1 T 本底） |
| 青绿圆环 | 内螺线管（2 T，含远端附加层） |
| 红点 | ±22.5° 漏孔标记 |
| 紫色细线 | r=44 mm 电流引线 |
| 半透明钢灰 / 浅蓝 / 淡绿 | 电极 / 真空壁与骨架 / 探测器 |
| 品红细柱 | 等离子体柱 |

## 四、产物文件

- `build_trap.py` —— 建模脚本（含逐条论文出处注释）
- `alpha_trap.xml` —— MJCF 模型，75 个几何体、60 个网格、3 个预设相机，可独立加载
- `preview_iso.png` / `preview_side.png` / `preview_axial.png` / `preview_core.png`
- `preview_all.png` —— 四视图汇总（轴向视图隐去外壳，便于看方位角和漏孔）
- `octupole_cross_section.png` —— **八极横截面示意图**：8 个交替极（⊙/⊗ 电流方向）+ cos4θ 八瓣场分布，一眼看懂“为什么叫八极”

> 说明：论文明确给出的尺寸（25 mm 八极内半径、274 mm 镜像间距、43.5 mm 镜像半径、
> 1.25 mm 骨架、2.5 mm 镜像区骨架、300 mm 捕获区等）均已采用。外螺线管与探测器
> 的半径、长度论文未精确标注，按正文与 Fig.6 比例近似；内螺线管每层的可视匝数
> 用 20 圈示意（真实为数百匝），仅用于结构学习，不代表工程图纸。
