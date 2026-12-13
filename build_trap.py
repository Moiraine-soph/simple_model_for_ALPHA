# -*- coding: utf-8 -*-
"""
ALPHA 反氢磁阱 —— MuJoCo 三维结构建模（细节完善版）
=====================================================================
依据论文：
  W. Bertsche et al., "A magnetic trap for antihydrogen confinement",
  Nuclear Instruments and Methods in Physics Research A 566 (2006) 746-756

本版相对初版做了三处关键修正，均严格依据论文正文：

  A. 方位角信息 (Sec.2.3, Fig.4, Fig.5)
     - 八极是 cos4θ 分布：8 个极每 45° 反号（4 正 4 负交替）；
     - 相邻层“azimuthally staggering ... by 45°”，即层间错开 45°，
       同时“reversing the winding direction”。二者合起来的净效果是：
       固定方位角处【各层电流同向叠加】→ 纯 cos4θ 八极场；
       而两端的环向电流逐层反向 → 抵消轴向场。
       数学上第 L 层第 j 极的电流符号 = sign(cos(4theta)) = (-1)^(j+L)。
     - 论文 Fig.5 的三个子图对应方位角 +22.5° / 0° / -22.5°，
       其中 ±22.5° 是磁力线“漏孔”(holes) 所在方向 —— 本版用红点标出。

  B. 重叠方式 (Sec.2.3.2, Sec.2.5, Sec.2.1.3)
     - 镜像线圈外移，只与八极“端部匝”(end turns) 重叠，不压在直线段上；
     - 八极之外骨架加厚到 2.5 mm（其余处 1.25 mm）；
     - 内螺线管“adjacent to one of the mirrors”，与外螺线管叠加成 3 T；
     - 探测器“just outside the magnet coils”。

  C. 内部精细结构 (Sec.2.2, 2.3, 2.4, 2.5, 2.6, 2.7)
     - 电缆为 7 股绞缆，含绝缘与 B-stage 环氧外径 1.156 mm；
     - 八极共 8 层，每层每极匝数依次为 11,11,13,13,15,15,15,15；
     - 蛇形(serpentine)绕法：相邻极在端部交替连接；
     - 镜像线圈 4 层 × 30 匝，共 2 个，中心间距 274 mm；
     - 内螺线管 8 层，远端“extra turns and two layers”；
     - 一对电流引线在 r=44 mm 处以相反方向载 750 A（偶极误差场来源）。

用法（PyCharm 中配置好带 mujoco 的解释器后直接运行）：
  python build_trap.py              # 生成模型 + 渲染预览图 + 打开交互窗口
  python build_trap.py --no-viewer   # 只生成模型与预览图，不开窗口
  python build_trap.py --viewer-only # 只打开交互窗口
"""

import argparse
import math
import os

import mujoco
from mujoco import mjtGeom, mjtObj
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
TAU = 2.0 * math.pi

# =====================================================================
# 一、论文给出的几何参数（米）
# =====================================================================
CABLE_D = 0.001156          # 7 股电缆含绝缘和 B-stage 环氧的外径 (Sec.2.2)
CABLE_R = CABLE_D / 2.0

P = {
    # --- 八极线圈 (Sec.2.3 / 2.3.1 / 4.1) ---
    "oct_r_in":   0.025,    # 线圈内半径 25 mm
    "oct_len":    0.350,    # 原型长度约 350 mm
    "oct_layers": 8,        # 8 层（外层贡献按 r^-3 快速衰减）
    "oct_wires":  [11, 11, 13, 13, 15, 15, 15, 15],  # 每层每极匝数 (Sec.2.3)
    "form_t":     0.00125,  # 316LN 骨架 1.25 mm
    "form_t_mirror": 0.0025,  # 镜像区骨架加厚到 2.5 mm (Sec.2.3.2)
    "wall_t":     0.0010,   # 真空壁（八极直接绕其上，Sec.2.3.1）
    "electrode_r": 0.0225,  # 电极内壁 rw = 25 - 2.5 mm

    # --- 镜像线圈 (Sec.2.4 / 2.3.2) ---
    "mirror_mean_r": 0.0435,  # 平均半径 43.5 mm
    "mirror_sep":    0.274,   # 中心到中心 274 mm
    "mirror_layers": 4,
    "mirror_turns":  30,

    # --- 螺线管 / 等离子体 (Sec.2.5) ---
    "ext_sol_r":    0.060,   # 大直径外螺线管（1 T 本底）半径
    "ext_sol_len":  0.700,   # 覆盖 Fig.6 中约 ±350 mm 的坪区
    "int_sol_r":    0.0435,  # 小直径内螺线管（加 2 T），紧靠镜像线圈
    "int_sol_layers": 8,
    "int_sol_z0":  -0.155,   # 从 -z 镜像线圈外侧开始
    "int_sol_z1":  -0.455,   # 300 mm 长的 3 T 反质子捕获区
    "extra_layers": 2,       # 远端再加 2 层补偿场衰减 (Sec.2.5)
    "plasma_r":     0.0045,  # r0 ≈ 0.2 rw

    # --- 探测器 / 引线 (Sec.2.1.3 / 2.7) ---
    "detector_r":  0.076,    # 位置灵敏探测器，置于线圈外侧
    "detector_len": 0.700,
    "lead_r":      0.044,    # 电流引线位于 r=44 mm (Sec.2.7)
}

C = {
    "oct_pos":   (0.90, 0.38, 0.08, 1.0),   # 八极正向电流 —— 铜橙
    "oct_neg":   (0.10, 0.42, 0.88, 1.0),   # 八极反向电流 —— 蓝
    "oct_link":  (0.35, 0.35, 0.35, 1.0),   # 层间跨接 —— 深灰
    "mirror":    (0.95, 0.62, 0.12, 1.0),   # 镜像线圈 —— 金黄
    "ext_sol":   (0.42, 0.28, 0.18, 1.0),   # 外螺线管 —— 深铜
    "int_sol":   (0.08, 0.72, 0.55, 1.0),   # 内螺线管 —— 青绿
    "electrode": (0.62, 0.66, 0.72, 0.26),  # 电极 —— 半透明钢灰
    "wall":      (0.55, 0.70, 0.85, 0.10),  # 真空壁 —— 半透明浅蓝
    "form":      (0.50, 0.53, 0.58, 0.13),  # 316LN 骨架 —— 半透明灰
    "plasma":    (0.95, 0.15, 0.50, 0.45),  # 等离子体 —— 品红半透明
    "detector":  (0.15, 0.70, 0.30, 0.06),  # 探测器 —— 很淡的绿
    "hole":      (1.00, 0.10, 0.10, 0.90),  # ±22.5° 漏孔标记 —— 红
    "lead":      (0.55, 0.25, 0.75, 1.0),   # 电流引线 —— 紫
    "axis":      (0.80, 0.80, 0.80, 0.40),  # 阱轴参考线
}


# =====================================================================
# 二、合并网格工具：把成百上千根线段合并为少量 mesh，渲染更快
# =====================================================================
class MeshBuilder:
    """累积顶点/三角面，最后一次性注册为 MuJoCo mesh。"""

    def __init__(self):
        self.v = []
        self.f = []

    def _add(self, verts, faces):
        off = len(self.v) // 3
        self.v.extend(verts)
        self.f.extend([off + i for i in faces])

    def torus(self, R, tube, cx=0.0, cy=0.0, cz=0.0,
              n_major=40, n_minor=8, a0=0.0, a1=None):
        """圆环；a0/a1 给定时生成一段圆弧（用于蛇形端部连接）。"""
        if a1 is None:
            a1 = TAU
            closed = True
        else:
            closed = False
        n = n_major
        verts = []
        for i in range(n):
            u = a0 + (a1 - a0) * i / n
            for j in range(n_minor):
                vv = TAU * j / n_minor
                rr = R + tube * math.cos(vv)
                verts += [cx + rr * math.cos(u), cy + rr * math.sin(u),
                          cz + tube * math.sin(vv)]
        faces = []
        for i in range(n if closed else n - 1):
            for j in range(n_minor):
                a = i * n_minor + j
                b = ((i + 1) % n) * n_minor + j
                c = ((i + 1) % n) * n_minor + (j + 1) % n_minor
                d = i * n_minor + (j + 1) % n_minor
                faces += [a, b, c, a, c, d]
        self._add(verts, faces)

    def cylinder(self, x, y, z0, z1, r, nseg=10):
        """沿 Z 的细圆柱（八极的轴向导线）。"""
        verts = []
        for z in (z0, z1):
            for k in range(nseg):
                a = TAU * k / nseg
                verts += [x + r * math.cos(a), y + r * math.sin(a), z]
        faces = []
        for k in range(nseg):
            k1 = (k + 1) % nseg
            faces += [k, k1, nseg + k1, k, nseg + k1, nseg + k]
        c0 = len(verts) // 3
        verts += [x, y, z0]
        c1 = len(verts) // 3
        verts += [x, y, z1]
        for k in range(nseg):
            k1 = (k + 1) % nseg
            faces += [c0, k1, k]
            faces += [c1, nseg + k, nseg + k1]
        self._add(verts, faces)

    def tube(self, r_in, r_out, z0, z1, nseg=48):
        """空心薄壁圆筒：真空壁、骨架、电极、探测器外壳。"""
        verts = []
        for r, z in [(r_out, z0), (r_out, z1), (r_in, z0), (r_in, z1)]:
            for k in range(nseg):
                a = TAU * k / nseg
                verts += [r * math.cos(a), r * math.sin(a), z]
        faces = []
        for k in range(nseg):
            k1 = (k + 1) % nseg
            faces += [k, k1, nseg + k1, k, nseg + k1, nseg + k]                    # 外壁
            faces += [2 * nseg + k1, 2 * nseg + k, 3 * nseg + k,                   # 内壁（反向）
                      2 * nseg + k1, 3 * nseg + k, 3 * nseg + k1]
            faces += [k, 2 * nseg + k, 2 * nseg + k1, k, 2 * nseg + k1, k1]        # 下端环
            faces += [nseg + k, nseg + k1, 3 * nseg + k1,                          # 上端环
                      nseg + k, 3 * nseg + k1, 3 * nseg + k]
        self._add(verts, faces)

    def emit(self, spec, name):
        if not self.v:
            return None
        spec.add_mesh(name=name, uservert=self.v, userface=self.f)
        return name


def add_mesh_geom(world, spec, mb, name, rgba):
    meshname = mb.emit(spec, "mesh_" + name)
    if meshname:
        world.add_geom(name=name, type=mjtGeom.mjGEOM_MESH, meshname=meshname,
                       pos=[0, 0, 0], rgba=rgba, contype=0, conaffinity=0)


# =====================================================================
# 三、构建模型
# =====================================================================
def build_spec():
    """构建静态装置的 MjSpec（不编译、不写盘），供动画脚本追加动态体。"""
    spec = mujoco.MjSpec()
    spec.modelname = "ALPHA_antihydrogen_magnetic_trap"
    spec.visual.global_.offheight = 900
    spec.visual.global_.offwidth = 1600
    spec.visual.headlight.ambient = [0.55, 0.55, 0.55]
    spec.visual.headlight.diffuse = [0.85, 0.85, 0.85]
    spec.visual.headlight.specular = [0.30, 0.30, 0.30]

    world = spec.worldbody
    half = P["oct_len"] / 2.0

    # ---------- 1) 真空壁 / 316LN 骨架 / 分段电极 / 等离子体 ----------
    # 径向堆叠（由内向外）：电极内壁 22.5 mm → 电极外壁 22.75 mm →
    # 骨架 22.75~24.0 mm (1.25 mm) → 真空壁 24.0~25.0 mm → 八极内半径 25 mm
    mb = MeshBuilder(); mb.tube(0.0240, 0.0250, -half, half)
    add_mesh_geom(world, spec, mb, "vacuum_wall", C["wall"])

    mb = MeshBuilder(); mb.tube(0.02275, 0.0240, -half, half)
    add_mesh_geom(world, spec, mb, "coil_form_125mm", C["form"])

    # 镜像线圈所在处骨架加厚到 2.5 mm（Sec.2.3.2）
    for sgn, tag in [(-1, "left"), (1, "right")]:
        zc = sgn * (half + 0.020)
        mb = MeshBuilder(); mb.tube(0.0220, 0.0245, zc - 0.020, zc + 0.020)
        add_mesh_geom(world, spec, mb, "coil_form_mirror_" + tag, C["form"])

    # 彭宁阱电极分成 4 段，段间留缝
    seg_len = P["oct_len"] / 4.0 * 0.88
    for k in range(4):
        zc = -half + (k + 0.5) * (P["oct_len"] / 4.0)
        mb = MeshBuilder(); mb.tube(P["electrode_r"], 0.02275,
                                    zc - seg_len / 2.0, zc + seg_len / 2.0)
        add_mesh_geom(world, spec, mb, "electrode_%d" % (k + 1), C["electrode"])

    world.add_geom(name="plasma_column", type=mjtGeom.mjGEOM_CYLINDER,
                   size=[P["plasma_r"], 0.10], pos=[0, 0, 0],
                   rgba=C["plasma"], contype=0, conaffinity=0)

    # ---------- 2) 八极：8 层，层间错开 45°，每层每极 11/11/13/13/15/15/15/15 匝 ----------
    wire_z0, wire_z1 = -half + 0.007, half - 0.007
    arc_halfwidth = []  # 每层导线束的半角宽，供端部弧连接使用
    for layer in range(P["oct_layers"]):
        R = P["oct_r_in"] + CABLE_R + layer * CABLE_D
        N = P["oct_wires"][layer]
        dtheta = (CABLE_D * 1.02) / R       # 相邻匝角间距 ≈ 电缆直径 / 半径
        arc_halfwidth.append((N - 1) / 2.0 * dtheta)

        pos_mb, neg_mb = MeshBuilder(), MeshBuilder()
        for leg in range(8):
            # 层间错开 45°：第 layer 层第 leg 极位于 theta=(leg+layer)*45°
            theta0 = TAU * (leg + layer) / 8.0
            # 【关键修正】八极场要求面电流 K_z(theta) ∝ cos(4theta)，
            # 故该极电流符号 = sign(cos(4*theta)) = (-1)^(leg+layer)。
            # 只有“错开45° + 电流符号随层交替”，固定方位角处各层电流才【同向叠加】，
            # 形成纯 cos4theta 八极场；同时两端环向电流逐层反向 → 抵消轴向场。
            # （旧版误用 leg%2，使奇数层反号、场自相抵消，八极特征被抹平。）
            target = pos_mb if (leg + layer) % 2 == 0 else neg_mb
            for m in range(N):
                th = theta0 + (m - (N - 1) / 2.0) * dtheta
                target.cylinder(R * math.cos(th), R * math.sin(th),
                                wire_z0, wire_z1, CABLE_R, nseg=10)
        add_mesh_geom(world, spec, pos_mb, "oct_L%d_pos" % (layer + 1), C["oct_pos"])
        add_mesh_geom(world, spec, neg_mb, "oct_L%d_neg" % (layer + 1), C["oct_neg"])

    # ---------- 3) 蛇形端部弧：相邻极交替在一端相连 ----------
    for layer in range(P["oct_layers"]):
        R = P["oct_r_in"] + CABLE_R + layer * CABLE_D
        hw = arc_halfwidth[layer]
        pos_mb, neg_mb = MeshBuilder(), MeshBuilder()
        for end, z_end in [("low", -half + 0.003), ("high", half - 0.003)]:
            for p in range(4):
                j = 2 * p if end == "low" else 2 * p + 1
                j2 = (j + 1) % 8
                a0 = TAU * (j + layer) / 8.0 + hw
                a1 = TAU * (j2 + layer) / 8.0 - hw
                if a1 <= a0:
                    a1 += TAU
                # 与导线束一致的符号：(-1)^(j+layer)
                target = pos_mb if (j + layer) % 2 == 0 else neg_mb
                target.torus(R, CABLE_R, cz=z_end, n_major=14, n_minor=8,
                             a0=a0, a1=a1)
        add_mesh_geom(world, spec, pos_mb, "oct_L%d_endcap_pos" % (layer + 1), C["oct_pos"])
        add_mesh_geom(world, spec, neg_mb, "oct_L%d_endcap_neg" % (layer + 1), C["oct_neg"])

    # 层间跨接（蛇形走线从一层过渡到下一层）
    for layer in range(P["oct_layers"] - 1):
        R0 = P["oct_r_in"] + CABLE_R + layer * CABLE_D
        R1 = P["oct_r_in"] + CABLE_R + (layer + 1) * CABLE_D
        world.add_geom(name="oct_interlayer_%d" % (layer + 1),
                       type=mjtGeom.mjGEOM_CAPSULE,
                       fromto=[R0, 0, half - 0.003, R1, 0, half - 0.003],
                       size=[CABLE_R * 0.9], rgba=C["oct_link"],
                       contype=0, conaffinity=0)

    # ---------- 4) 镜像线圈：2 个 × (4 层 × 30 匝)，只与八极端部匝重叠 ----------
    zm = P["mirror_sep"] / 2.0
    for sgn, tag in [(-1, "left"), (1, "right")]:
        zc = sgn * zm
        for layer in range(P["mirror_layers"]):
            R = P["mirror_mean_r"] + (layer - 1.5) * CABLE_D
            mb = MeshBuilder()
            for t in range(P["mirror_turns"]):
                z = zc + (t - (P["mirror_turns"] - 1) / 2.0) * CABLE_D
                mb.torus(R, CABLE_R * 0.98, cz=z, n_major=36, n_minor=8)
            add_mesh_geom(world, spec, mb, "mirror_%s_L%d" % (tag, layer + 1), C["mirror"])

    # ---------- 5) 外螺线管：大直径，1 T 本底场 ----------
    mb = MeshBuilder()
    n_ext = 20
    for i in range(n_ext):
        z = -P["ext_sol_len"] / 2.0 + P["ext_sol_len"] * i / (n_ext - 1)
        mb.torus(P["ext_sol_r"], 0.0025, cz=z, n_major=48, n_minor=10)
    add_mesh_geom(world, spec, mb, "external_solenoid", C["ext_sol"])

    # ---------- 6) 内螺线管：8 层，远端再加 2 层 (Sec.2.5) ----------
    for layer in range(P["int_sol_layers"]):
        R = P["int_sol_r"] + CABLE_R + layer * CABLE_D
        mb = MeshBuilder()
        n_turns = 20
        for t in range(n_turns):
            z = P["int_sol_z0"] + (P["int_sol_z1"] - P["int_sol_z0"]) * t / (n_turns - 1)
            mb.torus(R, CABLE_R * 0.95, cz=z, n_major=36, n_minor=8)
        add_mesh_geom(world, spec, mb, "internal_sol_L%d" % (layer + 1), C["int_sol"])

    for e in range(P["extra_layers"]):
        R = P["int_sol_r"] + CABLE_R + (P["int_sol_layers"] + e) * CABLE_D
        mb = MeshBuilder()
        n_turns = 8
        z_far = P["int_sol_z1"]
        for t in range(n_turns):
            z = z_far - 0.060 + 0.060 * t / (n_turns - 1)
            mb.torus(R, CABLE_R * 0.95, cz=z, n_major=36, n_minor=8)
        add_mesh_geom(world, spec, mb, "internal_sol_extra%d" % (e + 1), C["int_sol"])

    # ---------- 7) 电流引线：r=44 mm，相距一根电缆直径，反向 750 A (Sec.2.7) ----------
    for k, ang in enumerate([0.0, CABLE_D / P["lead_r"]]):
        x = P["lead_r"] * math.cos(ang)
        y = P["lead_r"] * math.sin(ang)
        world.add_geom(name="current_lead_%d" % (k + 1),
                       type=mjtGeom.mjGEOM_CAPSULE,
                       fromto=[x, y, -0.30, x, y, 0.30],
                       size=[CABLE_R * 0.8], rgba=C["lead"],
                       contype=0, conaffinity=0)

    # ---------- 8) ±22.5° 漏孔标记（Fig.5 中反氢可能逃逸的方位） ----------
    idx = 0
    for z in (-zm, zm):
        for deg in (22.5, -22.5):
            a = math.radians(deg)
            r = 0.023
            idx += 1
            world.add_geom(name="trap_hole_%d" % idx,
                           type=mjtGeom.mjGEOM_SPHERE, size=[0.0022],
                           pos=[r * math.cos(a), r * math.sin(a), z],
                           rgba=C["hole"], contype=0, conaffinity=0)

    # ---------- 9) 位置灵敏探测器（线圈外侧） ----------
    mb = MeshBuilder()
    mb.tube(P["detector_r"] - 0.001, P["detector_r"],
            -P["detector_len"] / 2.0, P["detector_len"] / 2.0)
    add_mesh_geom(world, spec, mb, "detector", C["detector"])

    # ---------- 10) 阱轴参考线 ----------
    world.add_geom(name="axis", type=mjtGeom.mjGEOM_CAPSULE,
                   fromto=[0, 0, -0.36, 0, 0, 0.36], size=[0.0009],
                   rgba=C["axis"], contype=0, conaffinity=0)

    # ---------- 11) 预设相机 ----------
    import numpy as np
    def lookat_cam(name, pos, target=(0, 0, 0)):
        p = np.array(pos, dtype=float)
        t = np.array(target, dtype=float)
        forward = (t - p) / np.linalg.norm(t - p)
        up_hint = np.array([0, 0, 1.0])
        if abs(np.dot(forward, up_hint)) > 0.99:
            up_hint = np.array([0, 1.0, 0])
        xaxis = np.cross(forward, up_hint); xaxis /= np.linalg.norm(xaxis)
        yaxis = np.cross(forward, xaxis)
        world.add_camera(name=name, pos=list(p),
                         xyaxes=list(xaxis) + list(yaxis))

    lookat_cam("cam_iso",   (0.60, -0.75, 0.42))
    lookat_cam("cam_side",  (1.20, 0.00, 0.02))
    lookat_cam("cam_axial", (0.10, -0.10, 0.95))

    spec.option.gravity = [0, 0, 0]
    return spec


def build_model():
    """编译静态装置模型并写出 alpha_trap.xml。"""
    spec = build_spec()
    xml_path = os.path.join(HERE, "alpha_trap.xml")
    with open(xml_path, "w", encoding="utf-8") as f:
        f.write(spec.to_xml())

    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data, xml_path


# =====================================================================
# 四、渲染预览（三视图 + 核心结构视图）
# =====================================================================
def render_previews(model, data):
    heights, widths = 900, 1600
    renderer = mujoco.Renderer(model, height=heights, width=widths)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, cam)
    cam.lookat[:] = [0, 0, 0]

    # 外壳类部件（在部分视图中隐去以露出内部结构）
    hidden = {"vacuum_wall", "coil_form_125mm", "detector", "external_solenoid",
              "electrode_1", "electrode_2", "electrode_3", "electrode_4"}
    original = model.geom_rgba.copy()

    def hide_outer(yes):
        for i in range(model.ngeom):
            nm = mujoco.mj_id2name(model, mjtObj.mjOBJ_GEOM, i)
            model.geom_rgba[i, 3] = original[i, 3]
            if yes and (nm in hidden or (nm and nm.startswith("coil_form_mirror"))):
                model.geom_rgba[i, 3] = 0.0

    views = [
        ("preview_iso",   dict(distance=1.20, azimuth=42, elevation=-12), False),
        ("preview_side",  dict(distance=1.18, azimuth=0,  elevation=0),   False),
        ("preview_axial", dict(distance=0.26, azimuth=30, elevation=-88), True),
        ("preview_core",  dict(distance=1.00, azimuth=42, elevation=-12), True),
    ]
    out = []
    for name, cfg, hide in views:
        hide_outer(hide)
        cam.distance = cfg["distance"]
        cam.azimuth = cfg["azimuth"]
        cam.elevation = cfg["elevation"]
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera=cam)
        img = renderer.render()
        path = os.path.join(HERE, name + ".png")
        Image.fromarray(img).save(path)
        out.append(path)
    model.geom_rgba[:] = original
    return out


def compose_preview(paths):
    """把四视图拼成一张对照图。"""
    imgs = [Image.open(p) for p in paths]
    w, h = imgs[0].size
    scale = 0.5
    tw, th = int(w * scale), int(h * scale)
    small = [im.resize((tw, th)) for im in imgs]
    canvas = Image.new("RGB", (tw * 2, th * 2), (245, 245, 245))
    positions = [(0, 0), (tw, 0), (0, th), (tw, th)]
    labels = ["ISO - full", "SIDE - full",
              "AXIAL - azimuth / leak holes", "CORE - shells hidden"]
    d = ImageDraw.Draw(canvas)
    for im, pos, lab in zip(small, positions, labels):
        canvas.paste(im, pos)
        d.rectangle([pos[0] + 2, pos[1] + 2, pos[0] + 200, pos[1] + 24],
                    fill=(250, 250, 250))
        d.text((pos[0] + 8, pos[1] + 8), lab, fill=(20, 20, 20))
        d.rectangle([pos[0], pos[1], pos[0] + tw - 1, pos[1] + th - 1],
                    outline=(200, 200, 200))
    out = os.path.join(HERE, "preview_all.png")
    canvas.save(out)
    return out


# =====================================================================
# 四·补充、八极横截面示意图（教学用，把“八极”这一本质画清楚）
# =====================================================================
def render_octupole_diagram():
    """生成八极子横截面示意图：8 极 / cos4θ / 层间错开，一眼看清“八极”。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Wedge, Circle

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 6.0),
                                   subplot_kw={"aspect": "equal"})

    # ---- 左：八极横截面，8 个极每 45° 反号（第 L=0 层） ----
    r_in, r_out = 0.025, 0.0335
    for j in range(8):
        a1, a2 = j * 45.0 - 18.0, j * 45.0 + 18.0
        face = "#E67626" if j % 2 == 0 else "#2E78D8"   # 橙=+z, 蓝=-z
        ax1.add_patch(Wedge((0, 0), r_out, a1, a2, width=r_out - r_in,
                            facecolor=face, edgecolor="white", lw=1.5, alpha=0.93))
        th = np.deg2rad(j * 45.0)
        rm = (r_in + r_out) / 2
        sym = r"$\odot$" if j % 2 == 0 else r"$\otimes$"
        ax1.text(rm * np.cos(th), rm * np.sin(th), sym,
                 ha="center", va="center", fontsize=20, color="white")
        ax1.text((r_out + 0.0032) * np.cos(th), (r_out + 0.0032) * np.sin(th),
                 "%d°" % (j * 45), ha="center", va="center",
                 fontsize=9.5, color="#333")
    ax1.add_patch(Circle((0, 0), r_in, facecolor="#F2F2F2", edgecolor="#888", lw=1.2))
    ax1.text(0, 0, "阱轴\n(真空间)", ha="center", va="center", fontsize=10, color="#555")
    ax1.set_title("横截面：8 个极 / 每 45° 反号\n橙(点)=电流 +z　蓝(叉)=电流 −z",
                  fontsize=12.5)
    ax1.set_xlim(-0.042, 0.042); ax1.set_ylim(-0.041, 0.041); ax1.axis("off")

    # ---- 右：cos4θ 的 8 瓣场分布（八极场 B ∝ r³cos4θ） ----
    th = np.linspace(0, 2 * np.pi, 1200)
    R = 0.008 + 0.030 * np.abs(np.cos(4 * th))       # |cos4θ| → 8 瓣
    ax2.fill(R * np.cos(th), R * np.sin(th), color="#B98AD6", alpha=0.35)
    ax2.plot(R * np.cos(th), R * np.sin(th), color="#7A3DB8", lw=2)
    for j in range(8):
        a = np.deg2rad(j * 45.0)
        ax2.plot([0, 0.043 * np.cos(a)], [0, 0.043 * np.sin(a)],
                 "--", color="#BBB", lw=0.8)
    ax2.add_patch(Circle((0, 0), 0.004, color="#E67626", alpha=0.7))
    ax2.set_title("场分布 B ∝ r³cos(4θ)：8 瓣\n沿圆周 4 正 4 负交替 → “八极”",
                  fontsize=12.5)
    ax2.set_xlim(-0.046, 0.046); ax2.set_ylim(-0.045, 0.045); ax2.axis("off")

    fig.suptitle("ALPHA 磁阱的八极子 (octupole) —— 为什么叫“八极”",
                 fontsize=15, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out = os.path.join(HERE, "octupole_cross_section.png")
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)
    return out


# =====================================================================
# 五、交互查看
# =====================================================================
def launch_viewer(model, data):
    try:
        import mujoco.viewer
    except Exception as e:
        print("[提示] 当前环境不支持交互窗口：%s" % e)
        return
    print("打开 MuJoCo 交互窗口…… 关闭窗口后脚本结束。")
    with mujoco.viewer.launch_passive(model, data) as v:
        v.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        v.cam.distance = 1.20
        v.cam.azimuth = 42
        v.cam.elevation = -12
        v.cam.lookat[:] = [0, 0, 0]
        while v.is_running():
            mujoco.mj_forward(model, data)
            v.sync()


# =====================================================================
# 六、主流程
# =====================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-viewer", action="store_true", help="只生成模型与预览图")
    ap.add_argument("--viewer-only", action="store_true", help="只打开交互窗口")
    args = ap.parse_args()

    model, data, xml_path = build_model()
    print("模型已生成：%s" % xml_path)
    print("geoms=%d  meshes=%d  cameras=%d" % (model.ngeom, model.nmesh, model.ncam))

    if not args.viewer_only:
        paths = render_previews(model, data)
        combo = compose_preview(paths)
        diagram = render_octupole_diagram()
        print("预览图：")
        for p in paths:
            print("  " + p)
        print("  汇总图：" + combo)
        print("  八极示意图：" + diagram)

    if not args.no_viewer:
        launch_viewer(model, data)


if __name__ == "__main__":
    main()
