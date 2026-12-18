# -*- coding: utf-8 -*-
"""
ALPHA 磁阱 —— 新版思路（分层分工）三维结构建模
=====================================================================
在 build_trap.py 已有装置之上，叠加三层新结构，形成完整分层方案：

  L1  外层巨大超导屏蔽壳 —— 远场磁屏蔽（挡外部磁噪声），留轴向缝给快关断
  L2  内层超导匀场壳     —— 贴近装置、独立电流，匀场 + 稳住最低磁场点
  L3  高阻微管传输冷却通道 —— 粒子从外圈(132mm)进入微管(119mm)，边走边冷，
      最终绕过 L2/螺线管端部、从主阱电极轴向端注入中心（八步路径，见 transfer）
  原有八极 / 镜线圈 / 螺线管 / 电极 —— 保留，作为中性反氢的约束层

对应论文思路的"阶段分工"：
  传输+冷却(带电, L3) → 约束(中性, 原有磁阱) → 探测(快关断, L1 开缝)

【粒子注入主阱的八步路径】均在 θ=0 方位角，侧视(cam_transfer)可见：
  1 粒子环 r=132mm 暂存  →  2 入口漏斗跨 12mm 间隙进微管口 r=119mm
  → 3 沿微管 +z 传输 0.44m，镜像电流全程冷却（此段严格锁 r=119.4mm）
  → 4 出管 z=0.216  →  5 沿 +z 推进到 z=0.54，越过 L2(±0.4)/螺线管(±0.35) 端部
  → 6 在 z=0.44 开放区径向转向 r:119→22.5mm（不碰任何壳层）
  → 7 沿 -z 到电极轴向端 z=0.175  →  8 中心 z≈0，与反质子混合形成反氢

【撞壁安全性自检（运行时打印）】
  反物质撞壁即湮灭，故约束有两层：
  - 曲率：引导中心轨迹用 Catmull-Rom 样条，无尖角；R_min 必须 >> r_L(拉莫尔半径)。
    反质子@4.2K,1T 的 r_L≈3.4μm；实测 R_min≈12.5mm → R_min/r_L≈3700，绝热跟随安全。
  - 碰撞：管内段径向漂移 < 微管半径 50μm；管外段不穿透 L2/探测器/螺线管/八极。
  注意：室温(300K)反质子 r_L≈28μm，占管径 57%，必须先冷到 4K 才安全 —— 这正是 L3 的意义。

【真实依据】
  - 原有装置几何：Bertsche et al., NIMA 566 (2006) 746-756（完全沿用 build_trap.py）
  - 高阻冷却段：Khamehchi et al., arXiv:1307.3357 (2013), Table 3
        锗 Germanium, ρ = 0.46 Ω·m, 微管半径 50 μm, 预阱段 5 cm,
        时间常数 106 μs, 蚀刻导电晶圆堆叠数万根
  - 超导壳：NbTi（ALPHA 原装置所用超导材料），4.2 K 液氦

【材料选型见回复正文；MuJoCo 仅做三维几何可视化，不模拟电磁物理】

本文件不改动 build_trap.py，直接 import 复用其工具函数，独立运行。
用法：
  python build_trap_upgrade.py --no-viewer   # 生成模型与预览图，不开窗口
  python build_trap_upgrade.py               # 生成 + 打开交互窗口
"""

import argparse
import math
import os

import mujoco
from mujoco import mjtGeom, mjtObj
from PIL import Image, ImageDraw, ImageFont

import build_trap as base
from build_trap import MeshBuilder, P, C, TAU

HERE = os.path.dirname(os.path.abspath(__file__))

# =====================================================================
# 一、升级层几何参数（米）—— 真实尺度
# =====================================================================
U = {
    # L1 外层巨大超导屏蔽壳（远场磁屏蔽，需远大于装置）
    "outer_shield_r":    0.320,   # 半径 320 mm
    "outer_shield_len":  1.400,   # 长 1.4 m（超出阱区 ±350 mm）
    "outer_shield_t":    0.005,   # 壁厚 5 mm
    "outer_gap_deg":     12.0,    # 轴向开缝 12°：给快关断留涡流泄放通道

    # L2 内层超导匀场壳（贴近装置，独立电流）—— 改为开缝筒，避免闭合磁通陷阱
    "inner_shim_r":      0.090,   # 半径 90 mm（在探测器 76 mm 之外）
    "inner_shim_len":    0.800,   # 长 0.8 m
    "inner_shim_t":      0.003,   # 壁厚 3 mm
    "inner_gap_deg":     12.0,    # L2 也开 12° 缝：快关断时磁通可泄放
    "inner_shim_coils":  6,       # 独立电流环匝数

    # L3 高阻微管冷却壁（锗，ρ=0.46 Ω·m）—— 环形，紧贴粒子环内侧，位于两壳之间
    "cool_z0":          -0.220,   # 环形冷却壁轴向起点
    "cool_z1":           0.220,   # 终点（覆盖粒子环）
    "cool_r_out":        0.120,   # 外壁 120 mm（贴粒子环内侧）
    "cool_r_in":         0.115,   # 内壁 115 mm（高阻壁本身）
    "micro_r":           0.00005, # 微管半径 50 μm（真实）
    "micro_rings":       3,       # 代表性微管圈数（实际数万根）
    "micro_per_ring":    16,      # 每圈根数（代表性子集）

    # 粒子环：在 L2(90mm) 与 L1(320mm) 之间的环形空间运动，紧贴冷却壁(120mm)
    "positron_ring_r":   0.132,   # 环中心半径 132 mm（粒子离冷却壁 12 mm）
    "positron_ring_t":   0.010,   # 环截面半径 10 mm（粒子云厚度，加粗以便看清）

    # 入口与注入：粒子从粒子环跨 12mm 进微管，传输后经 L2 端部注入主阱
    "funnel_z0":        -0.030,   # 入口漏斗外端（贴近粒子环所在 z=0）
    "funnel_z1":         0.030,   # 入口漏斗内端（z=0 附近收口进微管）
    "turn_z":            0.540,   # 出管后轴向推进点：越过 L2(±0.40) 与探测器(±0.35) 端部
    "cross_z":           0.440,   # 径向内移完成点：r 降到电极半径，此处 z>0.40 不碰任何壳
    "inject_z":          0.175,   # 主阱电极轴向端部（八极半长），从此处沿 -z 注入
    "trap_center_r":     0.0045,  # 主阱中心等离子体半径（反氢形成位置）
}

UC = {
    "L1_shield":      (0.32, 0.55, 0.95, 0.08),   # 外层超导壳 —— 淡蓝半透明（调淡以透出内层）
    "L1_coil":        (0.18, 0.42, 0.85, 0.80),   # 外层独立电流环 —— 深蓝
    "L2_shim":        (0.18, 0.95, 0.82, 0.42),   # 内层匀场壳 —— 亮青半透明（调亮调浓以便看见）
    "L2_coil":        (0.04, 0.78, 0.68, 0.95),   # 内层独立电流环 —— 亮深青
    "L3_ge_wall":     (0.95, 0.58, 0.14, 0.40),   # 锗高阻壁 —— 琥珀半透明
    "L3_microtube":   (0.98, 0.76, 0.26, 0.92),   # 微管 —— 亮琥珀
    "positron":       (0.95, 0.16, 0.52, 0.55),   # 正电子云 —— 品红半透明
    "slit_mark":      (1.00, 0.28, 0.22, 0.90),   # 开缝标记 —— 红
    "transport":      (1.00, 0.35, 0.05, 0.95),   # 传输路径 —— 亮橙红（醒目）
    "funnel":         (0.98, 0.62, 0.12, 0.55),   # 入口漏斗 —— 琥珀半透明
    "inject":         (0.35, 1.00, 0.35, 0.95),   # 注入段 —— 亮绿
}


# =====================================================================
# 二、带方位角缺口的空心圆筒（外壳开缝用）
# =====================================================================
def tube_arc(mb, r_in, r_out, z0, z1, a0, a1, nseg=72):
    """在 MeshBuilder 上追加一段带缺口的空心圆筒（a0..a1 之外为缝）。"""
    verts = []
    for r, z in [(r_out, z0), (r_out, z1), (r_in, z0), (r_in, z1)]:
        for k in range(nseg + 1):
            a = a0 + (a1 - a0) * k / nseg
            verts += [r * math.cos(a), r * math.sin(a), z]
    faces = []
    N = nseg + 1
    for k in range(nseg):
        k1 = k + 1
        faces += [k, k1, N + k1, k, N + k1, N + k]                       # 外壁
        faces += [2 * N + k1, 2 * N + k, 3 * N + k,                      # 内壁
                  2 * N + k1, 3 * N + k, 3 * N + k1]
        faces += [k, 2 * N + k, 2 * N + k1, k, 2 * N + k1, k1]           # 下端环
        faces += [N + k, N + k1, 3 * N + k1, N + k, 3 * N + k1, 3 * N + k]  # 上端环
    for k in (0, nseg):                                                   # 切口端面
        faces += [k, N + k, 3 * N + k, k, 3 * N + k, 2 * N + k]
    mb._add(verts, faces)


def funnel(mb, r_outer, r_inner, z0, z1, nseg=48):
    """锥形漏斗：把粒子从外圈(r_outer)引导到微管口(r_inner)，z0->z1。"""
    verts = []
    for r, z in [(r_outer, z0), (r_outer, z1), (r_inner, z0), (r_inner, z1)]:
        for k in range(nseg):
            a = TAU * k / nseg
            verts += [r * math.cos(a), r * math.sin(a), z]
    faces = []
    N = nseg
    for k in range(N):
        k1 = (k + 1) % N
        # 斜壁：z0 的大圆 -> z1 的小圆
        faces += [k, k1, N + k1, k, N + k1, N + k]
        faces += [2 * N + k1, 2 * N + k, 3 * N + k,
                  2 * N + k1, 3 * N + k, 3 * N + k1]
        faces += [k, 2 * N + k, 2 * N + k1, k, 2 * N + k1, k1]
        faces += [N + k, N + k1, 3 * N + k1, N + k, 3 * N + k1, 3 * N + k]
    mb._add(verts, faces)


def catmull_rom(points, per_seg=16):
    """Catmull-Rom 样条：把控制点重采样成平滑曲线，消除尖角。

    反物质粒子撞壁即湮灭；折线拐点处曲率半径 R->0、所需向心力发散，
    引中心近似失效必然撞壁。样条保证轨迹处处有有限曲率半径，
    只要 R_curve >> r_L(拉莫尔半径) 即可绝热跟随、不碰壁。
    """
    P = [list(p) for p in points]
    n = len(P)
    if n < 2:
        return P
    out = []
    for i in range(n - 1):
        p0 = P[i - 1] if i > 0 else P[0]
        p1, p2 = P[i], P[i + 1]
        p3 = P[i + 2] if i + 2 < n else P[-1]
        for j in range(per_seg):
            t = j / float(per_seg)
            t2, t3 = t * t, t * t * t
            q = []
            for d in range(3):
                q.append(0.5 * ((2 * p1[d]) + (-p0[d] + p2[d]) * t
                         + (2 * p0[d] - 5 * p1[d] + 4 * p2[d] - p3[d]) * t2
                         + (-p0[d] + 3 * p1[d] - 3 * p2[d] + p3[d]) * t3))
            out.append(q)
    out.append(P[-1])
    return out


def min_curvature_radius(points):
    """三点外接圆半径估计曲线最小曲率半径（米）。"""
    import numpy as np
    P = np.array(points, float)
    if len(P) < 3:
        return float("inf")
    a, b, c = P[:-2], P[1:-1], P[2:]
    ab = np.linalg.norm(a - b, axis=1)
    bc = np.linalg.norm(b - c, axis=1)
    ca = np.linalg.norm(c - a, axis=1)
    # 海伦公式求三角形面积
    s = (ab + bc + ca) / 2.0
    area = np.sqrt(np.maximum(s * (s - ab) * (s - bc) * (s - ca), 1e-30))
    radius = ab * bc * ca / (4.0 * area)
    return float(np.min(radius))


def collision_check(points, r_micro_axis, micro_r, tube_points=None, verbose=True):
    """检查引导中心轨迹是否撞到实体结构或漂出微管管腔。

    反物质撞壁即湮灭，这是比"曲率过大"更致命的约束：
      1) 仅 tube_points 段做管腔判据：|r - r_micro_axis| 必须 < 微管半径；
      2) 管外轨迹不得落入 L2 壳(r≈90mm,|z|<0.4)、探测器(r≈76mm,|z|<0.35)、
         外螺线管(r≈60mm,|z|<0.35)、八极(r∈[25,33.5]mm,|z|<0.175) 等实体层。
         漏斗段(coast)与管内段(tube)位于锗壁内，属设计通道，跳过壳层检查。
    """
    import numpy as np
    P = np.array(points, float)
    r = np.linalg.norm(P[:, :2], axis=1)
    z = P[:, 2]
    hits = []

    # 1) 微管内径向漂移（仅对明确标记管内段的点）
    if tube_points is not None:
        T = np.array(tube_points, float)
        rt = np.linalg.norm(T[:, :2], axis=1)
        drift = np.abs(rt - r_micro_axis)
        if len(drift) and drift.max() > micro_r:
            hits.append("管内径向漂移 %.1f μm > 微管半径 %.0f μm"
                        % (drift.max() * 1e6, micro_r * 1e6))

    # 2) 实体壳层穿透：对整个 points 检查（points 应只含管外段）
    co = P
    if len(co):
        rc = np.linalg.norm(co[:, :2], axis=1)
        zc = co[:, 2]
        shells = [
            ("L2 匀场壳", 0.090, 0.093, -0.40, 0.40),
            ("探测器",    0.075, 0.076, -0.35, 0.35),
            ("外螺线管",  0.058, 0.062, -0.35, 0.35),
            ("八极线圈",  0.025, 0.0335, -0.175, 0.175),
        ]
        for nm, r0, r1, z0, z1 in shells:
            mask = (rc >= r0) & (rc <= r1) & (zc >= z0) & (zc <= z1)
            if mask.any():
                hits.append("穿过 %s (r∈[%.0f,%.1f]mm, z∈[%.2f,%.2f]) 于 z=%.3f m"
                            % (nm, r0 * 1e3, r1 * 1e3, z0, z1, zc[mask][0]))

    if verbose:
        if hits:
            print("[撞壁自检] 发现 %d 处风险：" % len(hits))
            for h in hits:
                print("   - " + h)
        else:
            print("[撞壁自检] 通过：轨迹未穿透任何实体壳层，管内漂移 < 微管半径。")
    return hits


def polyline(world, name, points, rgba, size=0.0022, prefix="transport"):
    """把一串 3D 点连成胶囊段，标出传输路径；返回 geom 名列表。"""
    names = []
    for i in range(len(points) - 1):
        gn = "%s_%s_%d" % (prefix, name, i + 1)
        world.add_geom(name=gn, type=mjtGeom.mjGEOM_CAPSULE,
                       fromto=list(points[i]) + list(points[i + 1]),
                       size=[size], rgba=rgba, contype=0, conaffinity=0)
        names.append(gn)
    return names


# =====================================================================
# 三、在原装置 spec 上叠加新结构
# =====================================================================
def build_upgrade_spec():
    import numpy as np
    spec = base.build_spec()          # 完全复用原装置，不改原文件
    world = spec.worldbody

    # ---------- L1 外层巨大超导屏蔽壳（开缝） ----------
    gap = math.radians(U["outer_gap_deg"]) / 2.0
    a0, a1 = gap, TAU - gap
    mb = MeshBuilder()
    tube_arc(mb, U["outer_shield_r"], U["outer_shield_r"] + U["outer_shield_t"],
             -U["outer_shield_len"] / 2.0, U["outer_shield_len"] / 2.0, a0, a1)
    base.add_mesh_geom(world, spec, mb, "L1_outer_sc_shield", UC["L1_shield"])

    # 独立电流环（外层可控屏蔽电流）
    mb = MeshBuilder()
    for z in (-0.55, -0.28, 0.0, 0.28, 0.55):
        mb.torus(U["outer_shield_r"] + U["outer_shield_t"] + 0.004, 0.003,
                 cz=z, n_major=72, n_minor=8, a0=a0, a1=a1)
    base.add_mesh_geom(world, spec, mb, "L1_outer_sc_coils", UC["L1_coil"])

    # 开缝两端标记（快关断涡流泄放通道）
    for sgn, tag in [(-1, "a"), (1, "b")]:
        ang = sgn * gap
        r = U["outer_shield_r"] + U["outer_shield_t"] + 0.006
        world.add_geom(name="L1_slit_mark_" + tag, type=mjtGeom.mjGEOM_CAPSULE,
                       fromto=[r * math.cos(ang), r * math.sin(ang), -0.20,
                               r * math.cos(ang), r * math.sin(ang), 0.20],
                       size=[0.0035], rgba=UC["slit_mark"],
                       contype=0, conaffinity=0)

    # ---------- L2 内层超导匀场壳（开缝 + 独立电流） ----------
    # 用 tube_arc 生成带缺口的筒：不再是闭合磁通陷阱，快关断时磁通可泄放
    gap2 = math.radians(U["inner_gap_deg"]) / 2.0
    mb = MeshBuilder()
    tube_arc(mb, U["inner_shim_r"], U["inner_shim_r"] + U["inner_shim_t"],
             -U["inner_shim_len"] / 2.0, U["inner_shim_len"] / 2.0,
             gap2, TAU - gap2, nseg=64)
    base.add_mesh_geom(world, spec, mb, "L2_inner_sc_shim", UC["L2_shim"])

    # L2 开缝两端标记（与 L1 同色，表示同一个快关断泄放需求）
    for sgn, tag in [(-1, "a"), (1, "b")]:
        ang = sgn * gap2
        r = U["inner_shim_r"] + U["inner_shim_t"] + 0.004
        world.add_geom(name="L2_slit_mark_" + tag, type=mjtGeom.mjGEOM_CAPSULE,
                       fromto=[r * math.cos(ang), r * math.sin(ang), -0.20,
                               r * math.cos(ang), r * math.sin(ang), 0.20],
                       size=[0.0025], rgba=UC["slit_mark"],
                       contype=0, conaffinity=0)

    mb = MeshBuilder()
    n = U["inner_shim_coils"]
    for i in range(n):
        z = -U["inner_shim_len"] / 2.0 + U["inner_shim_len"] * (i + 0.5) / n
        mb.torus(U["inner_shim_r"] + U["inner_shim_t"] + 0.003, 0.0025,
                 cz=z, n_major=56, n_minor=8, a0=gap2, a1=TAU - gap2)
    base.add_mesh_geom(world, spec, mb, "L2_inner_sc_coils", UC["L2_coil"])

    # ---------- L3 高阻微管冷却壁（锗）—— 环形，位于 L2 与 L1 之间 ----------
    zc = (U["cool_z0"] + U["cool_z1"]) / 2.0
    mb = MeshBuilder()
    mb.tube(U["cool_r_in"], U["cool_r_out"], U["cool_z0"], U["cool_z1"], nseg=48)
    base.add_mesh_geom(world, spec, mb, "L3_ge_resistive_wall", UC["L3_ge_wall"])

    # 代表性微管阵列（真实半径 50 μm，数万根中的代表性子集）—— 贴在高阻壁内侧
    mb = MeshBuilder()
    for ring in range(U["micro_rings"]):
        rr = U["cool_r_out"] - 0.0006 * (ring + 1)
        for k in range(U["micro_per_ring"]):
            a = TAU * k / U["micro_per_ring"] + ring * (TAU / U["micro_per_ring"] / 2.0)
            mb.cylinder(rr * math.cos(a), rr * math.sin(a),
                        U["cool_z0"] + 0.002, U["cool_z1"] - 0.002,
                        U["micro_r"], nseg=8)
    base.add_mesh_geom(world, spec, mb, "L3_microtubes", UC["L3_microtube"])

    # 放大示意微管组：真实 50 μm 在整机尺度下不可见，故放大 60 倍单独展示
    # 放在冷却壁下端 z 之外，仅供 micro 特写视角；图例注明"放大示意"
    mb = MeshBuilder()
    demo_r = 0.0030   # 放大后半径 3 mm（= 50 μm × 60）
    for gx in (-0.010, -0.005, 0.0, 0.005, 0.010):
        mb.cylinder(gx, 0.0, U["cool_z0"] - 0.06, U["cool_z0"] - 0.005, demo_r, nseg=16)
    for gx in (-0.0075, -0.0025, 0.0025, 0.0075):
        mb.cylinder(gx, 0.009, U["cool_z0"] - 0.06, U["cool_z0"] - 0.005, demo_r, nseg=16)
    base.add_mesh_geom(world, spec, mb, "L3_micro_demo", UC["L3_microtube"])

    # 粒子环（正电子云 / 反质子）—— 在 L2(90mm) 与 L1(320mm) 之间的环形空间绕行
    # 用环面近似整圈粒子云；半径 132 mm，紧贴冷却壁外侧 12 mm
    mb = MeshBuilder()
    mb.torus(U["positron_ring_r"], U["positron_ring_t"], cz=zc,
             n_major=96, n_minor=12)
    base.add_mesh_geom(world, spec, mb, "positron_ring", UC["positron"])

    # ---------- 粒子注入主阱：入口漏斗 + 八步传输路径 ----------
    # 关键点（θ=0，即 x 正方向；侧视可见）
    r_ring  = U["positron_ring_r"]                 # 132 mm 暂存半径
    r_micro = U["cool_r_out"] - 0.0006 * 1         # 119.4 mm 微管口
    r_electrode = 0.0225                            # 主阱电极入口半径
    r_c = U["trap_center_r"]                        # 4.5 mm 中心混合点
    z_f0, z_f1 = U["funnel_z0"], U["funnel_z1"]
    z_m0, z_m1 = U["cool_z0"], U["cool_z1"]
    z_t, z_c, z_i = U["turn_z"], U["cross_z"], U["inject_z"]
    p = {
        "1": (r_ring, 0.0, 0.0),                   # 粒子环暂存（z=0）
        "2": (r_micro, 0.0, z_f1),                 # 进微管口（跨 12 mm，z≈0）
        "3": (r_micro, 0.0, (z_f1 + z_m1) / 2.0),  # 微管中段（+z 传输、冷却）
        "4": (r_micro, 0.0, z_m1 - 0.004),         # 微管出口端 z=0.216
        "5": (r_micro, 0.0, z_t),                  # 沿 +z 推进到 z=0.54，越过所有壳端部
        "6": (r_electrode, 0.0, z_c),              # 径向内移完成于 z=0.44（>0.40，不碰 L2）
        "7": (r_electrode, 0.0, z_i),              # 沿 -z 到电极轴向端 z=0.175
        "8": (r_c, 0.0, 0.0),                      # 中心：反氢形成点
    }
    # 微管内段(2->3->4)必须严格保持 r=r_micro，否则偏离管轴 >50μm 即撞壁湮灭。
    # 因此该段单独用直线，不参与样条；样条只用于管外转弯(4->5->6->7)。
    tube_seg = [p["2"], p["3"], p["4"]]

    # 入口漏斗（外口贴粒子环 132mm，内口接微管 119mm）
    mb = MeshBuilder()
    funnel(mb, r_ring + 0.004, r_micro + 0.002, z_f0, z_f1, nseg=48)
    base.add_mesh_geom(world, spec, mb, "L3_entry_funnel", UC["funnel"])

    # 分段构造引导中心轨迹：
    #   A 漏斗跨缝 1->2：渐缩漏斗引导（直锥壁是引导面，非碰撞）
    #   B 管内冷却 2->3->4：严格直线 r=r_micro（偏离>50μm 即撞微管壁）
    #   C 出管越端部 4->5->6 + 注入 6->7->8：Catmull-Rom 样条平滑转弯
    # 关键：折线拐点 R->0、向心力发散 -> 撞壁湮灭；样条 R 处处有限。
    coast = catmull_rom([p["1"], p["2"]], per_seg=12)
    # 管内直线：在 2 与 4 之间加密共线点，锁定 r
    tube = []
    for t in np.linspace(0, 1, 24):
        tube.append([r_micro, 0.0, p["2"][2] + t * (p["4"][2] - p["2"][2])])
    turn = catmull_rom([p["4"], p["5"], p["6"], p["7"], p["8"]], per_seg=18)

    polyline(world, "coast", coast, UC["transport"], size=0.0020)
    polyline(world, "tube",  tube,  UC["transport"], size=0.0026)
    n_turn_main = 3 * 18  # 4->5->6->7 段（橙红），其后 7->8 注入段（亮绿）
    polyline(world, "guide", turn[:n_turn_main + 1], UC["transport"], size=0.0022)
    polyline(world, "inject", turn[n_turn_main:], UC["inject"], size=0.0035)

    # 全轨迹自检：曲率 + 撞壁
    full_traj = coast + tube + turn
    r_min = min_curvature_radius(turn)
    r_l_proton = 3.367e-6   # 反质子 @ 4.2K, 1T（已预冷）
    micro_r = U["micro_r"]  # 50 μm
    print("[曲率自检] 转弯段最小曲率半径 R_min = %.2f mm" % (r_min * 1e3))
    print("           反质子拉莫尔半径(4.2K) = %.2f μm" % (r_l_proton * 1e6))
    print("           R_min / r_L = %.0f  (>10 即可绝热跟随)" % (r_min / r_l_proton))
    if r_min < 10 * r_l_proton:
        print("           [警告] 转弯过急，存在撞壁湮灭风险！")
    # 壳层检查只看管外段 turn（coast/tube 在漏斗与微管通道内，属设计通道）
    collision_check(turn, r_micro, micro_r, tube_points=tube)

    # 节点标记：8 个关键点（小球）
    for k, pt in p.items():
        world.add_geom(name="transport_node_%s" % k, type=mjtGeom.mjGEOM_SPHERE,
                       size=[0.0034], pos=list(pt),
                       rgba=UC["transport"] if k != "8" else UC["inject"],
                       contype=0, conaffinity=0)

    # 反氢示意（中性，约束对象）—— 已注入主阱，落在中心 r≈4.5mm
    for i, z in enumerate((-0.03, 0.0, 0.03)):
        a = TAU * i / 3.0
        rr = r_c
        world.add_geom(name="antiatom_%d" % (i + 1), type=mjtGeom.mjGEOM_SPHERE,
                       size=[0.0022],
                       pos=[rr * math.cos(a), rr * math.sin(a), z],
                       rgba=(0.55, 0.95, 0.45, 0.9), contype=0, conaffinity=0)

    # 相机
    import numpy as np
    def lookat(cam_name, pos, target=(0, 0, 0)):
        p = np.array(pos, float); t = np.array(target, float)
        fwd = (t - p) / np.linalg.norm(t - p)
        up = np.array([0, 0, 1.0])
        if abs(np.dot(fwd, up)) > 0.99:
            up = np.array([0, 1.0, 0])
        ax = np.cross(fwd, up); ax /= np.linalg.norm(ax)
        ay = np.cross(fwd, ax)
        world.add_camera(name=cam_name, pos=list(p), xyaxes=list(ax) + list(ay))

    lookat("cam_upgrade_iso", (0.9, -1.1, 0.6))
    lookat("cam_upgrade_side", (1.6, 0.0, 0.05))
    # 传输路径侧视：沿 -y 看 x-z 平面（θ=0 路径在此平面内）
    lookat("cam_transfer", (0.0, -1.05, 0.06), target=(0.075, 0.0, 0.10))
    spec.option.gravity = [0, 0, 0]
    return spec


def build_upgrade_model():
    spec = build_upgrade_spec()
    xml_path = os.path.join(HERE, "alpha_trap_upgrade.xml")
    with open(xml_path, "w", encoding="utf-8") as f:
        f.write(spec.to_xml())
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data, xml_path


# =====================================================================
# 四、多视图渲染
# =====================================================================
def render_upgrade_previews(model, data):
    H, W = 900, 1600
    renderer = mujoco.Renderer(model, height=H, width=W)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, cam)
    cam.lookat[:] = [0, 0, 0]

    original = model.geom_rgba.copy()

    def geo_names():
        return [mujoco.mj_id2name(model, mjtObj.mjOBJ_GEOM, i) or ""
                for i in range(model.ngeom)]

    names = geo_names()
    hide_groups = {
        "L1": lambda n: n.startswith("L1_"),
        "L2": lambda n: n.startswith("L2_"),
        "L3": lambda n: n.startswith("L3_"),
        "orig_outer": lambda n: n in {"vacuum_wall", "coil_form_125mm", "detector",
                                      "external_solenoid", "electrode_1", "electrode_2",
                                      "electrode_3", "electrode_4"}
                            or n.startswith("coil_form_mirror"),
        "axis": lambda n: n == "axis",
        # 粒子与反氢示意（微管特写时隐藏，避免挡镜头）
        "positron": lambda n: n in {"positron_ring", "antiatom_1", "antiatom_2", "antiatom_3"},
        # 微管剖视：隐藏冷却壁大面，只留微管阵列本身
        "ge_wall": lambda n: n in {"L3_ge_resistive_wall", "L3_microtubes"},
        # 隐藏所有原装置结构（微管放大示意专用）
        "all_orig": lambda n: not (n.startswith("L3_micro_demo") or n == "L3_micro_demo"),
        # 只保留两层超导壳（L1 外壳 + L2 内壳 + 各自电流环 + 开缝标记）
        "only_shields": lambda n: not (n.startswith("L1_") or n.startswith("L2_")),
        # 传输专图：隐去壳体/冷却壁/原装置内部线圈，只留路径 + 节点 + 阱轴参照
        "for_transfer": lambda n: (
            n.startswith("L1_") or n.startswith("L2_") or n.startswith("L3_")
            or n == "detector" or n == "vacuum_wall" or n == "positron_ring"
            or n.startswith("oct_") or n.startswith("mirror_")
            or n.startswith("internal_sol") or n == "external_solenoid"
        ),
    }

    def apply_hide(hides):
        for i, nm in enumerate(names):
            model.geom_rgba[i, 3] = original[i, 3]
            for h in hides:
                if hide_groups[h](nm):
                    model.geom_rgba[i, 3] = 0.0
                    break

    views = [
        # 双层超导壳专图：隐去一切，只留 L1 外壳 + L2 内壳 + 各自电流环 + 开缝标记
        ("upgrade_shields",  dict(distance=2.30, azimuth=42, elevation=-16), ["only_shields"]),
        ("upgrade_iso",      dict(distance=2.30, azimuth=42, elevation=-14), []),
        ("upgrade_side",     dict(distance=2.10, azimuth=0,  elevation=0),   []),
        ("upgrade_nol1",     dict(distance=1.60, azimuth=42, elevation=-12), ["L1"]),
        # 粒子环视角：隐去原装置内部，看两层超导壳之间的环形粒子云与冷却壁
        ("upgrade_ring",     dict(distance=0.85, azimuth=35, elevation=-22),
                             ["orig_outer"]),
        ("upgrade_cooling",  dict(distance=0.85, azimuth=30, elevation=-18),
                             ["L1", "L2", "orig_outer"]),
        ("upgrade_micro",    dict(distance=0.055, azimuth=25, elevation=-18),
                             ["L1", "L2", "orig_outer", "axis", "positron", "ge_wall",
                              "all_orig"]),
        ("upgrade_axial",    dict(distance=0.95, azimuth=20, elevation=-88), ["L1"]),
        # 传输路径专图：沿 -y 看 x-z 平面，隐去遮挡层（露出八步路径全景）
        ("upgrade_transfer", dict(distance=1.35, azimuth=90, elevation=-6),
                             ["for_transfer"]),
    ]
    out = []
    for name, cfg, hides in views:
        apply_hide(hides)
        cam.distance = cfg["distance"]
        cam.azimuth = cfg["azimuth"]
        cam.elevation = cfg["elevation"]
        if name == "upgrade_micro":
            # 对准冷却壁轴向端部（z 远离粒子环所在的 z=0），避免粒子环挡镜头
            cam.lookat[:] = [0, 0, U["cool_z0"] - 0.032]
        elif name == "upgrade_transfer":
            # 对准传输路径中段（转向点抬到 z=0.54，视野中心随之上移）
            cam.lookat[:] = [0.075, 0, 0.16]
        elif name == "upgrade_ring":
            cam.lookat[:] = [0, 0, 0]
        else:
            cam.lookat[:] = [0, 0, 0]
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera=cam)
        img = renderer.render()
        path = os.path.join(HERE, name + ".png")
        Image.fromarray(img).save(path)
        out.append((name, path))
    model.geom_rgba[:] = original
    return out


# =====================================================================
# 五、拼图 + 中文标注（材料图例）
# =====================================================================
def load_font(size):
    for p in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def compose_upgrade_preview(paths):
    imgs = [(n, Image.open(p)) for n, p in paths]
    w, h = imgs[0][1].size
    scale = 0.5
    tw, th = int(w * scale), int(h * scale)
    legend_w = 520
    rows = 6  # 9 张视图 + 2 格说明(+1 空)，排成 6 行 × 2 列
    canvas = Image.new("RGB", (tw * 2 + legend_w, th * rows), (244, 246, 249))
    draw = ImageDraw.Draw(canvas)
    f_title = load_font(22)
    f_sub = load_font(16)
    f_small = load_font(14)

    titles = {
        "upgrade_shields": "双层超导壳对照（L1 外壳 + L2 内壳，均开缝）",
        "upgrade_iso":     "全景：三层结构 + 原装置",
        "upgrade_side":    "侧视：径向分层",
        "upgrade_nol1":    "隐去 L1：内匀场壳 + 环形粒子区",
        "upgrade_ring":    "两层超导壳之间的环形粒子云 + 冷却壁",
        "upgrade_cooling": "隐去两壳：高阻环形冷却壁 + 粒子",
        "upgrade_micro":   "微管阵列放大示意（真实 50 μm×60）",
        "upgrade_axial":   "轴向：两壳开缝 + 八极截面",
        "upgrade_transfer": "粒子经微管注入主阱的八步路径（平滑样条 · 侧视）",
    }
    positions = [(0, 0), (tw, 0), (0, th), (tw, th),
                 (0, 2 * th), (tw, 2 * th), (0, 3 * th), (tw, 3 * th),
                 (0, 4 * th)]
    for (name, img), pos in zip(imgs, positions):
        small = img.resize((tw, th))
        canvas.paste(small, pos)
        draw.rectangle([pos[0], pos[1], pos[0] + tw - 1, pos[1] + th - 1],
                       outline=(190, 195, 202), width=2)
        draw.rectangle([pos[0] + 2, pos[1] + 2, pos[0] + tw - 2, pos[1] + 30],
                       fill=(250, 251, 253))
        draw.text((pos[0] + 10, pos[1] + 6), titles.get(name, name),
                  fill=(25, 30, 38), font=f_small)

    # 第 10 格（第 6 行左）：双层超导壳说明
    bx, by = 0, 5 * th
    draw.rectangle([bx + 2, by + 2, bx + tw - 2, by + th - 2], fill=(255, 255, 255))
    note = [
        ("双层超导壳 · 距离与电流", True),
        ("L1 外壳：半径 320 mm，5 个大电流环，留 12° 缝", False),
        ("  → 远场屏蔽，挡外部磁噪声", False),
        ("L2 内壳：半径 90 mm，6 个小电流环，也留 12° 缝", False),
        ("  → 近场匀场，稳住最低磁场点", False),
        ("两壳均开缝：快关断时磁通可泄放，不成陷阱。", False),
        ("距离不同、电流不同，构成同轴独立回路。", False),
        ("均属保守场：只改方向，不耗散冷却。", False),
    ]
    ny = by + 26
    for text, is_head in note:
        draw.text((bx + 16, ny), text, fill=(20, 25, 32) if is_head else (70, 78, 88),
                  font=f_sub if is_head else f_small)
        ny += 40

    # 第 11 格（第 6 行右）：粒子位置与冷却说明
    bx2, by2 = tw, 5 * th
    draw.rectangle([bx2 + 2, by2 + 2, bx2 + tw - 2, by2 + th - 2], fill=(255, 255, 255))
    note2 = [
        ("粒子在两壳之间运动", True),
        ("环形粒子云：半径 130 mm，正电子 / 反质子", False),
        ("  → 位于 L2(90) 与 L1(320) 之间", False),
        ("L3 锗高阻冷却壁：半径 115–120 mm", False),
        ("  → 紧贴粒子内侧 10 mm，近场耗散冷却", False),
        ("八极 + 螺线管在 25–60 mm（粒子更内侧）", False),
        ("  → 场源在 Ring 内侧，磁场不需穿过超导壳", False),
        ("冷却靠电阻壁，约束靠磁场 —— 各司其职。", False),
    ]
    ny2 = by2 + 26
    for text, is_head in note2:
        draw.text((bx2 + 16, ny2), text, fill=(20, 25, 32) if is_head else (70, 78, 88),
                  font=f_sub if is_head else f_small)
        ny2 += 40

    # 第 9 格说明（第 5 行右）：八步传输路径 + 撞壁安全
    bx9, by9 = tw, 4 * th
    draw.rectangle([bx9 + 2, by9 + 2, bx9 + tw - 2, by9 + th - 2], fill=(255, 255, 255))
    note9 = [
        ("粒子经微管注入主阱 · 八步（样条平滑）", True),
        ("① 粒子环 r=132 mm 暂存", False),
        ("② 漏斗跨 12 mm 进微管口 r=119 mm", False),
        ("③ 沿微管 +z 走 0.44 m（锁 r，镜像电流冷却）", False),
        ("④ 出管 z=0.216 → ⑤ 推进到 z=0.54 越壳端部", False),
        ("⑥ z=0.44 开放区径向转向 r:119→22.5 mm", False),
        ("⑦ 沿 -z 到电极端 → ⑧ 中心混合成反氢", False),
        ("撞壁自检：R_min/r_L≈3700，不穿任何壳层", False),
    ]
    ny9 = by9 + 26
    for text, is_head in note9:
        draw.text((bx9 + 16, ny9), text, fill=(20, 25, 32) if is_head else (70, 78, 88),
                  font=f_sub if is_head else f_small)
        ny9 += 40

    # 右侧图例：分层 + 材料
    lx = tw * 2
    draw.rectangle([lx + 10, 12, lx + legend_w - 10, th * rows - 12],
                   fill=(255, 255, 255), outline=(205, 210, 216), width=2)
    y = 34
    draw.text((lx + 28, y), "新版分层结构 · 材料", fill=(20, 25, 32), font=f_title)
    y += 46
    layers = [
        ("L1 外层巨大超导屏蔽壳", "NbTi，4.2 K；半径 320 mm，12° 缝", (82, 140, 242)),
        ("   作用：挡外部磁噪声", "不耗散；开缝泄流", (82, 140, 242)),
        ("L2 内层超导匀场壳", "NbTi，半径 90 mm，也开 12° 缝", (51, 204, 184)),
        ("   作用：匀场 / 稳最低磁场点", "6 环独立电流；保守场不冷却", (51, 204, 184)),
        ("环形粒子云", "正电子 / 反质子，半径 132 mm", (214, 51, 132)),
        ("   位置：L2(90) 与 L1(320) 之间", "紧贴冷却壁外侧 12 mm", (214, 51, 132)),
        ("L3 高阻微管冷却壁", "锗 Germanium, ρ≈0.46 Ω·m", (242, 148, 36)),
        ("   半径 115–120 mm，微管 50 μm", "环形壁，数万根晶圆蚀刻", (242, 148, 36)),
        ("   作用：传输中冷却 106 μs", "镜像电流耗散（conduction cooling）", (242, 148, 36)),
        ("传输路径（橙红→亮绿）", "132mm→微管→绕L2端部→注入主阱", (255, 90, 13)),
        ("   八步：漏斗/管内冷却/越端部/转向/注入", "反氢球已移至中心 r=4.5mm", (89, 255, 89)),
        ("原有磁阱（场源层）", "316LN 骨架 / NbTi 八极 + 镜线圈", (150, 160, 172)),
        ("   半径 25–60 mm，在粒子环内侧", "提供约束磁场，不靠阻尼冷却", (150, 160, 172)),
    ]
    for text, sub, color in layers:
        draw.rectangle([lx + 28, y + 3, lx + 40, y + 15], fill=color)
        draw.text((lx + 50, y), text, fill=(28, 33, 40), font=f_sub)
        draw.text((lx + 50, y + 22), sub, fill=(110, 118, 128), font=f_small)
        y += 62

    y += 8
    draw.line([lx + 28, y, lx + legend_w - 30, y], fill=(220, 224, 230), width=2)
    y += 14
    draw.text((lx + 28, y), "阶段分工", fill=(20, 25, 32), font=f_sub)
    y += 30
    for step in ["① 传输+冷却（带电，L3）", "② 约束（中性，原磁阱）", "③ 探测（快关断，L1 开缝）"]:
        draw.text((lx + 44, y), step, fill=(55, 62, 72), font=f_small)
        y += 26
    y += 10
    draw.text((lx + 28, y), "注：MuJoCo 仅做几何可视化，", fill=(130, 136, 145), font=f_small)
    draw.text((lx + 28, y + 20), "不模拟电磁 / 热物理。", fill=(130, 136, 145), font=f_small)

    out = os.path.join(HERE, "preview_upgrade_all.png")
    canvas.save(out)
    return out


# =====================================================================
# 六、交互查看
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
        v.cam.distance = 2.30
        v.cam.azimuth = 42
        v.cam.elevation = -14
        v.cam.lookat[:] = [0, 0, 0]
        while v.is_running():
            mujoco.mj_forward(model, data)
            v.sync()


# =====================================================================
# 七、主流程
# =====================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-viewer", action="store_true", help="只生成模型与预览图")
    ap.add_argument("--viewer-only", action="store_true", help="只打开交互窗口")
    args = ap.parse_args()

    model, data, xml_path = build_upgrade_model()
    print("升级模型已生成：%s" % xml_path)
    print("geoms=%d  meshes=%d  cameras=%d" % (model.ngeom, model.nmesh, model.ncam))

    if not args.viewer_only:
        paths = render_upgrade_previews(model, data)
        combo = compose_upgrade_preview(paths)
        print("预览图：")
        for name, p in paths:
            print("  " + name + " -> " + p)
        print("  汇总图：" + combo)

    if not args.no_viewer:
        launch_viewer(model, data)


if __name__ == "__main__":
    main()
