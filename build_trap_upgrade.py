# -*- coding: utf-8 -*-
"""
ALPHA 磁阱 —— 新版思路（分层分工）三维结构建模
=====================================================================
在 build_trap.py 已有装置之上，叠加三层新结构，形成完整分层方案：

  L1  外层巨大超导屏蔽壳 —— 远场磁屏蔽（挡外部磁噪声），留轴向缝给快关断
  L2  内层超导匀场壳     —— 贴近装置、独立电流，匀场 + 稳住最低磁场点
  L3  高阻微管预阱冷却段 —— 反氢形成之前预冷正电子（conduction cooling）
  原有八极 / 镜线圈 / 螺线管 / 电极 —— 保留，作为中性反氢的约束层

对应论文思路的“阶段分工”：
  预冷(带电, L3) → 约束(中性, 原有磁阱) → 探测(快关断, L1 开缝)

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


# =====================================================================
# 三、在原装置 spec 上叠加新结构
# =====================================================================
def build_upgrade_spec():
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
    # 用环面近似整圈粒子云；半径 130 mm，紧贴冷却壁外侧 10 mm
    mb = MeshBuilder()
    mb.torus(U["positron_ring_r"], U["positron_ring_t"], cz=zc,
             n_major=96, n_minor=12)
    base.add_mesh_geom(world, spec, mb, "positron_ring", UC["positron"])

    # 反氢示意（中性，约束对象）—— 落在同一环形区域，几个淡绿小球
    for i, z in enumerate((-0.06, 0.0, 0.06)):
        a = TAU * i / 3.0
        rr = U["positron_ring_r"]
        world.add_geom(name="antiatom_%d" % (i + 1), type=mjtGeom.mjGEOM_SPHERE,
                       size=[0.0035],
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
    rows = 5  # 8 张视图 + 2 格说明，排成 5 行 × 2 列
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
    }
    positions = [(0, 0), (tw, 0), (0, th), (tw, th),
                 (0, 2 * th), (tw, 2 * th), (0, 3 * th), (tw, 3 * th)]
    for (name, img), pos in zip(imgs, positions):
        small = img.resize((tw, th))
        canvas.paste(small, pos)
        draw.rectangle([pos[0], pos[1], pos[0] + tw - 1, pos[1] + th - 1],
                       outline=(190, 195, 202), width=2)
        draw.rectangle([pos[0] + 2, pos[1] + 2, pos[0] + tw - 2, pos[1] + 30],
                       fill=(250, 251, 253))
        draw.text((pos[0] + 10, pos[1] + 6), titles.get(name, name),
                  fill=(25, 30, 38), font=f_small)

    # 第 9 格（第 5 行左）：双层超导壳说明
    bx, by = 0, 4 * th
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

    # 第 10 格（第 5 行右）：粒子位置与冷却说明
    bx2, by2 = tw, 4 * th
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
        ("环形粒子云", "正电子 / 反质子，半径 130 mm", (214, 51, 132)),
        ("   位置：L2(90) 与 L1(320) 之间", "紧贴冷却壁外侧 10 mm", (214, 51, 132)),
        ("L3 高阻微管冷却壁", "锗 Germanium, ρ≈0.46 Ω·m", (242, 148, 36)),
        ("   半径 115–120 mm，微管 50 μm", "环形壁，数万根晶圆蚀刻", (242, 148, 36)),
        ("   作用：预冷正电子 106 μs", "conduction cooling（耗散）", (242, 148, 36)),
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
    for step in ["① 预冷（带电，L3）", "② 约束（中性，原磁阱）", "③ 探测（快关断，L1 开缝）"]:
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
