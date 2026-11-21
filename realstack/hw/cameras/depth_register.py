"""深度 -> 彩色配准 (纯 numpy, 不依赖 Orbbec SDK)。

为什么自己做: DaBai DCW 的硬件 D2C 只支持 16:9 彩色 (640x360); 我们的策略用 4:3 的 640x480 彩色,
SDK 在 640x480 上给不出对齐深度。所以采集时存原始深度 (深度相机坐标), 用的时候 (离线转换 / 在线推理)
用出厂深度内参 + 深度->彩色外参 + 彩色内参, 在这里重投影到彩色图上。

约定:
* 深度: (H,W) uint16 毫米, 0 = 无效。输出同样是 uint16 毫米、0 = 无效, 尺寸 = 彩色尺寸。
* T_color_depth: 4x4, 把深度相机坐标系的点 (米) 变到彩色相机坐标系 (米)。Orbbec 出厂 transform 的
  rot[9] 行主序 + trans[3] (毫米) 就是这个方向 (depth -> color), 用 `t_color_depth_from_orbbec` 转。
* 彩色畸变: OpenCV 径向-切向模型 (k1,k2,p1,p2,k3[,k4,k5,k6]), 作用在归一化坐标上; 深度图出厂已校正 (畸变全 0)。
* 遮挡: 多个深度点落到同一彩色像素时保留最近的 (z-buffer)。
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

__all__ = [
    "intrinsic_matrix",
    "color_k_4x3_from_16x9",
    "color_k_4x3_measured",
    "DCW_640x480_IN_640x360",
    "t_color_depth_from_orbbec",
    "register_depth_to_color",
    "register_depth_to_color_multi",
    "fill_small_holes",
]


def intrinsic_matrix(fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)


def color_k_4x3_from_16x9(k_16x9: np.ndarray, native_wh: tuple[int, int] = (640, 360),
                          out_wh: tuple[int, int] = (640, 480)) -> np.ndarray:
    """16:9 彩色内参 -> 4:3 彩色内参, 假设 4:3 画面 = 16:9 画面水平居中裁剪 (高度不裁) 后缩放。

    DCW 规格: 16:9 H86 V55, 4:3 H64 V55 —— 垂直视场相同, 只裁水平, 与此假设一致。
    2026-11-12 上机实测: 理想裁剪模型差 ~0.7% (焦距), 实际用 `color_k_4x3_measured`。这个函数留作对照。
    """
    wn, hn = native_wh
    wo, ho = out_wh
    crop_w = hn * wo / ho                 # 16:9 画面里对应 4:3 的宽度 (像素, native 尺度)
    x0 = (wn - crop_w) / 2.0
    s = wo / crop_w
    if abs(hn * s - ho) > 1e-6:
        raise ValueError(f"高度缩放不一致: native {native_wh} -> out {out_wh}")
    fx, fy, cx, cy = k_16x9[0, 0], k_16x9[1, 1], k_16x9[0, 2], k_16x9[1, 2]
    # 像素中心约定: (c + 0.5) * s - 0.5
    return intrinsic_matrix(fx * s, fy * s, (cx - x0 + 0.5) * s - 0.5, (cy + 0.5) * s - 0.5)


# 2026-11-12 上机实测 (两台 DaBai DCW, 开灯静止场景, 同一相机先后出 640x360 / 640x480 RGB, SIFT 匹配 +
# RANSAC 相似变换, OpenCV 像素中心坐标):  x_360 = s * x_480 + tx,  y_360 = s * y_480 + ty
#   cam_high  CHADB420053: s 0.7552  tx 77.98  ty 0.06  (100 内点, 残差 rms 0.41 px)
#   cam_wrist CH2SA33006E: s 0.7549  tx 77.65  ty 0.63  ( 25 内点, 残差 rms 0.38 px)
#   一般仿射 sx 0.7543 / sy 0.7546, 剪切 < 0.002 -> 各向同性, 无旋转。
# 理想居中裁剪会是 s 0.75 / tx 79.875 / ty -0.125: 实际 4:3 画面在 16:9 里宽 483 px、高 362.4 px (比 16:9 还高 ~2 px)。
# 取两台平均 (两台差 <= 0.3 px, 小于深度配准本身的误差); 手眼标定时用 ChArUco 直接标 640x480 彩色内参复核。
DCW_640x480_IN_640x360 = (0.755, 77.8, 0.35)   # (s, tx, ty)


def color_k_4x3_measured(k_16x9: np.ndarray, mapping: tuple[float, float, float] = DCW_640x480_IN_640x360
                         ) -> np.ndarray:
    """出厂 640x360 彩色内参 -> 640x480 彩色内参, 用实测的 480->360 像素映射 (见 DCW_640x480_IN_640x360)。
    x_480 = (x_360 - tx) / s => fx' = fx / s, cx' = (cx - tx) / s。畸变系数作用在归一化坐标上, 不变。"""
    s, tx, ty = mapping
    fx, fy, cx, cy = k_16x9[0, 0], k_16x9[1, 1], k_16x9[0, 2], k_16x9[1, 2]
    return intrinsic_matrix(fx / s, fy / s, (cx - tx) / s, (cy - ty) / s)


def t_color_depth_from_orbbec(rot9, trans_mm) -> np.ndarray:
    """Orbbec OBD2CTransform (rot 行主序 3x3, trans 毫米, depth->color) -> 4x4 (米)。"""
    t = np.eye(4, dtype=np.float64)
    t[:3, :3] = np.asarray(rot9, dtype=np.float64).reshape(3, 3)
    t[:3, 3] = np.asarray(trans_mm, dtype=np.float64).reshape(3) / 1000.0
    return t


def _distort(x: np.ndarray, y: np.ndarray, dist: dict | None) -> tuple[np.ndarray, np.ndarray]:
    if not dist:
        return x, y
    k1, k2, k3 = (float(dist.get(k, 0.0)) for k in ("k1", "k2", "k3"))
    k4, k5, k6 = (float(dist.get(k, 0.0)) for k in ("k4", "k5", "k6"))
    p1, p2 = float(dist.get("p1", 0.0)), float(dist.get("p2", 0.0))
    if not any((k1, k2, k3, k4, k5, k6, p1, p2)):
        return x, y
    # OpenCV 径向-切向模型, Horner 形式 (OpenCV projectPoints 内部也是这个结构); 原地运算, 跳过全零项。
    # 25 万点: 原 1+k1*r2+k2*r2**2+k3*r2**3 写法 31 ms -> ~8 ms。与旧写法数值差 ≤ 2e-16 (归一化坐标)。
    xx = x * x
    yy = y * y
    r2 = xx + yy
    radial = r2 * k3
    radial += k2
    radial *= r2
    radial += k1
    radial *= r2
    radial += 1.0
    if k4 or k5 or k6:
        den = r2 * k6
        den += k5
        den *= r2
        den += k4
        den *= r2
        den += 1.0
        radial /= den
    xd = x * radial
    yd = y * radial
    if p1 or p2:
        xy2 = x * y
        xy2 *= 2.0
        xx *= 2.0
        xx += r2                                  # r2 + 2x²
        yy *= 2.0
        yy += r2                                  # r2 + 2y²
        xd += p1 * xy2
        xd += p2 * xx
        yd += p1 * yy
        yd += p2 * xy2
    return xd, yd


def fill_small_holes(depth_mm: np.ndarray, iterations: int = 1) -> np.ndarray:
    """只填 0 像素: 取 3x3 邻域里最近 (最小非零) 的深度。用于深度分辨率低于彩色时投影出的规则小洞。

    取最小 (最近) 而不是平均: 前景边缘最多外扩 1 像素/次, 不会把背景深度"抹"到前景上。
    """
    out = np.asarray(depth_mm, dtype=np.uint16).copy()
    for _ in range(int(iterations)):
        holes = out == 0
        if not holes.any():
            break
        big = np.where(holes, np.uint16(65535), out)
        pad = np.pad(big, 1, mode="constant", constant_values=65535)
        h, w = out.shape
        nb = np.full((h, w), 65535, dtype=np.uint16)
        for dy in range(3):
            for dx in range(3):
                np.minimum(nb, pad[dy:dy + h, dx:dx + w], out=nb)
        fill = holes & (nb < 65535)
        out[fill] = nb[fill]
    return out


def _depth_points_in_color_frame(d: np.ndarray, k_depth: np.ndarray, t_color_depth: np.ndarray,
                                 depth_scale_m: float):
    """有效深度像素 -> 彩色相机系 (xc, yc, zc)，只保留 zc > 0 的点；没有点时返回 None。
    全部用原地运算，省掉每一步 2 MB 的临时数组；运算顺序与直写公式一致。"""
    v, u = np.nonzero(d)
    if u.size == 0:
        return None
    z = d[v, u].astype(np.float64)
    z *= depth_scale_m
    fxd, fyd, cxd, cyd = k_depth[0, 0], k_depth[1, 1], k_depth[0, 2], k_depth[1, 2]
    x = u - cxd
    x /= fxd
    x *= z                                        # (u - cx) / fx * z
    y = v - cyd
    y /= fyd
    y *= z
    del u, v
    r, t = np.asarray(t_color_depth[:3, :3], dtype=np.float64), np.asarray(t_color_depth[:3, 3], dtype=np.float64)
    if np.array_equal(r, np.eye(3)):              # DCW 出厂外参的旋转就是单位阵：只做平移，结果与通用式相同
        xc, yc = x, y
        xc += t[0]
        yc += t[1]
        zc = z + t[2]
    else:
        xc = r[0, 0] * x + r[0, 1] * y + r[0, 2] * z + t[0]
        yc = r[1, 0] * x + r[1, 1] * y + r[1, 2] * z + t[1]
        zc = r[2, 0] * x + r[2, 1] * y + r[2, 2] * z + t[2]
    keep = zc > 1e-6
    if not keep.all():
        xc, yc, zc = xc[keep], yc[keep], zc[keep]
    return xc, yc, zc


def _project_zbuffer(xc: np.ndarray, yc: np.ndarray, zc: np.ndarray, k_color: np.ndarray, wc: int, hc: int,
                     color_dist: dict | None, depth_scale_m: float) -> np.ndarray:
    """彩色相机系的点 -> (hc, wc) uint16 mm 的 z-buffer 图。**会原地改写 xc / yc / zc**。"""
    xc /= zc
    yc /= zc
    xn, yn = _distort(xc, yc, color_dist)
    xn *= k_color[0, 0]
    xn += k_color[0, 2]
    xn += 0.5
    np.floor(xn, out=xn)                          # uc = floor(fx*xn + cx + 0.5)，仍是 float
    yn *= k_color[1, 1]
    yn += k_color[1, 2]
    yn += 0.5
    np.floor(yn, out=yn)
    zc /= depth_scale_m
    np.rint(zc, out=zc)                           # zmm
    ok = (xn >= 0) & (xn < wc) & (yn >= 0) & (yn < hc) & (zc >= 1) & (zc <= 65534)
    if not ok.any():
        return np.zeros((hc, wc), dtype=np.uint16)
    if not ok.all():
        xn, yn, zc = xn[ok], yn[ok], zc[ok]
    yn *= wc
    yn += xn
    idx = yn.astype(np.intp)                      # 像素线性下标（值都是整数的 float，转换精确）
    # z-buffer：同一彩色像素保留最近点。ufunc.at 比 lexsort 快一个量级（numpy >= 1.25）
    buf = np.full(hc * wc, 65535, dtype=np.uint16)
    np.minimum.at(buf, idx, zc.astype(np.uint16))
    buf[buf == 65535] = 0
    return buf.reshape(hc, wc)


def register_depth_to_color(depth_mm: np.ndarray, k_depth: np.ndarray, k_color: np.ndarray,
                            t_color_depth: np.ndarray, color_wh: tuple[int, int],
                            color_dist: dict | None = None, depth_scale_m: float = 0.001,
                            fill_holes: int = 0) -> np.ndarray:
    """把原始深度（深度相机坐标）重投影到彩色图上。返回 (H_c, W_c) uint16 毫米，0 表示无对应深度。

    方法是最近像素投影 + z-buffer（同一彩色像素保留最近点）。
    fill_holes=0：不补洞，视差和分辨率差造成的空洞保持 0，下游按无效处理。
    fill_holes>0：调用 fill_small_holes 补规则小洞。深度 640x480 投到 4:3 彩色时焦距比约 1.26，
    不补的话约有三分之一是规则空洞。
    """
    return register_depth_to_color_multi(depth_mm, k_depth, k_color, t_color_depth, color_wh, [color_dist],
                                         depth_scale_m=depth_scale_m, fill_holes=fill_holes)[0]


def register_depth_to_color_multi(depth_mm: np.ndarray, k_depth: np.ndarray, k_color: np.ndarray,
                                  t_color_depth: np.ndarray, color_wh: tuple[int, int],
                                  color_dists: Sequence[dict | None], depth_scale_m: float = 0.001,
                                  fill_holes: int = 0) -> list[np.ndarray]:
    """同一帧深度按多种彩色畸变配置各配准一次。反投影和刚体变换只算一遍。
    例如原始网格用 [dist]，去畸变网格用 [None]。每个结果都与单独调用 register_depth_to_color 逐像素相同。"""
    d = np.asarray(depth_mm)
    if d.ndim != 2:
        raise ValueError(f"depth 要 (H,W), 拿到 {d.shape}")
    wc, hc = int(color_wh[0]), int(color_wh[1])
    pts = _depth_points_in_color_frame(d, k_depth, t_color_depth, depth_scale_m)
    outs = []
    for i, dist in enumerate(color_dists):
        if pts is None:
            out = np.zeros((hc, wc), dtype=np.uint16)
        else:
            last = i == len(color_dists) - 1
            xc, yc, zc = pts if last else (pts[0].copy(), pts[1].copy(), pts[2].copy())   # 投影会原地改写
            out = _project_zbuffer(xc, yc, zc, k_color, wc, hc, dist, depth_scale_m)
        outs.append(fill_small_holes(out, fill_holes) if fill_holes else out)
    return outs
