import numpy as np
import pytest

from realstack.hw.cameras.depth_register import (
    color_k_4x3_from_16x9,
    intrinsic_matrix,
    register_depth_to_color,
    t_color_depth_from_orbbec,
)

# cam_high (CHADB420053) 出厂值
K_D = intrinsic_matrix(384.63079833984375, 384.63079833984375, 309.9573974609375, 240.33560180664062)
K_16x9 = intrinsic_matrix(362.813232421875, 362.813232421875, 319.42327880859375, 178.7814178466797)


def test_identity_registration_is_noop():
    d = np.zeros((480, 640), np.uint16)
    d[100:200, 300:400] = 800
    d[300, 50] = 1500
    out = register_depth_to_color(d, K_D, K_D, np.eye(4), (640, 480))
    assert np.array_equal(out, d)


def test_pure_translation_shifts_by_disparity():
    # 彩色相机在深度相机 +x 方向 12.5 mm (点在彩色坐标里 x 减小) -> 像素左移 f*b/z
    z_mm, b_m = 1000, 0.0125
    d = np.zeros((480, 640), np.uint16)
    d[200:280, 300:340] = z_mm
    t = np.eye(4)
    t[0, 3] = -b_m
    out = register_depth_to_color(d, K_D, K_D, t, (640, 480))
    shift = K_D[0, 0] * b_m / (z_mm / 1000)          # ~4.8 px
    cols = np.nonzero(out[240])[0]
    assert cols.min() == pytest.approx(300 - shift, abs=1)
    assert set(np.unique(out[out > 0])) == {z_mm}


def test_zbuffer_keeps_nearest():
    d = np.zeros((480, 640), np.uint16)
    d[240, 300] = 2000            # 远点
    d[240, 310] = 500             # 近点; 平移后与远点落到同一彩色像素
    t = np.eye(4)
    # 选平移使两个点投到同一列: 近点左移更多
    # 近点位移 f*b/0.5, 远点位移 f*b/2 -> 差 10 px => f*b*(2-0.5)=10 -> b=10/(1.5 f)
    t[0, 3] = -10 / (1.5 * K_D[0, 0])
    out = register_depth_to_color(d, K_D, K_D, t, (640, 480))
    vals = out[240][out[240] > 0]
    assert 500 in vals
    assert len(vals) == 1, "两点落同一像素, 应只留近的"


def test_invalid_and_out_of_bounds_dropped():
    d = np.zeros((480, 640), np.uint16)
    d[0, 0] = 300
    t = np.eye(4)
    t[0, 3] = 0.05                # 右移出界? 左上角点右移, 仍在界内; 再给一个越界的
    d[240, 639] = 300
    out = register_depth_to_color(d, K_D, K_D, t, (640, 480))
    assert out[240, 639] == 0     # 右移出界被丢
    assert out.dtype == np.uint16


def test_empty_depth():
    out = register_depth_to_color(np.zeros((480, 640), np.uint16), K_D, K_D, np.eye(4), (640, 480))
    assert not out.any() and out.shape == (480, 640)


def test_color_k_4x3_from_16x9_matches_crop_model():
    k = color_k_4x3_from_16x9(K_16x9)
    # 640x360 -> 中间 480 宽裁剪 -> 放大 4/3
    assert k[0, 0] == pytest.approx(362.813232421875 * 4 / 3)
    assert k[1, 1] == pytest.approx(362.813232421875 * 4 / 3)
    assert k[0, 2] == pytest.approx((319.42327880859375 - 80 + 0.5) * 4 / 3 - 0.5)
    assert k[1, 2] == pytest.approx((178.7814178466797 + 0.5) * 4 / 3 - 0.5)
    # 垂直视场不变
    vfov_16x9 = 2 * np.arctan(180 / K_16x9[1, 1])
    vfov_4x3 = 2 * np.arctan(240 / k[1, 1])
    assert vfov_4x3 == pytest.approx(vfov_16x9, rel=1e-3)


def test_t_color_depth_from_orbbec_units():
    t = t_color_depth_from_orbbec([1, 0, 0, 0, 1, 0, 0, 0, 1], [-12.49, 0.144, -1.102])
    assert t[:3, 3] == pytest.approx([-0.01249, 0.000144, -0.001102])
    assert np.allclose(t[:3, :3], np.eye(3))


def test_fill_small_holes_takes_nearest_and_only_fills_zeros():
    from realstack.hw.cameras.depth_register import fill_small_holes
    d = np.zeros((5, 5), np.uint16)
    d[2, 1] = 800      # 近
    d[2, 3] = 1500     # 远
    out = fill_small_holes(d, 1)
    assert out[2, 2] == 800          # 夹在中间的洞取最近
    assert out[2, 1] == 800 and out[2, 3] == 1500   # 原有值不动
    assert out[0, 0] == 0            # 离有效值超过 1 像素的不填
    assert fill_small_holes(d, 0)[2, 2] == 0


def test_register_upsampling_with_fill_covers_holes():
    # 深度焦距 384 投到焦距 484 的彩色: 不补洞有规则空洞, 补 1 次后平面区域基本填满
    d = np.full((480, 640), 1000, np.uint16)
    kc = intrinsic_matrix(483.75, 483.75, 319.4, 238.5)
    a = register_depth_to_color(d, K_D, kc, np.eye(4), (640, 480))
    b = register_depth_to_color(d, K_D, kc, np.eye(4), (640, 480), fill_holes=1)
    center = (slice(100, 380), slice(100, 540))
    assert (a[center] > 0).mean() < 0.8
    assert (b[center] > 0).mean() > 0.99


def test_distortion_moves_corner_not_center():
    d = np.zeros((480, 640), np.uint16)
    cx, cy = int(round(K_D[0, 2])), int(round(K_D[1, 2]))
    d[cy, cx] = 1000
    d[20, 20] = 1000
    dist = {"k1": -0.0225, "k2": 0.0032, "p1": 0.0, "p2": 0.0}
    a = register_depth_to_color(d, K_D, K_D, np.eye(4), (640, 480))
    b = register_depth_to_color(d, K_D, K_D, np.eye(4), (640, 480), color_dist=dist)
    assert a[cy, cx] == b[cy, cx] == 1000
    assert a[20, 20] == 1000 and b[20, 20] == 0   # 角上被畸变推走


def test_color_k_4x3_measured_inverts_pixel_mapping():
    from realstack.hw.cameras.depth_register import DCW_640x480_IN_640x360, color_k_4x3_measured
    s, tx, ty = DCW_640x480_IN_640x360
    k = color_k_4x3_measured(K_16x9)
    # 同一 3D 点在两路彩色里的像素满足 x360 = s*x480 + tx
    X = np.array([0.1, -0.05, 1.0])
    p360 = K_16x9 @ X
    p480 = k @ X
    assert p360[0] == pytest.approx(s * p480[0] + tx) and p360[1] == pytest.approx(s * p480[1] + ty)
    # 与理想裁剪模型差 ~0.7% 焦距
    assert k[0, 0] / color_k_4x3_from_16x9(K_16x9)[0, 0] == pytest.approx(0.75 / 0.755, rel=1e-9)


# ---------------------------------------------------------------- 优化版与直写参考实现逐像素一致
def _reference_register(d, k_depth, k_color, t_cd, color_wh, color_dist=None, depth_scale_m=0.001):
    """优化前的直写实现 (lexsort z-buffer + 幂次畸变式), 只当回归基准用。"""
    wc, hc = color_wh
    out = np.zeros((hc, wc), np.uint16)
    v, u = np.nonzero(d)
    z = d[v, u].astype(np.float64) * depth_scale_m
    x = (u - k_depth[0, 2]) / k_depth[0, 0] * z
    y = (v - k_depth[1, 2]) / k_depth[1, 1] * z
    r, t = t_cd[:3, :3], t_cd[:3, 3]
    xc = r[0, 0] * x + r[0, 1] * y + r[0, 2] * z + t[0]
    yc = r[1, 0] * x + r[1, 1] * y + r[1, 2] * z + t[1]
    zc = r[2, 0] * x + r[2, 1] * y + r[2, 2] * z + t[2]
    keep = zc > 1e-6
    xc, yc, zc = xc[keep], yc[keep], zc[keep]
    xn, yn = xc / zc, yc / zc
    if color_dist:
        g = lambda k: float(color_dist.get(k, 0.0))  # noqa: E731
        r2 = xn * xn + yn * yn
        rad = (1 + g("k1") * r2 + g("k2") * r2 ** 2 + g("k3") * r2 ** 3) / (1 + g("k4") * r2 + g("k5") * r2 ** 2 + g("k6") * r2 ** 3)
        xn, yn = (xn * rad + 2 * g("p1") * xn * yn + g("p2") * (r2 + 2 * xn * xn),
                  yn * rad + g("p1") * (r2 + 2 * yn * yn) + 2 * g("p2") * xn * yn)
    uc = np.floor(k_color[0, 0] * xn + k_color[0, 2] + 0.5).astype(np.int64)
    vc = np.floor(k_color[1, 1] * yn + k_color[1, 2] + 0.5).astype(np.int64)
    zmm = np.rint(zc / depth_scale_m)
    ok = (uc >= 0) & (uc < wc) & (vc >= 0) & (vc < hc) & (zmm >= 1) & (zmm <= 65534)
    idx, zmm = vc[ok] * wc + uc[ok], zmm[ok]
    o = np.lexsort((zmm, idx))
    i_s, z_s = idx[o], zmm[o]
    first = np.ones(i_s.size, bool)
    first[1:] = i_s[1:] != i_s[:-1]
    out.ravel()[i_s[first]] = z_s[first].astype(np.uint16)
    return out


@pytest.mark.parametrize("rotate", [False, True])
@pytest.mark.parametrize("dist", [None,
                                  {"k1": -0.022507, "k2": 0.003179, "k3": 0.0012, "p1": -0.000145, "p2": -0.000275},
                                  {"k1": -0.02, "k2": 0.003, "k3": 0.001, "k4": 0.01, "k5": -0.002, "k6": 0.0005,
                                   "p1": 0.0003, "p2": -0.0002}])
def test_optimized_matches_reference_pixelwise(rotate, dist):
    import cv2
    rng = np.random.default_rng(7)
    # 斜面 + 噪声 + 空洞: 有大量多点落同一彩色像素 (测 z-buffer) 和出界点
    yy, xx = np.mgrid[0:480, 0:640]
    d = (600 + 3 * xx + 2 * yy + rng.integers(-40, 40, (480, 640))).astype(np.uint16)
    d[rng.random((480, 640)) < 0.15] = 0
    d[200:260, 300:360] = 350                       # 前景块, 遮挡后面
    t = t_color_depth_from_orbbec([1, 0, 0, 0, 1, 0, 0, 0, 1], [-12.49, 0.144, -1.102])
    if rotate:
        t[:3, :3] = cv2.Rodrigues(np.array([0.01, -0.02, 0.005]))[0]
    kc = intrinsic_matrix(480.55, 480.55, 320.04, 236.33)
    got = register_depth_to_color(d, K_D, kc, t, (640, 480), color_dist=dist)
    want = _reference_register(d, K_D, kc, t, (640, 480), color_dist=dist)
    assert np.count_nonzero(want) > 100_000
    assert np.array_equal(got, want)


def test_multi_equals_separate_calls():
    from realstack.hw.cameras.depth_register import register_depth_to_color_multi
    rng = np.random.default_rng(3)
    d = rng.integers(300, 3000, (480, 640)).astype(np.uint16)
    d[rng.random((480, 640)) < 0.2] = 0
    t = t_color_depth_from_orbbec([1, 0, 0, 0, 1, 0, 0, 0, 1], [-12.49, 0.144, -1.102])
    kc = intrinsic_matrix(480.55, 480.55, 320.04, 236.33)
    dist = {"k1": -0.022507, "k2": 0.003179, "p1": -0.000145, "p2": -0.000275}
    for fh in (0, 1):
        multi = register_depth_to_color_multi(d, K_D, kc, t, (640, 480), [dist, None, dist], fill_holes=fh)
        sep = [register_depth_to_color(d, K_D, kc, t, (640, 480), color_dist=x, fill_holes=fh) for x in (dist, None, dist)]
        assert all(np.array_equal(a, b) for a, b in zip(multi, sep))
        assert not np.array_equal(multi[0], multi[1])               # 畸变确实生效
    empty = register_depth_to_color_multi(np.zeros((480, 640), np.uint16), K_D, kc, t, (640, 480), [dist, None])
    assert len(empty) == 2 and not any(e.any() for e in empty)
