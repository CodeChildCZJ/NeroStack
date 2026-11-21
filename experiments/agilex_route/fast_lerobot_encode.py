"""hdf5_to_lerobot 提速补丁 (方案 1, 2026-11-11): 只改"怎么跑", 不改编码参数。

实测 (A800, 每条 ~500 帧 x 2 相机 640x480): 每条 ~60 s, 其中 save_episode 里编视频 43 s =
  PNG 逐张单线程解码回来 (~19 s) + libx264 逐帧编码 (~18 s), 两个相机还是串行。写 PNG 本来就是多进程,
  所以加 image_writer_processes 没用 (8 -> 48 实测仍 65 s/条)。

本补丁:
  * encode_episode_videos: 各相机并行 (线程池; PIL 解码 / pyav 编码都释放 GIL);
  * encode_video_frames: 编码参数与 data_pipeline.core.recorder 的 libx264 补丁一致
    (h264 / yuv420p / crf 23 / g 不设), 只是 PNG 用线程池预读解码 + 编码器 thread_type=AUTO。
帧内容 / 帧序 / 编码设置都不变; libx264 多线程码流不保证与单线程逐字节相同 (解码画面应一致到量化误差)。

用法: 在 `import data_pipeline.core.recorder` 之后 `import fast_lerobot_encode` (先打 libx264 补丁再覆盖)。
"""
from __future__ import annotations

import glob
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
from PIL import Image

from lerobot.common.datasets import lerobot_dataset as _ld
from lerobot.common.datasets import video_utils as _vu

DECODE_WORKERS = int(os.environ.get("FAST_ENC_DECODE_WORKERS", "8"))
CAM_WORKERS = int(os.environ.get("FAST_ENC_CAM_WORKERS", "4"))


def _load_rgb(path: str):
    with Image.open(path) as im:
        return im.convert("RGB")


def encode_video_frames(imgs_dir, video_path, fps, vcodec: str = "h264", pix_fmt: str = "yuv420p",
                        g=None, crf: int | None = 23, fast_decode: int = 0, log_level=None,
                        overwrite: bool = False) -> None:
    video_path, imgs_dir = Path(video_path), Path(imgs_dir)
    video_path.parent.mkdir(parents=True, exist_ok=True)
    template = "frame_" + ("[0-9]" * 6) + ".png"
    files = sorted(glob.glob(str(imgs_dir / template)), key=lambda x: int(x.split("_")[-1].split(".")[0]))
    if not files:
        raise FileNotFoundError(f"No images found in {imgs_dir}.")
    with Image.open(files[0]) as im:
        width, height = im.size
    opts = {}
    if g is not None:
        opts["g"] = str(g)
    if crf is not None:
        opts["crf"] = str(crf)
    logging.getLogger("libav").setLevel(log_level if log_level is not None else av.logging.ERROR)
    with av.open(str(video_path), "w") as out, ThreadPoolExecutor(DECODE_WORKERS) as pool:
        st = out.add_stream(vcodec, fps, options=opts)
        st.pix_fmt, st.width, st.height = pix_fmt, width, height
        st.thread_type = "AUTO"
        for img in pool.map(_load_rgb, files):        # map 保序
            for pkt in st.encode(av.VideoFrame.from_image(img)):
                out.mux(pkt)
        for pkt in st.encode():
            out.mux(pkt)


def encode_episode_videos(self, episode_index: int) -> dict:
    jobs, video_paths = [], {}
    for key in self.meta.video_keys:
        vp = self.root / self.meta.get_video_file_path(episode_index, key)
        video_paths[key] = str(vp)
        if vp.is_file():
            continue
        img_dir = self._get_image_file_path(episode_index=episode_index, image_key=key, frame_index=0).parent
        jobs.append((img_dir, vp))
    with ThreadPoolExecutor(max(1, min(CAM_WORKERS, len(jobs)))) as pool:
        for f in [pool.submit(encode_video_frames, d, v, self.fps, overwrite=True) for d, v in jobs]:
            f.result()
    return video_paths


_vu.encode_video_frames = encode_video_frames
_ld.encode_video_frames = encode_video_frames
_ld.LeRobotDataset.encode_episode_videos = encode_episode_videos
