import cv2
import numpy as np
import os


def temporal_mean_filter(frame, bg_frames, bg_frame_count):
    # 更新背景帧列表
    bg_frames.append(frame)
    if len(bg_frames) > bg_frame_count:
        bg_frames.pop(0)
    # 计算时域平均
    mean_frame = np.mean(bg_frames, axis=0).astype(np.uint8)
    return mean_frame

def optimize_foreground_mask(fg_mask):
    # 形态学操作增强
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel, iterations=1)  # 闭操作填充小洞
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel, iterations=2)  # 开操作去除小噪点

    # 连通组件分析
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(fg_mask, 8, cv2.CV_32S)
    for i in range(1, num_labels):  # 0 是背景
        if stats[i, cv2.CC_STAT_AREA] < 150:  # 去除小于150像素的连通区域
        # if stats[i, cv2.CC_STAT_AREA] > 200:  # 去除小于150像素的连通区域
            fg_mask[labels == i] = 0

    return fg_mask


def process_frame_for_display(original_frame, fg_mask, mode):
    if mode == 1:  # 仅有黑色背景和白色目标
        return cv2.cvtColor(fg_mask, cv2.COLOR_GRAY2BGR)
    elif mode == 2:  # 将目标返回为原色彩
        mask_inv = cv2.bitwise_not(fg_mask)
        background = cv2.bitwise_and(original_frame, original_frame, mask=mask_inv)
        foreground = cv2.bitwise_and(original_frame, original_frame, mask=fg_mask)
        return cv2.add(background, foreground)
    elif mode == 3:  # 彩色背景和白色目标
        colored_mask = cv2.cvtColor(fg_mask, cv2.COLOR_GRAY2BGR)
        white_target = np.where(colored_mask == [255, 255, 255], [0, 255, 0], original_frame)  # 将目标标记为绿色
        return white_target.astype(np.uint8)
    elif mode == 4:  # 将分割后的图与原图混合
        fg_mask_colored = cv2.cvtColor(fg_mask, cv2.COLOR_GRAY2BGR)
        return cv2.addWeighted(original_frame, 0.7, fg_mask_colored, 0.5, 1)



def process_video(input_video_path, output_video_path, bg_frame_count=5, display_mode=4):
    """Apply the original temporal mean and MOG2 mask processing without a GUI."""
    if bg_frame_count < 1 or display_mode not in (1, 2, 3, 4):
        raise ValueError("Invalid background window or display mode")
    from pathlib import Path
    source, target = Path(input_video_path), Path(output_video_path)
    if source.resolve() == target.resolve():
        raise ValueError("Input and output videos must differ")
    target.parent.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise OSError(f"Cannot open {source}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    out = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not out.isOpened():
        cap.release()
        out.release()
        raise OSError(f"Cannot write {target}")
    back_sub = cv2.createBackgroundSubtractorMOG2(history=500, detectShadows=False)
    bg_frames = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            mean_frame = temporal_mean_filter(frame, bg_frames, bg_frame_count)
            fg_mask = optimize_foreground_mask(back_sub.apply(mean_frame))
            out.write(process_frame_for_display(mean_frame, fg_mask, display_mode))
    finally:
        cap.release()
        out.release()


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Temporal averaging and improved MOG2")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--window", type=int, default=5)
    parser.add_argument("--mode", type=int, choices=(1, 2, 3, 4), default=4)
    args = parser.parse_args()
    process_video(args.input, args.output, args.window, args.mode)


if __name__ == "__main__":
    main()
