"""Run the trained detector on any photo and draw what it found.

A quick way to look at what the detector does on an image that is not from the training set.

Usage:  python scripts/detect_on_photo.py <weights.pt> <image> [<image> ...] --out out.jpg
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("weights")
    parser.add_argument("images", nargs="+")
    parser.add_argument("--out", default="detections.jpg")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=800)
    parser.add_argument("--trim-dark", action="store_true",
                        help="cut away a near-black border first (screenshots are letterboxed)")
    args = parser.parse_args()

    model = YOLO(args.weights)
    tiles = []
    for path in args.images:
        image = Image.open(path).convert("RGB")
        if args.trim_dark:
            gray = np.asarray(image).mean(axis=2)
            ys, xs = np.nonzero(gray > 40)
            image = image.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))

        result = model.predict(image, conf=args.conf, imgsz=args.imgsz, verbose=False)[0]
        canvas = np.asarray(image).copy()
        print(f"\n{Path(path).name}: {len(result.boxes)} detection(s)")
        for i, box in enumerate(result.boxes):
            x1, y1, x2, y2 = (int(v) for v in box.xyxy[0])
            conf = float(box.conf)
            print(f"  {i}: conf {conf:.2f}  box ({x1},{y1})-({x2},{y2})  "
                  f"{x2 - x1}x{y2 - y1} px")
            if result.masks is not None:
                m = cv2.resize(result.masks.data[i].cpu().numpy(),
                               (canvas.shape[1], canvas.shape[0])) > 0.5
                canvas[m] = (0.5 * canvas[m] + 0.5 * np.array([255, 70, 70])).astype(np.uint8)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 230, 0), 3)
            cv2.putText(canvas, f"{conf:.2f}", (x1, max(y1 - 8, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 150, 0), 3)
        tiles.append(canvas)

    height = min(t.shape[0] for t in tiles)
    row = np.hstack([cv2.resize(t, (round(t.shape[1] * height / t.shape[0]), height))
                     for t in tiles])
    Image.fromarray(row).save(args.out, quality=92)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
