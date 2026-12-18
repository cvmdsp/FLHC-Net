"""Run FLHC-Net from the source directory."""

import argparse
from pathlib import Path


ROOT = Path(__file__).resolve().parent
MODEL_YAML = ROOT / 


def local_file(value):
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"文件不存在：{path}")
    return str(path)


def main():
    parser = argparse.ArgumentParser(description="FLHC-Net 目标检测")
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("check", help="在 CPU 上检查模型前向传播")

    train = commands.add_parser("train", help="使用 YOLO 格式的数据集训练")
    train.add_argument("--data", type=local_file, required=True)
    train.add_argument("--weights", type=local_file, help="用于初始化的本地 .pt 权重")
    train.add_argument("--scale", choices=("s", "m", "l", "x"), default="s")
    train.add_argument("--epochs", type=int, default=100)
    train.add_argument("--batch", type=int, default=8)
    train.add_argument("--workers", type=int, default=2)
    train.add_argument("--amp", action="store_true")

    predict = commands.add_parser("predict", help="用已训练的 .pt 权重预测")
    predict.add_argument("--weights", type=local_file, required=True)
    predict.add_argument("--source", required=True, help="图片、目录或视频路径")
    predict.add_argument("--conf", type=float, default=0.25)

    for command in (train, predict):
        command.add_argument("--imgsz", type=int, default=640)
        command.add_argument("--device", help="cpu、0 或 0,1")
        command.add_argument("--project", default=str(ROOT / "runs"))

    args = parser.parse_args()
    from ultralytics import YOLO

    if args.command in (None, "check"):
        import torch

        model = YOLO(MODEL_YAML).model.eval()
        with torch.inference_mode():
            prediction, levels = model(torch.zeros(1, 3, 128, 160))
        print(f"FLHC-Net stride={model.stride.int().tolist()}")
        print(f"prediction={tuple(prediction.shape)}, P2/P3/P4={[tuple(p.shape[-2:]) for p in levels]}")
        if not torch.isfinite(prediction).all():
            raise RuntimeError("模型前向输出存在非有限值")
    elif args.command == "train":
        # YAML size suffixes are resolved by the bundled model loader.
        config = MODEL_YAML.with_name(f"FLHC-Net-{args.scale}.yaml")
        model = YOLO(config)
        if args.weights:
            model.load(args.weights)
        model.train(
            data=args.data, epochs=args.epochs, batch=args.batch,
            imgsz=args.imgsz, device=args.device, workers=args.workers,
            amp=args.amp, project=args.project, name="train",
        )
    else:
        model = YOLO(args.weights)
        for _ in model.predict(
            source=args.source, imgsz=args.imgsz, device=args.device,
            conf=args.conf, save=True, stream=True, project=args.project, name="predict",
        ):
            pass


if __name__ == "__main__":
    main()
