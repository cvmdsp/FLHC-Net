
## 训练和推理

```bash
python run.py train --data /path/to/data.yaml --epochs 300 --batch 16 --imgsz 640 --device 0
python run.py predict --weights runs/train/weights/best.pt --source /path/to/image.jpg --device cpu
```

