"""Classify a 32x32 image with frozen reliability and an optional desktop demo."""

import argparse
import hashlib
import io
import json
from pathlib import Path

import joblib
import numpy as np
import torch
from PIL import Image

from .baselines import baseline_error_scores
from .evaluate_baselines import file_sha256
from .final_protocol import load_protocol, verify_assets
from .models import build_classifier
from .reliability_features import make_reliability_features
from .reliability_model import predict_reliability


CLASS_NAMES = ('airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')
CLASS_LABELS = ('飞机', '汽车', '鸟', '猫', '鹿', '狗', '青蛙', '马', '船', '卡车')
DEMO_METHODS = ('RM-Clean', 'RM-Augmented', 'MSP')
INFERENCE_BATCH_SIZE = 128


def predict_image(model, bundle, thresholds, pixels, device, method='RM-Clean'):
    if pixels.shape != (32, 32, 3) or pixels.dtype != np.uint8:
        raise ValueError('目前支持 32×32 的 RGB 图片。')
    if method not in thresholds:
        raise ValueError('所选方法没有冻结的 Validation 阈值。')
    image = torch.from_numpy(pixels.transpose(2, 0, 1).copy()).float() / 255
    captured = []
    hook = model.fc.register_forward_pre_hook(lambda _, values: captured.append(values[0].detach().clone()))
    model.eval().requires_grad_(False)
    try:
        with torch.inference_mode():
            # Match the frozen CUDA execution shape. Copies have no influence on
            # each other in eval mode; only the first image's prediction is used.
            batch = ((image-.5)/.5).unsqueeze(0).expand(INFERENCE_BATCH_SIZE, -1, -1, -1).contiguous()
            output = model(batch.to(device))
            if (len(captured) != 1 or captured[0].shape != (INFERENCE_BATCH_SIZE, model.fc.in_features)
                    or output.shape != (INFERENCE_BATCH_SIZE, 10)):
                raise RuntimeError('Classifier output or pooled-feature shape is invalid.')
            logits = output[:1].cpu().numpy()
            pooled = captured[0][:1].cpu().numpy()
    finally:
        hook.remove()
    features = make_reliability_features(logits, pooled)
    msp_score = baseline_error_scores(logits)['MSP'][0]
    probabilities = {'MSP': float(1-msp_score),
                     **{name: float(values[0]) for name, values in predict_reliability(bundle, features).items()}}
    error_score = float(msp_score) if method == 'MSP' else 1-probabilities[method]
    accepted = bool(error_score <= thresholds[method]['error_score_max'])
    prediction = int(logits.argmax(axis=1)[0])
    return {'predicted_label': prediction, 'predicted_class': CLASS_NAMES[prediction],
            'predicted_class_zh': CLASS_LABELS[prediction], 'method': method, 'reliability': probabilities[method],
            'reliability_threshold': 1-thresholds[method]['error_score_max'], 'accepted': accepted,
            'status': '接受预测' if accepted else '不确定，需要人工检查', 'probabilities': probabilities}


class ReliabilityDemo:
    def __init__(self, protocol_path, device='auto'):
        self.protocol_path = Path(protocol_path)
        self.protocol = load_protocol(self.protocol_path)
        verify_assets(self.protocol)
        self.protocol_sha256 = file_sha256(self.protocol_path)
        self.device = torch.device('cuda' if device == 'auto' and torch.cuda.is_available()
                                   else 'cpu' if device == 'auto' else device)
        if self.device.type == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but unavailable.')
        torch.set_num_threads(4)
        torch.manual_seed(42)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        self.checkpoint = torch.load(self.protocol['checkpoint'], map_location='cpu', weights_only=True)
        self.model = build_classifier()
        self.model.load_state_dict(self.checkpoint['model_state_dict'], strict=True)
        self.model.to(self.device).eval().requires_grad_(False)
        self.bundle = joblib.load(Path(self.protocol['model_run'])/'models.joblib')

    def predict_file(self, path, method=None):
        if file_sha256(self.protocol_path) != self.protocol_sha256:
            raise ValueError('协议文件已变化，请重新加载 Demo。')
        content = Path(path).read_bytes()
        with Image.open(io.BytesIO(content)) as image:
            pixels = np.array(image.convert('RGB'))
        result = predict_image(self.model, self.bundle, self.protocol['thresholds'], pixels, self.device,
                               method or self.protocol['policies']['demo_default'])
        return {**result, 'image_sha256': hashlib.sha256(content).hexdigest(),
                'protocol_sha256': self.protocol_sha256, 'checkpoint_sha256': self.protocol['checkpoint_sha256']}


def build_gui(root, demo):
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    from PIL import ImageTk

    root.title('图像分类可靠性 Demo')
    root.geometry('660x700')
    root.minsize(660, 700)
    frame = ttk.Frame(root, padding=24)
    frame.pack(fill='both', expand=True)
    ttk.Label(frame, text='这次预测值得接受吗？', font=('Microsoft YaHei', 18, 'bold')).pack(anchor='w')
    ttk.Label(frame, text='选择一张 32×32 图片，查看预测类别与可靠性。').pack(anchor='w', pady=(6, 16))
    toolbar = ttk.Frame(frame)
    toolbar.pack(fill='x')
    method = tk.StringVar(value=demo.protocol['policies']['demo_default'])
    ttk.Label(toolbar, text='可靠性方法：').pack(side='left')
    selector = ttk.Combobox(toolbar, textvariable=method, values=DEMO_METHODS, state='readonly', width=18)
    selector.pack(side='left', padx=(0, 12))
    preview = ttk.Label(frame, anchor='center')
    preview.pack(fill='x', pady=16)
    prediction, score, status = tk.StringVar(), tk.StringVar(), tk.StringVar()
    ttk.Label(frame, textvariable=prediction, font=('Microsoft YaHei', 15)).pack(anchor='w', pady=4)
    ttk.Label(frame, textvariable=score, font=('Microsoft YaHei', 12)).pack(anchor='w', pady=4)
    status_label = tk.Label(frame, textvariable=status, anchor='w', font=('Microsoft YaHei', 13, 'bold'))
    status_label.pack(fill='x', pady=8)
    ttk.Label(frame, text='适用范围：CIFAR-10 十类及本项目的受扰条件。\n高可靠性分数不保证分类正确。',
              wraplength=580).pack(anchor='w', pady=(8, 0))
    current = {'path': None, 'photo': None}

    def show(path):
        result = demo.predict_file(path, method.get())
        with Image.open(path) as image:
            current['photo'] = ImageTk.PhotoImage(image.convert('RGB').resize((224, 224), Image.Resampling.NEAREST))
        current['path'] = path
        preview.configure(image=current['photo'])
        prediction.set(f"预测类别：{result['predicted_class_zh']}（{result['predicted_class']}）")
        score.set(f"可靠性（估计正确概率）：{result['reliability']:.2%}；接受阈值：{result['reliability_threshold']:.2%}")
        status.set(result['status'])
        status_label.configure(fg='#15803d' if result['accepted'] else '#b45309')
        return result

    def choose():
        path = filedialog.askopenfilename(title='选择 32×32 图片', filetypes=[('图片', '*.png *.jpg *.jpeg *.bmp')])
        if path:
            try:
                show(path)
            except (OSError, ValueError) as error:
                messagebox.showerror('图片无法处理', str(error))

    ttk.Button(toolbar, text='选择图片', command=choose).pack(side='left')
    selector.bind('<<ComboboxSelected>>', lambda _: show(current['path']) if current['path'] else None)
    return {'show': show, 'prediction': prediction, 'score': score, 'status': status, 'method': method}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, default=Path('outputs/final-protocol-v1.json'))
    parser.add_argument('--image', type=Path)
    parser.add_argument('--gui', action='store_true')
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--method', choices=DEMO_METHODS, default='RM-Clean')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    if not args.image and not args.gui:
        parser.error('Choose --image or --gui.')
    demo = ReliabilityDemo(args.protocol, args.device)
    if args.gui:
        import tkinter as tk
        root = tk.Tk()
        controls = build_gui(root, demo)
        controls['method'].set(args.method)
        if args.image:
            controls['show'](args.image)
        root.mainloop()
    else:
        result = demo.predict_file(args.image, args.method)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open('x', encoding='utf-8') as handle:
                json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
                handle.write('\n')
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
