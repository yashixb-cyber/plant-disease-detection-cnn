"""
Plant Disease Detection - web app (run on your own laptop)

Usage:
    pip install -r requirements.txt
    python app/app.py                         # uses the best model found in models/
    python app/app.py --model models/basic_cnn.keras
    python app/app.py --share                 # also create a public link

Before running, download from Google Drive (MyDrive/plant-disease-project/models/):
    effnetv2_best.keras (from Notebook 5, recommended), mobilenetv2_field.keras, mobilenetv2_plus.keras,
    mobilenetv2.keras, basic_cnn.keras,
    class_names.json  ->  put them in the  models/  folder.
"""
import argparse
import json
import os

import numpy as np
from PIL import Image, ImageOps

IMG_SIZE = 224
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def pretty_name(folder_name):
    """'Tomato___Early_blight' -> 'Tomato - Early blight'"""
    crop, disease = folder_name.split('___')
    crop = crop.replace('_', ' ').replace(',', '').strip()
    disease = disease.replace('_', ' ').strip()
    return f'{crop} - {disease[0].upper() + disease[1:]}'


def crop_of(folder_name):
    return folder_name.split('___')[0].replace('_', ' ').replace(',', '').strip()


def preprocess(pil_img, size=IMG_SIZE):
    """Same as training: fix phone-photo rotation, RGB, 224x224, pixel values 0-255
    (the model normalises internally)."""
    img = ImageOps.exif_transpose(pil_img).convert('RGB').resize((size, size), Image.BILINEAR)
    return np.asarray(img, dtype=np.float32)[None, ...]


def main():
    parser = argparse.ArgumentParser(description='Plant disease detection web app')
    # use the best single model available: EfficientNetV2-S (Nb 6) > EfficientNetV2-B0 (Nb 5) > MobileNetV2 (Nb 4)
    candidates = ['effnetv2s_best.keras', 'effnetv2_best.keras', 'mobilenetv2_field.keras', 'mobilenetv2.keras']
    default_model = next((os.path.join(ROOT, 'models', f) for f in candidates
                          if os.path.exists(os.path.join(ROOT, 'models', f))),
                         os.path.join(ROOT, 'models', 'mobilenetv2.keras'))
    parser.add_argument('--model', default=default_model)
    parser.add_argument('--classes', default=os.path.join(ROOT, 'models', 'class_names.json'))
    parser.add_argument('--share', action='store_true', help='create a public gradio.live link')
    args = parser.parse_args()

    for path in [args.model, args.classes]:
        if not os.path.exists(path):
            raise SystemExit(f'File not found: {path}\n'
                             'Download the trained model files from Google Drive into the models/ folder.')

    import gradio as gr
    from tensorflow import keras

    model = keras.models.load_model(args.model)
    with open(args.classes) as f:
        class_names = json.load(f)
    labels = [pretty_name(c) for c in class_names]
    crops = sorted({crop_of(c) for c in class_names})
    uncertain = 0.60   # below this confidence the app says it is not sure

    def predict(pil_img, crop=None):
        if pil_img is None:
            return {}, 'Please upload a leaf image.'
        if not crop:
            return {}, '### 🌱 Please choose the crop (plant) first, then click Submit.'
        x = preprocess(pil_img, model.input_shape[1])          # 224 or 256, whatever the model expects
        probs = (model.predict(x, verbose=0)[0]                  # test-time augmentation: average with flips
                 + model.predict(x[:, :, ::-1], verbose=0)[0]
                 + model.predict(x[:, ::-1], verbose=0)[0]) / 3
        # the user told us the plant: compare only that crop's classes, then rescale to 100%
        mask = np.array([crop_of(c) == crop for c in class_names])
        probs = np.where(mask, probs, 0.0)
        probs = probs / max(probs.sum(), 1e-12)
        order = np.argsort(-probs)
        top, second = int(order[0]), int(order[1])
        conf = probs[top]
        if conf < uncertain:
            msg = (f'### ❓ Uncertain\n**Most likely:** {labels[top]} ({conf * 100:.1f}%)  \n'
                   f'**Also possible:** {labels[second]} ({probs[second] * 100:.1f}%)\n\n'
                   '_The model is not sure. Try a clearer photo where one leaf fills the frame, '
                   'and please confirm with an agricultural expert._')
        else:
            status = '✅ Healthy' if 'healthy' in class_names[top] else '⚠️ Disease detected'
            msg = f'### {status}\n**Prediction:** {labels[top]}  \n**Confidence:** {conf * 100:.1f}%'
        msg += f'  \n_Compared only {crop} classes._'
        return {labels[i]: float(p) for i, p in enumerate(probs) if p > 0}, msg

    examples_dir = os.path.join(ROOT, 'app', 'examples')
    examples = ([[os.path.join(examples_dir, f), crop_of(os.path.splitext(f)[0])]
                 for f in sorted(os.listdir(examples_dir))
                 if f.lower().endswith(('.jpg', '.jpeg', '.png')) and '___' in f]
                if os.path.isdir(examples_dir) else None)

    gr.Interface(
        fn=predict,
        inputs=[gr.Image(type='pil', label='1. Upload a leaf photo'),
                gr.Dropdown(crops, value=None, label='2. Choose the crop (required)')],
        outputs=[gr.Label(num_top_classes=3, label='Top-3 predictions'), gr.Markdown()],
        title='🌿 Plant Disease Detection (CNN)',
        description=f'Model: {os.path.basename(args.model)} · 38 classes · 14 crops. '
                    'Upload one leaf, choose the plant, and click Submit. '
                    'Study project, not a replacement for an agricultural expert.',
        examples=examples or None,
    ).launch(share=args.share)


if __name__ == '__main__':
    main()
