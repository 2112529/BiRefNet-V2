"""The files next to onnx/ that transformers.js reads: preprocessor_config.json and two entries of config.json."""
import json
import os

from common import IMAGENET_MEAN, IMAGENET_STD


def preprocessor_config(size_wh):
    """The preprocessing of the model cards, written as the BiRefNet (v1) ONNX models of the community write it."""
    w, h = size_wh
    return {
        'do_normalize': True, 'do_rescale': True, 'do_resize': True,
        'feature_extractor_type': 'ViTFeatureExtractor', 'image_mean': list(IMAGENET_MEAN),
        'image_processor_type': 'ViTFeatureExtractor', 'image_std': list(IMAGENET_STD),
        'resample': 2, 'rescale_factor': 1 / 255, 'size': {'height': h, 'width': w},
    }


def write_json(path, data):
    with open(path, 'w') as f:  # the format transformers writes config.json in
        f.write(json.dumps(data, indent=2, sort_keys=True) + '\n')


def write_repo_configs(src, dst, scales, js_config):
    """dst/config.json = src/config.json plus `fp16_rescaling` (factors for fp16_safe.make_fp16_safe) and
    `transformers.js_config` (default dtype of transformers.js); dst/preprocessor_config.json. src may equal dst."""
    config = json.load(open(os.path.join(src, 'config.json')))
    config['fp16_rescaling'] = scales
    config['transformers.js_config'] = js_config
    write_json(os.path.join(dst, 'config.json'), config)
    write_json(os.path.join(dst, 'preprocessor_config.json'), preprocessor_config(config['size']))
