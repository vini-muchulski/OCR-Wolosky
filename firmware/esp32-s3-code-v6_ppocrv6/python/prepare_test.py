import argparse
import shutil
import sys
from pathlib import Path

import cv2
import torch
from esp_ppq import TorchExecutor
from esp_ppq.quantization.qfunction.linear import PPQLinearQuant_toInt

PROJECT = Path(__file__).resolve().parents[1]
EXPERIMENT = PROJECT.parents[1] / "experimentos_esp_dl" / "PP-OCRv6_tiny_det_onnx"
DATA = PROJECT / "data"

sys.path.insert(0, str(EXPERIMENT))
from export_esp_dl import BUILD, TEST_IMAGES, build_variants, letterbox_bgr, normalize_bgr


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--rgb-only", action="store_true", help="Reutilizar detector e mapa de referência da etapa 1")
    mode.add_argument("--model-only", action="store_true", help="Copiar somente o detector para o firmware HTTP")
    args = parser.parse_args()
    DATA.mkdir(exist_ok=True)
    model = BUILD / "detector_512_esp32s3_w8a8.espdl"
    if args.model_only:
        shutil.copyfile(model, DATA / "detector.espdl")
        print(f"Modelo copiado para {DATA / 'detector.espdl'}")
        return
    image = TEST_IMAGES / "email.jpeg"
    bgr = cv2.imread(str(image))
    if bgr is None:
        raise FileNotFoundError(image)
    canvas, _ = letterbox_bgr(bgr, 512)
    cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).tofile(DATA / "email.rgb")
    print(f"RGB 512×512 salvo em {DATA / 'email.rgb'}")
    if args.rgb_only:
        reference = DATA / "expected.bin"
        if not (DATA / "detector.espdl").is_file() or not reference.is_file() or reference.stat().st_size != 512 * 512:
            raise ValueError("Execute prepare_test.py sem --rgb-only para gerar o modelo e a referência")
        return

    onnx = BUILD / "detector_512.onnx"
    if not model.is_file() or not onnx.is_file():
        raise FileNotFoundError("Exporte o detector com --size 512 --calibration calibration --variant W8A8")

    tensor = torch.from_numpy(normalize_bgr(canvas)[None])
    graph = build_variants(onnx, EXPERIMENT / "calibration", size=512, variant="W8A8", export=False)["W8A8"]
    input_config = graph.inputs["x"].dest_op_configs[0]
    output_config = graph.outputs["fetch_name_0"].source_op_config
    for config, exponent in ((input_config, -6), (output_config, -7)):
        if config.num_of_bits != 8 or config.scale.item() != 2**exponent or config.offset.item() != 0:
            raise ValueError(f"Quantização incompatível com INT8 e expoente {exponent}")

    pixels = PPQLinearQuant_toInt(tensor, input_config)
    executor = TorchExecutor(graph=graph, device="cpu")
    output = executor.forward(pixels.float() * input_config.scale)[0]
    expected = PPQLinearQuant_toInt(output, output_config)
    if pixels.dtype != torch.int8 or expected.dtype != torch.int8 or expected.shape != (1, 1, 512, 512):
        raise ValueError("Tensores incompatíveis com o detector W8A8")

    shutil.copyfile(model, DATA / "detector.espdl")
    expected.detach().numpy().tofile(DATA / "expected.bin")
    print(f"{image.name} | ESP-PPQ W8A8 | pixels acima de 0,2: {(expected >= 26).sum().item()}")
    print(f"Arquivos gerados em {DATA}")


if __name__ == "__main__":
    main()
