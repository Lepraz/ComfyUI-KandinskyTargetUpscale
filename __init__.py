"""Kandinsky Target Size Upscale — обёртка над ComfyUI-KandinskySR (PedroMarinhoDev).
Сценарии: целевой размер по длинной стороне / refine без изменения размера / чистые x2-x4.
Нерелевантные виджеты скрываются через вложенные DynamicCombo (как в core-узле Resize Image/Mask).
Лицензия: GPL-3.0, как у исходных узлов ComfyUI-KandinskySR."""
import os
import sys

import comfy.utils
from comfy_api.latest import ComfyExtension, io


def _custom_nodes_root():
    """.../ComfyUI/custom_nodes — от расположения этого файла."""
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _find_kandinsky_sr():
    """Находит пак ComfyUI-KandinskySR независимо от имени папки
    (git clone: 'ComfyUI-KandinskySR', установка из реестра: 'kandinsky-sr-native')."""
    root = _custom_nodes_root()
    try:
        names = sorted(os.listdir(root))
    except OSError:
        return None
    for name in names:
        cand = os.path.join(root, name)
        if os.path.isfile(os.path.join(cand, "kandinsky_sr", "image", "upscale.py")):
            return cand
    return None


_ks = None


def _get_ks():
    global _ks
    if _ks is not None:
        return _ks
    d = _find_kandinsky_sr()
    if d is None:
        raise RuntimeError("Kandinsky Target Upscale: не найден ComfyUI-KandinskySR "
                           "(искал kandinsky_sr/image/upscale.py в " + _custom_nodes_root() + ")")
    if d not in sys.path:
        sys.path.insert(0, d)
    from kandinsky_sr.image import upscale as ks
    _ks = ks
    return _ks


TARGETS = {
    "custom": 0,
    "HD 1280": 1280,
    "Full HD 1920": 1920,
    "2K 2560": 2560,
    "3K 3072": 3072,
    "4K 3840": 3840,
    "5K 5120": 5120,
    "8K 7680": 7680,
}


def _fit_long_side(image, size, method):
    """[B,H,W,C] -> длинная сторона == size, пропорции сохраняются."""
    h, w = image.shape[1], image.shape[2]
    if max(h, w) == size:
        return image
    k = size / max(h, w)
    nw, nh = max(1, round(w * k)), max(1, round(h * k))
    x = image.movedim(-1, 1)                      # [B,C,H,W]
    x = comfy.utils.common_upscale(x, nw, nh, method, "disabled")
    return x.movedim(1, -1)


class KandinskyTargetUpscale(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        # вложенное динамическое комбо: число появляется только при target = custom
        target_options = [io.DynamicCombo.Option("custom", [
            io.Int.Input("custom size", default=2560, min=256, max=16384, step=8,
                         tooltip="Целевая ДЛИННАЯ сторона в пикселях. "
                                 "Пропорции сохраняются, короткая сторона считается автоматически."),
        ])]
        target_options += [io.DynamicCombo.Option(name, [])
                           for name in TARGETS.keys() if name != "custom"]

        return io.Schema(
            node_id="KandinskyTargetUpscale",
            display_name="Kandinsky Target Size Upscale",
            category="Kandinsky SR",
            description="Kandinsky ImageSR 2.0: целевой размер по длинной стороне, "
                        "refine без изменения размера, чистые x2/x4.",
            inputs=[
                io.Custom("KANDINSKY_IMAGE_SR").Input("model"),
                io.Vae.Input("vae"),
                io.Image.Input("image"),
                io.DynamicCombo.Input(
                    "mode",
                    tooltip="Сценарий работы. Лишние виджеты скрываются автоматически.",
                    options=[
                        io.DynamicCombo.Option("target size", [
                            io.DynamicCombo.Input(
                                "target",
                                tooltip="Пресет цели по длинной стороне или custom + свой размер",
                                options=target_options,
                            ),
                            io.Combo.Input("detail source", options=["auto", "source (2x)", "model (4x)"], default="auto",
                                           tooltip="Откуда берётся деталь ПРИ ФИКСИРОВАННОЙ ЦЕЛИ (выход всё равно = цель): "
                                                   "source (2x) = старт с цель/2, максимум настоящей детали из исходника; "
                                                   "model (4x) = старт с цель/4, модель восстанавливает больше сама; "
                                                   "auto = выбор по размеру исходника. Не то же самое, что pure x2/x4."),
                        ]),
                        io.DynamicCombo.Option("refine (keep size)", []),
                        io.DynamicCombo.Option("pure x2 of input", []),
                        io.DynamicCombo.Option("pure x4 of input", []),
                    ],
                ),
                io.Int.Input("creativity", default=4, min=0, max=8,
                             tooltip="0 = минимальное вмешательство, 8 = максимум привнесённых деталей"),
                io.Combo.Input("kernels", options=["fast", "exact"], default="fast",
                               tooltip="fast: ~2x быстрее (CUDA+Triton); exact: побитово как эталон"),
                io.Int.Input("tile_batch_size", default=1, min=1, max=16,
                             tooltip="Держите 1: больше тайлов = больше VRAM, но не быстрее"),
            ],
            outputs=[io.Image.Output(display_name="IMAGE")],
        )

    @classmethod
    def execute(cls, model, vae, image, mode, creativity, kernels, tile_batch_size) -> io.NodeOutput:
        ks = _get_ks()

        image = image.float().cpu()
        h, w = image.shape[1], image.shape[2]
        L = max(h, w)
        m = mode["mode"]

        # Рефайн без изменения размера (внутри 2x + возврат к исходной длинной стороне)
        if m == "refine (keep size)":
            out = ks.upscale(model, vae, image, 2, creativity, tile_batch_size, kernels)
            out = _fit_long_side(out, L, "lanczos")
            return io.NodeOutput(out)

        # Стандартные множители от размера исходника (как родной KandinskyImageSRUpscale)
        if m == "pure x2 of input":
            return io.NodeOutput(ks.upscale(model, vae, image, 2, creativity, tile_batch_size, kernels))
        if m == "pure x4 of input":
            return io.NodeOutput(ks.upscale(model, vae, image, 4, creativity, tile_batch_size, kernels))

        # Целевой размер по длинной стороне; target приходит вложенным словарём
        traw = mode.get("target")
        if isinstance(traw, dict):
            tname = traw.get("target", "custom")
            csize = int(traw.get("custom size", 2560))
        else:  # защитный фолбэк, если фронтенд положит значения плоско
            tname = traw or "custom"
            csize = int(mode.get("custom size", 2560))
        T = TARGETS.get(tname, 0) or csize

        sm = mode.get("detail source", "auto")
        if sm == "source (2x)":
            factor = 2
        elif sm == "model (4x)":
            factor = 4
        else:  # auto: множитель, при котором пре-ресайз меньше всего искажает вход
            factor = 2 if abs(L - T / 2) <= abs(L - T / 4) else 4

        pre = max(1, round(T / factor))
        work = _fit_long_side(image, pre, "lanczos")          # вход -> цель/множитель
        out = ks.upscale(model, vae, work, factor, creativity, tile_batch_size, kernels)
        out = _fit_long_side(out, T, "lanczos")               # страховка: ровно цель
        return io.NodeOutput(out)


class KandinskyTargetExtension(ComfyExtension):
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [KandinskyTargetUpscale]


async def comfy_entrypoint() -> KandinskyTargetExtension:
    return KandinskyTargetExtension()