# ComfyUI-KandinskyTargetUpscale

**RU:** Узел-обёртка над Kandinsky ImageSR 2.0 (пак ComfyUI-KandinskySR от PedroMarinhoDev).
**EN:** A wrapper node around Kandinsky ImageSR 2.0 (PedroMarinhoDev/ComfyUI-KandinskySR pack).

## Возможности / Features
- **target size** — любой вход приводится к целевой длинной стороне: пресеты HD 1280 / Full HD 1920 / 2K 2560 / 3K 3072 / 4K 3840 / 5K 5120 / 8K 7680 или `custom` + свой размер (поле `custom size` появляется только при `target = custom`). Пропорции сохраняются.
- **refine (keep size)** — прогон детализации без изменения размера (аналог «1x» у SeedVR): внутри 2x + возврат к исходной длинной стороне.
- **pure x2 / x4 of input** — классический апскейл множителем, как родной узел.
- Динамический UI: нерелевантные настройки скрываются автоматически.

## Требования / Requirements
- ComfyUI 0.46+
- Установленный пак [ComfyUI-KandinskySR](https://github.com/PedroMarinhoDev/ComfyUI-KandinskySR) (узел использует его функцию `upscale()`; имя папки пака не важно)
- Веса: `kandinsky_image_sr_2.0_int8_convrot.safetensors` (или bf16) в `models/diffusion_models/kandinsky-sr/`
- VAE: `ae.safetensors` (FLUX.1 VAE) в `models/vae/`

## Установка / Installation
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Lepraz/ComfyUI-KandinskyTargetUpscale.git