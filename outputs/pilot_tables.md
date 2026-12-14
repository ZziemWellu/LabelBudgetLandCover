# Annotation-timing pilot

| Dataset | annotators | images | labels | t_image s (95% CI) | t_label s (95% CI) | median gap between labels s | agreement with reference % | unsure % |
|---|---|---|---|---|---|---|---|---|
| DeepGlobe | ZPW | 16 | 176 | -9.4 (-31.6–3.7) | 6.21 (3.35–10.38) | 2.87 | 33.3 | 9.7 |
| LoveDA | ZPW | 16 | 176 | 10.1 (-2.2–28.8) | 3.46 (2.92–4.64) | 2.91 | 37.6 | 10.8 |

## Label placement with labels corrupted by the measured confusion (run_v2_noise.py)

| Dataset | labels | clean: most spread | noisy: most spread | noisy: most concentrated | spread − concentrated (noisy) | pHolm | noisy plateau (labels/image within 2 points of best) |
|---|---|---|---|---|---|---|---|
| DeepGlobe | 300 | 47.2 | 13.5 | 7.2 (300/image) | +6.3 | 1.1e-05 | 1–10 |
| DeepGlobe | 1,000 | 52.1 | 13.3 | 8.3 (1000/image) | +4.9 | 5e-06 | 1–30 |
| DeepGlobe | 3,000 | 55.0 | 14.6 | 9.8 (1000/image) | +4.9 | 2e-07 | 1–100 |
| DeepGlobe | 10,000 | 59.4 | 19.3 | 14.6 (1000/image) | +4.7 | 5e-06 | 1–100 |
| LoveDA | 300 | 34.9 | 10.9 | 6.4 (300/image) | +4.5 | 0.029 | 1–10 |
| LoveDA | 1,000 | 35.6 | 10.8 | 5.0 (1000/image) | +5.8 | 0.0042 | 1–100 |
| LoveDA | 3,000 | 37.1 | 12.5 | 7.7 (1000/image) | +4.8 | 0.0024 | 1–30 |
| LoveDA | 10,000 | 40.4 | 17.1 | 12.4 (1000/image) | +4.7 | 0.0019 | 1–100 |
