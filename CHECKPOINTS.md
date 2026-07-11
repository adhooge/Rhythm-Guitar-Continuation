# Public Checkpoints

Six PyTorch checkpoint state dictionaries are included in `checkpoints/public/`.

The included public checkpoints are:

| Filename | Configuration | Training stage | SHA-256 |
| --- | --- | --- | --- |
| `base_dl_pretrain_only.pt` | Base DL | Pretraining only | `5c6d1961276aecfc548ffe036935d4ed24deea8f192bb99e3875f89ba4753c21` |
| `dl.pt` | Full DL model | Finetuned | `8efe4cc0f8404c7ac302324345108289b73f703b2610b99cd906718d2f81c6e0` |
| `dl_no_diagram_loss.pt` | DL without diagram loss | Finetuned | `e405f3344afd623a79b8f4f76603332ab6f278ad003848500ae44c18dc8e5b11` |
| `dl_without_preattention_conditioning.pt` | DL without preattention conditioning | Finetuned | `58ff58c7ae75cf38a24cabdfa63132efcea10c7d839a11cf4c8a59c710c70932` |
| `dl_without_bar_numbers_conditioning.pt` | DL without bar-number conditioning | Finetuned | `a1c9b7c3dd81bbb453238cf7205799ad35bf19f1e6625f5bd283917090c4e7c7` |
| `dl_without_texture_conditioning.pt` | DL without texture conditioning | Finetuned | `b4b7cbe0c43c29e5bd04cb07929211c59cc2a0adb12505b425b3b71ec340f1a7` |
