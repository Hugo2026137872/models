# Qwen2.5-VL-3B-Instruct LoRA (`qwen_lora`)

Self-contained zero-shot baseline + LoRA fine-tuning folder using the shared `data/hme100k/` RGB shards and `augmentations.py`.

## 1. Zero-Shot Baseline (before fine-tuning)
Test on your 31 real university math photos (`test_photos/`):
```powershell
python qwen_lora/eval_qwen.py --image-dir test_photos --output qwen_lora/zeroshot_real.html
```
Test on 200 HME100K held-out test photos:
```powershell
python qwen_lora/eval_qwen.py --eval-test --max-samples 200 --output qwen_lora/zeroshot_hme.html
```

## 2. LoRA Fine-Tuning on HME100K (RTX 5060 Ti 16 GB)
```powershell
python qwen_lora/train_qwen_lora.py --epochs 2 --train-fraction 0.25
```
For a full 100% pass:
```powershell
python qwen_lora/train_qwen_lora.py --epochs 2 --train-fraction 1.0
```

## 3. Evaluate Fine-Tuned LoRA Adapter
```powershell
python qwen_lora/eval_qwen.py --adapter qwen_lora/checkpoints/best_lora --eval-test --max-samples 200 --output qwen_lora/lora_hme.html
python qwen_lora/eval_qwen.py --adapter qwen_lora/checkpoints/best_lora --image-dir test_photos --output qwen_lora/lora_real.html
```
