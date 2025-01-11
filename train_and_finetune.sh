# This script performs a series of pretraining and finetuning steps for a model.
# 
# Steps:
# 1. Pretrain the model on NTU dataset with a high mask ratio (90%) and save the checkpoint.
# 2. Pretrain the model on NTU dataset with a lower mask ratio (75%) using the checkpoint from step 1 and save the new checkpoint.
# 3. Pretrain the model on NTU dataset with an even lower mask ratio (50%) and a smaller batch size using the checkpoint from step 3 and save the new checkpoint.

# 4. Finetune the model on KIMORE dataset using the checkpoint from step 1.
# 5. Finetune the model on KIMORE dataset using the checkpoint from step 3.
# 6. Finetune the model on KIMORE dataset using the checkpoint from step 5.
python src/pretrain_ntu.py logger.name=stage0 model.lora_stage=stage0 model.mask_ratio=0.90
python src/pretrain_ntu.py logger.name=stage1 model.lora_stage=stage1 model.mask_ratio=0.75 ckpt_path=./logs/pretrain_ntu/stage0/checkpoints/last.ckpt
python src/pretrain_ntu.py logger.name=stage2 model.lora_stage=stage2 model.mask_ratio=0.50 model.lora_stage=stage2 data.dataloader.train.batch_size=16 ckpt_path=./logs/pretrain_ntu/stage1/checkpoints/last.ckpt 

python src/finetune_kimore.py logger.name=stage0 model.lora_stage=stage0 ckpt_path=./logs/pretrain_ntu/stage0/checkpoints/last.ckpt
python src/finetune_kimore.py logger.name=stage1 model.lora_stage=stage1 ckpt_path=./logs/pretrain_ntu/stage1/checkpoints/last.ckpt
python src/finetune_kimore.py logger.name=stage2 model.lora_stage=stage2 ckpt_path=./logs/pretrain_ntu/stage2/checkpoints/last.ckpt