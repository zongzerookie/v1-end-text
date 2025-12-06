from transformers import RobertaTokenizerFast, AdamW, get_linear_schedule_with_warmup
import torch
import sys
import argparse
import numpy as np
import random
import os

from aux_methods import get_data_tf, process_data_ndq, training_tf
from models.new_model import RobertaAdaLoGN  # 确保 models/new_model.py 存在


def main(argv):
    parser = argparse.ArgumentParser(description='TQA True/False Task with AdaLoGN')
    required = parser.add_argument_group('required arguments')
    required.add_argument('-r', '--retrieval', choices=['IR', 'NSP', 'NN'],
                          help='retrieval solver for the contexts. Options: IR, NSP or NN', required=True)
    parser.add_argument('-d', '--device', default='gpu', choices=['gpu', 'cpu'],
                        help='device to train the model with. Options: cpu or gpu. Default: gpu')
    parser.add_argument('-p', '--pretrainings', default="checkpoints/pretrainings_e4.pth",
                        help='path to the pretrainings model.')

    # --- 优化参数 ---
    parser.add_argument('-b', '--batchsize', default=8, type=int, help='size of the batches. Default: 8')
    parser.add_argument('-acc', '--accumulation_steps', default=1, type=int, help='Gradient accumulation steps.')
    # ----------------

    parser.add_argument('-x', '--maxlen', default=64, type=int, help='max sequence length. Default: 64')
    parser.add_argument('-l', '--lr', default=1e-5, type=float, help='learning rate. Default: 1e-5')
    parser.add_argument('-e', '--epochs', default=2, type=int, help='number of epochs. Default: 2')
    parser.add_argument('-s', '--save', default=False, help='save model at the end of the training',
                        action='store_true')
    args = parser.parse_args()
    print(args)

    # 1. 初始化 AdaLoGN 模型
    # TF 任务是二分类 (num_labels=2)
    print("Initializing RobertaAdaLoGN for TF task...")
    model = RobertaAdaLoGN.from_pretrained("./checkpoints/roberta-large", num_labels=2)

    # 加载预训练权重
    if args.pretrainings:
        load_path = args.pretrainings
        # 自动重定向旧路径
        if load_path == "checkpoints/pretrainings_e4.pth":
            load_path = "checkpoints/pretrainings_e4_state_dict.pth"

        if os.path.exists(load_path):
            print(f"Loading weights from {load_path} ...")
            try:
                state_dict = torch.load(load_path, map_location='cpu')
                # strict=False 忽略 GNN 层的新参数
                missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
                print(f"Weights loaded. Missing keys (GNN layers initialized randomly): {len(missing_keys)}")
            except Exception as e:
                print(f"Error loading weights: {e}")
                exit(1)
        else:
            print(f"Warning: Pretraining file {load_path} not found. Training from scratch.")

    # --- 修正：使用 Fast Tokenizer ---
    tokenizer = RobertaTokenizerFast.from_pretrained('./checkpoints/roberta-large')

    if args.device == "gpu":
        device = torch.device("cuda")
        model.cuda()
    if args.device == "cpu":
        device = torch.device("cpu")
        model.cpu()

    model.zero_grad()

    # 2. 数据准备
    raw_data_train = get_data_tf("train", args.retrieval, tokenizer, args.maxlen)
    raw_data_val = get_data_tf("val", args.retrieval, tokenizer, args.maxlen)

    train_dataloader = process_data_ndq(raw_data_train, args.batchsize, "train")
    val_dataloader = process_data_ndq(raw_data_val, args.batchsize, "val")

    # 3. 优化器与调度器
    optimizer = AdamW(model.parameters(), lr=args.lr, eps=1e-8)
    # 计算总步数时考虑梯度累积
    total_steps = (len(train_dataloader) // args.accumulation_steps) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=total_steps)

    # 4. 开始训练
    # --- 修正：传入 accumulation_steps ---
    training_tf(model, train_dataloader, val_dataloader, optimizer, scheduler, args.epochs,
                args.retrieval, device, args.save, accumulation_steps=args.accumulation_steps)


if __name__ == "__main__":
    seed_val = 42
    random.seed(seed_val)
    np.random.seed(seed_val)
    torch.manual_seed(seed_val)
    torch.cuda.manual_seed_all(seed_val)
    main(sys.argv[1:])