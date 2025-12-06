from transformers import RobertaTokenizerFast, AdamW, get_linear_schedule_with_warmup
import torch
import sys
import argparse
import numpy as np
import random
import os
from transformers import RobertaTokenizer, AdamW, get_linear_schedule_with_warmup
from aux_methods import get_data_ndq, process_data_ndq, training_ndq
from models.new_model import RobertaAdaLoGN


def main(argv):
    parser = argparse.ArgumentParser(description='TQA Multiple Choice Task with AdaLoGN')
    required = parser.add_argument_group('required arguments')
    required.add_argument('-r', '--retrieval', choices=['IR', 'NSP', 'NN'], help='retrieval solver for the contexts.',
                          required=True)
    parser.add_argument('-t', '--dataset', default='ndq', choices=['ndq', 'dq'],
                        help='dataset to train the model with.')
    parser.add_argument('-d', '--device', default='gpu', choices=['gpu', 'cpu'], help='device options: cpu or gpu.')
    parser.add_argument('-p', '--pretrainings', default="checkpoints/pretrainings_e4.pth", help='path to pretrainings.')

    # --- 优化参数 ---
    parser.add_argument('-b', '--batchsize', default=2, type=int,
                        help='size of the batches. Suggest 1 or 2 for AdaLoGN.')
    parser.add_argument('-acc', '--accumulation_steps', default=4, type=int, help='Gradient accumulation steps.')
    # ----------------

    parser.add_argument('-x', '--maxlen', default=128, type=int, help='max sequence length.')
    parser.add_argument('-l', '--lr', default=1e-5, type=float, help='learning rate. Default: 1e-5')
    parser.add_argument('-e', '--epochs', default=4, type=int, help='number of epochs. Default: 4')
    parser.add_argument('-s', '--save', default=False, help='save model at the end of the training',
                        action='store_true')
    args = parser.parse_args()
    print(args)

    print(f"Initializing RobertaAdaLoGN for {args.dataset} task...")
    model = RobertaAdaLoGN.from_pretrained("./checkpoints/roberta-large", num_labels=1)

    # === 修复开始：强制加载权重逻辑 ===
    load_path = args.pretrainings
    if load_path == "checkpoints/pretrainings_e4.pth":
        load_path = "checkpoints/pretrainings_e4_state_dict.pth"

    if load_path and os.path.exists(load_path):
        print(f"Loading weights from {load_path} ...")
        try:
            state_dict = torch.load(load_path, map_location="cpu")
            # strict=False 忽略 GNN 参数
            missing, unexpected = model.load_state_dict(state_dict, strict=False)
            print(f"Success! Loaded ISAAQ pretrained weights. (GNN layers initialized randomly)")
        except Exception as e:
            print(f"ERROR: Failed to load weights: {e}")
            exit(1)
    else:
        print(f"WARNING: Weight file '{load_path}' NOT FOUND! Training from scratch.")
    # === 修复结束 ===

    # !!! 关键修复：使用 RobertaTokenizerFast !!!
    print("Loading Fast Tokenizer for offset mapping support...")
    tokenizer = RobertaTokenizerFast.from_pretrained('./checkpoints/roberta-large')

    if args.device == "gpu":
        device = torch.device("cuda")
        model.cuda()
    elif args.device == "cpu":
        device = torch.device("cpu")
        model.cpu()

    model.zero_grad()

    # 获取数据
    raw_data_train = get_data_ndq(args.dataset, "train", args.retrieval, tokenizer, args.maxlen)
    raw_data_val = get_data_ndq(args.dataset, "val", args.retrieval, tokenizer, args.maxlen)

    train_dataloader = process_data_ndq(raw_data_train, args.batchsize, "train")
    val_dataloader = process_data_ndq(raw_data_val, args.batchsize, "val")

    optimizer = AdamW(model.parameters(), lr=args.lr, eps=1e-8)
    # 计算 Total Steps (考虑梯度累积)
    total_steps = (len(train_dataloader) // args.accumulation_steps) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=total_steps)

    training_ndq(model, train_dataloader, val_dataloader, optimizer, scheduler, args.epochs, args.retrieval, device,
                 args.save, args.dataset, accumulation_steps=args.accumulation_steps)


if __name__ == "__main__":
    seed_val = 42
    random.seed(seed_val)
    np.random.seed(seed_val)
    torch.manual_seed(seed_val)
    torch.cuda.manual_seed_all(seed_val)
    main(sys.argv[1:])