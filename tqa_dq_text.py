from transformers import RobertaTokenizerFast, AdamW, get_linear_schedule_with_warmup
import torch
import sys
import argparse
import numpy as np
import random
import os

# 引入我们刚才写好的 get_data_dq_as_text
from aux_methods import get_data_dq_as_text, process_data_ndq, training_ndq
from models.new_model import RobertaAdaLoGN


def main(argv):
    parser = argparse.ArgumentParser(description='TQA Diagram Question (Text-Only Mode) with AdaLoGN')
    required = parser.add_argument_group('required arguments')
    required.add_argument('-r', '--retrieval', choices=['IR', 'NSP', 'NN'], help='retrieval solver', required=True)

    parser.add_argument('-d', '--device', default='gpu', choices=['gpu', 'cpu'])
    # 建议使用经过 NDQ 训练后的权重作为预训练起点，效果可能更好
    parser.add_argument('-p', '--pretrainings', default="checkpoints/pretrainings_e4_state_dict.pth")
    parser.add_argument('-b', '--batchsize', default=2, type=int)
    parser.add_argument('-acc', '--accumulation_steps', default=4, type=int)
    parser.add_argument('-x', '--maxlen', default=128, type=int)
    parser.add_argument('-l', '--lr', default=1e-5, type=float)
    parser.add_argument('-e', '--epochs', default=4, type=int)
    parser.add_argument('-s', '--save', default=False, action='store_true')

    args = parser.parse_args()
    print(args)

    print(f"Initializing RobertaAdaLoGN for DQ (Text-Only)...")
    model = RobertaAdaLoGN.from_pretrained("./checkpoints/roberta-large", num_labels=1)

    if args.pretrainings and os.path.exists(args.pretrainings):
        print(f"Loading weights from {args.pretrainings}...")
        try:
            state_dict = torch.load(args.pretrainings, map_location='cpu')
            model.load_state_dict(state_dict, strict=False)
            print("Weights loaded.")
        except Exception as e:
            print(f"Warning: Loading weights failed: {e}")

    tokenizer = RobertaTokenizerFast.from_pretrained('./checkpoints/roberta-large')

    if args.device == "gpu":
        device = torch.device("cuda")
        model.cuda()

    model.zero_grad()

    # 关键：调用 get_data_dq_as_text
    raw_data_train = get_data_dq_as_text("train", args.retrieval, tokenizer, args.maxlen)
    raw_data_val = get_data_dq_as_text("val", args.retrieval, tokenizer, args.maxlen)

    # 复用处理流程
    train_dataloader = process_data_ndq(raw_data_train, args.batchsize, "train")
    val_dataloader = process_data_ndq(raw_data_val, args.batchsize, "val")

    optimizer = AdamW(model.parameters(), lr=args.lr, eps=1e-8)
    total_steps = len(train_dataloader) // args.accumulation_steps * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=total_steps)

    # 训练
    training_ndq(model, train_dataloader, val_dataloader, optimizer, scheduler, args.epochs, args.retrieval, device,
                 args.save, "dq_text", accumulation_steps=args.accumulation_steps)


if __name__ == "__main__":
    seed_val = 42
    random.seed(seed_val)
    np.random.seed(seed_val)
    torch.manual_seed(seed_val)
    torch.cuda.manual_seed_all(seed_val)
    main(sys.argv[1:])