from transformers import RobertaTokenizer
import numpy as np
import json
from tqdm import tqdm
import torch
import random
import sys
import argparse
import os

# 引入核心组件
from aux_methods import get_data_ndq, process_data_ndq, validation_ndq, get_upper_bound, ensembler
from models.new_model import RobertaAdaLoGN
from transformers import RobertaTokenizerFast, AdamW, get_linear_schedule_with_warmup

def main(argv):
    parser = argparse.ArgumentParser(description='Ensemble evaluation for TQA NDQ')
    parser.add_argument('-d', '--device', default='gpu', choices=['gpu', 'cpu'], help='device to use.')

    # --- 根据你的训练结果，更新了默认路径 ---
    # IR: Epoch 2 (0.6882)
    # NSP: Epoch 3 (0.6824)
    # NN: Epoch 2 (0.6477)
    default_paths = [
        "checkpoints/tmc_ndq_adalog_roberta_IR_e2.pth",
        "checkpoints/tmc_ndq_adalog_roberta_NSP_e3.pth",
        "checkpoints/tmc_ndq_adalog_roberta_NN_e2.pth"
    ]

    parser.add_argument('-p', '--pretrainingslist', nargs='+', default=default_paths,
                        help='List of 3 checkpoint paths (IR, NSP, NN).')
    parser.add_argument('-x', '--maxlen', default=128, type=int, help='max sequence length. Must match training.')
    parser.add_argument('-b', '--batchsize', default=16, type=int, help='Batch size for inference.')
    args = parser.parse_args()
    print(args)

    if len(args.pretrainingslist) != 3:
        print("Error: You must provide exactly 3 checkpoints (IR, NSP, NN).")
        return

    retrieval_solvers = ["IR", "NSP", "NN"]
    tokenizer = RobertaTokenizerFast.from_pretrained('./checkpoints/roberta-large')

    max_len = args.maxlen
    batch_size = args.batchsize
    dataset_name = "ndq"

    if args.device == "gpu":
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    feats_train = []  # 这里指 Validation 集特征 (用于训练 Ensemble 分类器)
    feats_test = []  # 这里指 Test 集特征

    labels_train = None
    labels_test = None

    # === 串行处理每个模型，防止显存爆炸 ===
    for ckpt_path, retrieval_solver in zip(args.pretrainingslist, retrieval_solvers):
        print(f"\n===================================================")
        print(f"Processing Solver: {retrieval_solver}")
        print(f"Checkpoint: {ckpt_path}")
        print(f"===================================================")

        # 1. 初始化模型结构
        print("Initializing Model...")
        model = RobertaAdaLoGN.from_pretrained("./checkpoints/roberta-large", num_labels=1)

        # 2. 加载权重
        if os.path.exists(ckpt_path):
            state_dict = torch.load(ckpt_path, map_location='cpu')
            model.load_state_dict(state_dict, strict=True)
            print("Weights loaded successfully.")
        else:
            print(f"Error: Checkpoint {ckpt_path} not found!")
            return

        model.to(device)
        model.eval()

        # 3. 处理 Validation 数据 (用于训练 Ensemble 的逻辑回归层)
        print(f"Extracting features from VALIDATION set ({retrieval_solver})...")
        raw_data_val = get_data_ndq(dataset_name, "val", retrieval_solver, tokenizer, max_len)
        # 注意：这里我们只用 process_data_ndq 打包，validation_ndq 进行推理
        val_dataloader = process_data_ndq(raw_data_val, batch_size, "val")

        # 提取 Logits
        val_logits = validation_ndq(model, val_dataloader, device)
        feats_train.append(val_logits)

        # 记录 Label (只需记录一次，因为所有模型的 Label 是一样的)
        if labels_train is None:
            # raw_data_val 的第3个元素是 labels_list (索引 2)
            labels_train = raw_data_val[2]

        # 4. 处理 Test 数据
        print(f"Extracting features from TEST set ({retrieval_solver})...")
        raw_data_test = get_data_ndq(dataset_name, "test", retrieval_solver, tokenizer, max_len)
        test_dataloader = process_data_ndq(raw_data_test, batch_size, "test")

        test_logits = validation_ndq(model, test_dataloader, device)
        feats_test.append(test_logits)

        if labels_test is None:
            labels_test = raw_data_test[2]

        # 5. 清理显存 (关键！)
        del model
        del raw_data_val
        del raw_data_test
        del val_dataloader
        del test_dataloader
        torch.cuda.empty_cache()
        print("GPU cache cleared.")

    # === 执行集成 ===
    print("\nCalculating Ensemble Results...")

    # 计算上限 (Oracle Accuracy)
    upper_bound_train = get_upper_bound(feats_train, labels_train)
    print(f"Upper Bound (Oracle) on Validation Set: {upper_bound_train:.4f}")

    # 运行集成逻辑
    # 注意：ensembler 函数内部会训练一个 LogisticRegression
    # 输入: feats_train (Val Logits), feats_test (Test Logits), labels_train (Val Labels), labels_test (Test Labels)
    res = ensembler(feats_train, feats_test, labels_train, labels_test)

    print("\n" + "#" * 30)
    print("FINAL RESULTS (TEST SET):")
    print(f"Ensemble Accuracy: {res:.4f}")
    print("#" * 30)

    # 验证集上的集成效果 (自测)
    # 交换 train/test 位置即可
    res_val = ensembler(feats_test, feats_train, labels_test, labels_train)
    print(f"VALIDATION SET Ensemble Accuracy: {res_val:.4f}")


if __name__ == "__main__":
    # Set seed
    seed_val = 42
    random.seed(seed_val)
    np.random.seed(seed_val)
    torch.manual_seed(seed_val)
    torch.cuda.manual_seed_all(seed_val)

    main(sys.argv[1:])