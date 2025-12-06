import torch
import sys
import transformers
import os

# ==========================================
# 核心黑魔法：映射旧版路径到新版路径
# ==========================================
print("正在应用路径补丁...")

try:
    # 1. 映射 Roberta 相关模块
    # 旧版: transformers.modeling_roberta -> 新版: transformers.models.roberta.modeling_roberta
    sys.modules['transformers.modeling_roberta'] = transformers.models.roberta.modeling_roberta
    sys.modules['transformers.configuration_roberta'] = transformers.models.roberta.configuration_roberta

    # 2. 映射 Bert 相关模块 (这是你报错的原因)
    # 旧版 RoBERTa 的 Config 可能继承自 BertConfig，或者引用了 Bert 的某些组件
    sys.modules['transformers.modeling_bert'] = transformers.models.bert.modeling_bert
    sys.modules['transformers.configuration_bert'] = transformers.models.bert.configuration_bert

    # 3. 映射工具类 (以防万一)
    if hasattr(transformers, 'file_utils'):
        sys.modules['transformers.file_utils'] = transformers.utils

    print("路径补丁应用成功！")

except AttributeError as e:
    print(f"Error: 无法自动映射 transformers 路径。请确认你安装的是 transformers 4.x 版本。\n详细错误: {e}")
    exit(1)


# ==========================================
# 转换逻辑
# ==========================================

def convert_ckpt(old_path, new_path):
    if not os.path.exists(old_path):
        print(f"文件不存在: {old_path}")
        return

    print(f"正在转换: {old_path} ...")
    try:
        # 1. 尝试在 CPU 上加载旧对象
        # map_location='cpu' 避免 GPU 显存不足
        # encoding='utf-8' 有时能解决一些 pickle 编码问题
        model_obj = torch.load(old_path, map_location='cpu')

        # 2. 提取参数字典 (state_dict)
        final_state_dict = None

        if isinstance(model_obj, dict):
            # 情况 A: 它本身就是一个字典 (可能是 state_dict，也可能是包含 'model', 'optimizer' 的字典)
            if 'state_dict' in model_obj:
                final_state_dict = model_obj['state_dict']
            elif 'model' in model_obj:
                final_state_dict = model_obj['model']
            else:
                # 假设它直接就是 state_dict
                final_state_dict = model_obj
        elif hasattr(model_obj, 'state_dict'):
            # 情况 B: 它是一个模型对象 (Model Object)
            final_state_dict = model_obj.state_dict()
        else:
            print(f"无法识别的对象类型: {type(model_obj)}")
            return

        # 3. 保存为纯参数文件
        if final_state_dict is not None:
            torch.save(final_state_dict, new_path)
            print(f"成功! 已保存清洗后的权重到: {new_path}")
            print("-" * 30)
        else:
            print("未能提取出 state_dict。")

    except Exception as e:
        print(f"转换失败 {old_path}")
        print(f"错误详情: {e}")
        # 再次提示用户
        if "No module named" in str(e):
            print("\n提示：仍然缺少模块。请查看错误信息中缺失的模块名，并添加到 sys.modules 映射中。")


if __name__ == "__main__":
    # 转换主预训练权重
    convert_ckpt("checkpoints/pretrainings_e4.pth", "checkpoints/pretrainings_e4_state_dict.pth")

    # 如果你还有其他旧权重需要转换，可以取消下面的注释
    # convert_ckpt("checkpoints/tf_roberta_IR_e1.pth", "checkpoints/tf_roberta_IR_e1_state_dict.pth")