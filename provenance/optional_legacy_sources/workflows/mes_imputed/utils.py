# utils.py
import os

def get_imputes_scool_paths(refined_data_dir, imputed_scool_name):
    """
    生成增强后的scool文件的训练、验证和测试集路径。
    
    Args:
        refined_data_dir (str): 存储增强后文件的目录。
        imputed_scool_name (str): 增强后文件的基础名称。

    Returns:
        tuple: (训练集路径, 验证集路径, 测试集路径)
    """
    base_path = os.path.join(refined_data_dir, imputed_scool_name)
    train_path = f"{base_path}_train.scool"
    val_path = f"{base_path}_val.scool"
    test_path = f"{base_path}_test.scool"
    return train_path, val_path, test_path

def get_loop_calling_dataset_paths(graph_dir, loop_calling_dataset_name):
    """
    生成用于环路调用的图数据集的训练、验证和测试集路径。
    
    Args:
        graph_dir (str): 存储图数据对象的目录。
        loop_calling_dataset_name (str): 图数据集的基础名称。

    Returns:
        tuple: (训练集路径, 验证集路径, 测试集路径)
    """
    base_path = os.path.join(graph_dir, loop_calling_dataset_name)
    train_path = f"{base_path}_train"
    val_path = f"{base_path}_val"
    test_path = f"{base_path}_test"
    return train_path, val_path, test_path