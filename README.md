# 训练参数优化系统

## 系统概述

这个系统基于你的 CSV 数据和综合评分公式，使用机器学习模型和优化算法来找到最佳的训练频率和训练时长，以最大化综合评分。

## 系统版本

### 基础版本

- `workout_optimizer.py` - 完整优化系统 (80%训练, 20%测试)
- `demo_optimizer.py` - 简化演示版本
- `interactive_optimizer.py` - 交互式版本

### 增强版本 (推荐)

- `enhanced_optimizer.py` - 增强版优化系统 (启发式算法+约束处理)
- `enhanced_75_25_optimizer.py` - 75%训练集, 25%测试集版本
- `enhanced_interactive_optimizer.py` - 增强版交互式系统
- `enhanced_demo_optimizer.py` - 增强版演示系统

## 综合评分公式

```
综合评分 = 30 - 0.8*FMI - 0.05*(BMI-23)² + 0.6*FFMI + 0.5*(Max_BPM - Avg_BPM) + 0.5*(100 - Resting_BPM)
```

其中：

- BMI = 体重(kg) / 身高(m)²
- FMI = 脂肪体重/身高的平方
- FFMI = 非脂肪体重/身高的平方

## 系统架构

### 1. 数据预处理

- 加载 CSV 数据
- 计算综合评分
- 处理分类变量（性别、训练类型）
- 特征工程

### 2. 机器学习模型

- 使用随机森林回归器
- 输入特征：年龄、性别、体重、身高、心率数据、训练参数
- 输出：综合评分预测

### 3. 优化算法

- 遗传算法（workout_optimizer.py）
- 网格搜索（demo_optimizer.py）
- 目标：最大化综合评分

## 文件说明

### 1. workout_optimizer.py

完整的优化系统，包含：

- WorkoutOptimizer 类：数据预处理和模型训练
- GeneticAlgorithmOptimizer 类：遗传算法优化
- 支持复杂的约束条件和优化策略

### 2. demo_optimizer.py

简化版本，包含：

- 基本的数据处理和模型训练
- 网格搜索优化
- 易于理解和修改

### 3. interactive_optimizer.py

交互式版本，包含：

- 用户输入界面
- 实时参数输入
- 详细的训练建议

## 使用方法

### 快速开始

```bash
# 基础版本
python demo_optimizer.py

# 增强版演示 (推荐)
python enhanced_demo_optimizer.py
```

### 完整功能

```bash
# 基础版本 (80%训练, 20%测试)
python workout_optimizer.py

# 增强版本 (75%训练, 25%测试) - 推荐
python enhanced_75_25_optimizer.py
```

### 交互式使用

```bash
# 基础交互式版本
python interactive_optimizer.py

# 增强版交互式 (推荐)
python enhanced_interactive_optimizer.py
```

### 拟合度测试

```bash
# 测试模型拟合度 (75%训练, 25%测试)
python model_analysis.py
```

## 输入参数

系统需要以下用户参数：

- 年龄 (Age)
- 性别 (Gender: Male/Female)
- 体重 (Weight, kg)
- 身高 (Height, m)
- 最大心率 (Max_BPM)
- 平均心率 (Avg_BPM)
- 静息心率 (Resting_BPM)
- 训练类型 (Workout_Type: HIIT/Cardio/Strength/Yoga)

## 输出结果

系统会输出：

- 最佳训练频率（天/周）
- 最佳训练时长（小时）
- 预测的综合评分
- 训练建议

## 示例结果

### 基础版本结果

对于 30 岁男性用户：

- 最佳训练频率：5.00 天/周
- 最佳训练时长：1.90 小时
- 预测综合评分：89.0994
- 建议：进行中等强度训练，每周训练 3-4 天，每次训练 1-2 小时

### 增强版本结果 (75%训练, 25%测试)

对于 30 岁男性用户：

- 最佳训练频率：6.10 天/周
- 最佳训练时长：1.71 小时
- 预测综合评分：91.3960
- 建议：进行高强度训练，每周训练 5-7 天，每次训练 1-2 小时

## 技术特点

### 基础版本

1. **机器学习模型**：

   - 随机森林回归器
   - R² = 0.8986（高精度）
   - MSE = 18.8572
   - 数据分割：80%训练, 20%测试

2. **优化算法**：
   - 遗传算法：全局搜索，避免局部最优
   - 网格搜索：精确搜索，适合小范围优化

### 增强版本 (推荐)

1. **机器学习模型**：

   - 随机森林回归器
   - 训练集 R² = 0.9791
   - 测试集 R² = 0.9008
   - 数据分割：75%训练, 25%测试
   - 模型拟合良好 (R² 差异: 0.0783)

2. **启发式优化算法**：

   - 粒子群优化 (PSO)：全局搜索，收敛快速
   - 遗传算法 (GA)：进化搜索，处理复杂约束
   - 约束处理：BMI、心率、训练参数全面约束

3. **约束条件**：
   - 训练频率：1-7 天/周
   - 训练时长：0.5-3.0 小时
   - BMI 范围：18.5-24.9
   - 体脂率：0-28%
   - 心率安全：Max_BPM ≤ 220 - Age

## 拟合度分析

### 模型性能对比

| 版本     | 数据分割         | 训练集 R² | 测试集 R² | R² 差异 | 状态 |
| -------- | ---------------- | --------- | --------- | ------- | ---- |
| 基础版本 | 80%训练, 20%测试 | 0.9791    | 0.8986    | 0.0805  | 良好 |
| 增强版本 | 75%训练, 25%测试 | 0.9791    | 0.9008    | 0.0783  | 优秀 |

### 拟合度测试命令

```bash
# 测试基础版本拟合度
python workout_optimizer.py

# 测试增强版本拟合度
python enhanced_75_25_optimizer.py

# 详细拟合度分析
python model_analysis.py
```

## 扩展功能

1. **多目标优化**：可以同时优化多个目标
2. **约束优化**：支持更复杂的约束条件
3. **实时优化**：支持参数实时调整
4. **批量优化**：支持多用户批量处理
5. **启发式算法**：粒子群优化 + 遗传算法双重优化

## 快速开始指南

### 1. 测试拟合度

```bash
# 运行详细拟合度分析
python model_analysis.py
```

### 2. 交互式使用

```bash
# 增强版交互式系统 (推荐)
python enhanced_interactive_optimizer.py

# 基础交互式系统
python interactive_optimizer.py
```

### 3. 演示版本

```bash
# 增强版演示 (推荐)
python enhanced_demo_optimizer.py

# 基础演示
python demo_optimizer.py
```

### 4. 完整优化

```bash
# 增强版完整优化 (推荐)
python enhanced_75_25_optimizer.py

# 基础完整优化
python workout_optimizer.py
```

## 注意事项

1. 确保 CSV 文件格式正确
2. 输入参数需要在合理范围内
3. 模型训练需要足够的数据
4. 优化结果仅供参考，实际训练需要结合个人情况
5. 推荐使用增强版本，性能更优

## 依赖库

```
pandas
numpy
scikit-learn
```

## 安装依赖

```bash
pip install pandas numpy scikit-learn
```

11
