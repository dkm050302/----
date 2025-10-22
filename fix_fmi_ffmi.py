import pandas as pd
import numpy as np

def fix_fmi_ffmi():
    """修正FMI和FFMI计算，确保它们除以身高的平方"""
    print("正在修正FMI和FFMI计算...")
    
    # 读取数据
    df = pd.read_csv('data(BCHI).csv')
    print(f"原始数据形状: {df.shape}")
    
    # 显示修正前的FMI和FFMI
    print("\n修正前的FMI和FFMI样本:")
    print(df[['Weight (kg)', 'Height (m)', 'Fat_Percentage', 'FMI', 'FFMI']].head())
    
    # 计算正确的FMI和FFMI
    # FMI = 脂肪体重 / 身高²
    # FFMI = 非脂肪体重 / 身高²
    
    # 计算脂肪体重和非脂肪体重
    fat_mass = df['Weight (kg)'] * df['Fat_Percentage'] / 100
    fat_free_mass = df['Weight (kg)'] - fat_mass
    
    # 计算正确的FMI和FFMI
    df['FMI_corrected'] = fat_mass / (df['Height (m)'] ** 2)
    df['FFMI_corrected'] = fat_free_mass / (df['Height (m)'] ** 2)
    
    # 显示修正后的FMI和FFMI
    print("\n修正后的FMI和FFMI样本:")
    print(df[['Weight (kg)', 'Height (m)', 'Fat_Percentage', 'FMI_corrected', 'FFMI_corrected']].head())
    
    # 计算差异
    fmi_diff = df['FMI'] - df['FMI_corrected']
    ffmi_diff = df['FFMI'] - df['FFMI_corrected']
    
    print(f"\nFMI差异统计:")
    print(f"平均差异: {fmi_diff.mean():.4f}")
    print(f"最大差异: {fmi_diff.max():.4f}")
    print(f"最小差异: {fmi_diff.min():.4f}")
    
    print(f"\nFFMI差异统计:")
    print(f"平均差异: {ffmi_diff.mean():.4f}")
    print(f"最大差异: {ffmi_diff.max():.4f}")
    print(f"最小差异: {ffmi_diff.min():.4f}")
    
    # 替换原有的FMI和FFMI列
    df['FMI'] = df['FMI_corrected']
    df['FFMI'] = df['FFMI_corrected']
    
    # 删除临时列
    df = df.drop(['FMI_corrected', 'FFMI_corrected'], axis=1)
    
    # 保存修正后的数据
    df.to_csv('data(BCHI)_corrected.csv', index=False)
    print(f"\n修正后的数据已保存为 'data(BCHI)_corrected.csv'")
    
    # 显示修正后的数据样本
    print("\n修正后的数据样本:")
    print(df[['Weight (kg)', 'Height (m)', 'Fat_Percentage', 'FMI', 'FFMI']].head())
    
    return df

def verify_calculation():
    """验证FMI和FFMI计算是否正确"""
    print("\n=== 验证FMI和FFMI计算 ===")
    
    # 读取修正后的数据
    df = pd.read_csv('data(BCHI)_corrected.csv')
    
    # 手动计算第一行的FMI和FFMI
    first_row = df.iloc[0]
    weight = first_row['Weight (kg)']
    height = first_row['Height (m)']
    fat_percentage = first_row['Fat_Percentage']
    
    # 计算脂肪体重和非脂肪体重
    fat_mass = weight * fat_percentage / 100
    fat_free_mass = weight - fat_mass
    
    # 计算FMI和FFMI
    fmi_manual = fat_mass / (height ** 2)
    ffmi_manual = fat_free_mass / (height ** 2)
    
    print(f"第一行数据验证:")
    print(f"体重: {weight} kg")
    print(f"身高: {height} m")
    print(f"体脂率: {fat_percentage}%")
    print(f"脂肪体重: {fat_mass:.4f} kg")
    print(f"非脂肪体重: {fat_free_mass:.4f} kg")
    print(f"手动计算FMI: {fmi_manual:.4f}")
    print(f"数据中FMI: {first_row['FMI']:.4f}")
    print(f"手动计算FFMI: {ffmi_manual:.4f}")
    print(f"数据中FFMI: {first_row['FFMI']:.4f}")
    
    # 检查是否匹配
    fmi_match = abs(fmi_manual - first_row['FMI']) < 0.0001
    ffmi_match = abs(ffmi_manual - first_row['FFMI']) < 0.0001
    
    print(f"\nFMI计算正确: {fmi_match}")
    print(f"FFMI计算正确: {ffmi_match}")

if __name__ == "__main__":
    # 修正FMI和FFMI
    corrected_df = fix_fmi_ffmi()
    
    # 验证计算
    verify_calculation()
    
    print("\n=== 修正完成 ===")
    print("现在可以使用修正后的数据文件 'data(BCHI)_corrected.csv'")
