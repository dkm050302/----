import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

def analyze_model_performance():
    """分析模型性能指标"""
    print("=== 模型性能指标分析 ===\n")
    
    # 加载数据
    df = pd.read_csv('data(BCHI)_corrected.csv')
    print(f"数据形状: {df.shape}")
    
    # 计算综合评分
    df['综合评分'] = calculate_comprehensive_score(df)
    
    # 处理分类变量
    le_gender = LabelEncoder()
    le_workout = LabelEncoder()
    df['Gender_encoded'] = le_gender.fit_transform(df['Gender'])
    df['Workout_Type_encoded'] = le_workout.fit_transform(df['Workout_Type'])
    
    # 特征列
    feature_columns = [
        'Age', 'Gender_encoded', 'Weight (kg)', 'Height (m)', 
        'Max_BPM', 'Avg_BPM', 'Resting_BPM', 
        'Session_Duration (hours)', 'Workout_Type_encoded', 
        'Workout_Frequency (days/week)'
    ]
    
    # 准备数据
    X = df[feature_columns]
    y = df['综合评分']
    
    # 分割数据 (75%训练集, 25%测试集)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )
    
    # 训练模型
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    
    # 预测
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    # 计算各种指标
    print("=== 详细性能指标 ===")
    
    # 训练集指标
    mse_train = mean_squared_error(y_train, y_pred_train)
    r2_train = r2_score(y_train, y_pred_train)
    mae_train = mean_absolute_error(y_train, y_pred_train)
    rmse_train = np.sqrt(mse_train)
    
    # 测试集指标
    mse_test = mean_squared_error(y_test, y_pred_test)
    r2_test = r2_score(y_test, y_pred_test)
    mae_test = mean_absolute_error(y_test, y_pred_test)
    rmse_test = np.sqrt(mse_test)
    
    print(f"训练集指标:")
    print(f"  MSE:  {mse_train:.4f}")
    print(f"  RMSE: {rmse_train:.4f}")
    print(f"  MAE:  {mae_train:.4f}")
    print(f"  R2:   {r2_train:.4f}")
    
    print(f"\n测试集指标:")
    print(f"  MSE:  {mse_test:.4f}")
    print(f"  RMSE: {rmse_test:.4f}")
    print(f"  MAE:  {mae_test:.4f}")
    print(f"  R2:   {r2_test:.4f}")
    
    # 分析差异
    print(f"\n=== 差异分析 ===")
    print(f"MSE差异:  {mse_test - mse_train:.4f} ({((mse_test - mse_train)/mse_train)*100:.1f}%)")
    print(f"RMSE差异: {rmse_test - rmse_train:.4f} ({((rmse_test - rmse_train)/rmse_train)*100:.1f}%)")
    print(f"MAE差异:  {mae_test - mae_train:.4f} ({((mae_test - mae_train)/mae_train)*100:.1f}%)")
    print(f"R2差异:   {r2_train - r2_test:.4f} ({((r2_train - r2_test)/r2_train)*100:.1f}%)")
    
    # 数据分布分析
    print(f"\n=== 数据分布分析 ===")
    print(f"训练集综合评分范围: [{y_train.min():.2f}, {y_train.max():.2f}]")
    print(f"测试集综合评分范围: [{y_test.min():.2f}, {y_test.max():.2f}]")
    print(f"训练集综合评分均值: {y_train.mean():.2f}")
    print(f"测试集综合评分均值: {y_test.mean():.2f}")
    print(f"训练集综合评分标准差: {y_train.std():.2f}")
    print(f"测试集综合评分标准差: {y_test.std():.2f}")
    
    # 解释MSE和R²的关系
    print(f"\n=== MSE vs R2 关系解释 ===")
    print(f"1. MSE是绝对误差，单位是评分值的平方")
    print(f"2. R2是相对性能，表示解释方差的比例")
    print(f"3. MSE差异大不一定意味着模型性能差")
    print(f"4. R2差异小说明模型泛化能力良好")
    
    # 计算相对误差
    relative_error_train = rmse_train / y_train.mean() * 100
    relative_error_test = rmse_test / y_test.mean() * 100
    
    print(f"\n=== 相对误差分析 ===")
    print(f"训练集相对误差: {relative_error_train:.2f}%")
    print(f"测试集相对误差: {relative_error_test:.2f}%")
    print(f"相对误差差异: {relative_error_test - relative_error_train:.2f}%")
    
    return {
        'mse_train': mse_train, 'mse_test': mse_test,
        'r2_train': r2_train, 'r2_test': r2_test,
        'rmse_train': rmse_train, 'rmse_test': rmse_test,
        'mae_train': mae_train, 'mae_test': mae_test
    }

def calculate_comprehensive_score(df):
    """计算综合评分"""
    bmi = df['Weight (kg)'] / (df['Height (m)'] ** 2)
    fmi = df['FMI']
    ffmi = df['FFMI']
    
    score = (30 - 0.8 * fmi - 0.05 * (bmi - 23) ** 2 + 
             0.6 * ffmi + 0.5 * (df['Max_BPM'] - df['Avg_BPM']) + 
             0.5 * (100 - df['Resting_BPM']))
    
    return score

if __name__ == "__main__":
    results = analyze_model_performance()
