import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

def calculate_comprehensive_score(df):
    """计算综合评分"""
    # 计算BMI
    bmi = df['Weight (kg)'] / (df['Height (m)'] ** 2)
    
    # 计算FMI和FFMI
    fmi = df['FMI']
    ffmi = df['FFMI']
    
    # 计算综合评分
    score = (30 - 0.8 * fmi - 0.05 * (bmi - 23) ** 2 + 
             0.6 * ffmi + 0.5 * (df['Max_BPM'] - df['Avg_BPM']) + 
             0.5 * (100 - df['Resting_BPM']))
    
    return score

def train_model(df):
    """训练模型"""
    print("正在训练模型...")
    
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
    
    # 分割数据
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # 训练模型
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train, y_train)
    
    # 评估模型
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"模型训练完成! MSE: {mse:.4f}, R2: {r2:.4f}")
    
    return model, le_gender, le_workout

def predict_score(model, le_gender, le_workout, age, gender, weight, height, 
                 max_bpm, avg_bpm, resting_bpm, session_duration, workout_type, workout_frequency):
    """预测综合评分"""
    # 编码分类变量
    gender_encoded = le_gender.transform([gender])[0]
    workout_type_encoded = le_workout.transform([workout_type])[0]
    
    # 准备特征
    features = np.array([[
        age, gender_encoded, weight, height,
        max_bpm, avg_bpm, resting_bpm,
        session_duration, workout_type_encoded, workout_frequency
    ]])
    
    # 预测
    score = model.predict(features)[0]
    return score

def optimize_workout_params(model, le_gender, le_workout, user_params):
    """优化训练参数"""
    print("开始优化训练参数...")
    
    best_score = -float('inf')
    best_params = None
    
    # 网格搜索
    frequencies = np.arange(1, 7.1, 0.2)
    durations = np.arange(0.5, 3.1, 0.1)
    
    total = len(frequencies) * len(durations)
    current = 0
    
    for freq in frequencies:
        for duration in durations:
            current += 1
            if current % 50 == 0:
                print(f"进度: {current}/{total}")
            
            try:
                score = predict_score(
                    model, le_gender, le_workout,
                    user_params['age'], user_params['gender'], user_params['weight'],
                    user_params['height'], user_params['max_bpm'], user_params['avg_bpm'],
                    user_params['resting_bpm'], duration, user_params['workout_type'], freq
                )
                
                if score > best_score:
                    best_score = score
                    best_params = (freq, duration)
                    
            except:
                continue
    
    return best_params, best_score

def main():
    """主函数"""
    print("=== 训练参数优化系统 ===")
    
    # 加载数据
    print("加载数据...")
    df = pd.read_csv('data(BCHI).csv')
    print(f"数据形状: {df.shape}")
    
    # 计算综合评分
    df['综合评分'] = calculate_comprehensive_score(df)
    
    # 训练模型
    model, le_gender, le_workout = train_model(df)
    
    # 示例用户参数
    user_params = {
        'age': 30,
        'gender': 'Male',
        'weight': 70,
        'height': 1.75,
        'max_bpm': 190,
        'avg_bpm': 150,
        'resting_bpm': 60,
        'workout_type': 'HIIT'
    }
    
    print(f"\n用户参数: {user_params}")
    
    # 优化参数
    best_params, best_score = optimize_workout_params(model, le_gender, le_workout, user_params)
    
    # 输出结果
    print(f"\n=== 优化结果 ===")
    print(f"最佳训练频率: {best_params[0]:.2f} 天/周")
    print(f"最佳训练时长: {best_params[1]:.2f} 小时")
    print(f"预测综合评分: {best_score:.4f}")
    
    # 验证结果
    predicted_score = predict_score(
        model, le_gender, le_workout,
        user_params['age'], user_params['gender'], user_params['weight'],
        user_params['height'], user_params['max_bpm'], user_params['avg_bpm'],
        user_params['resting_bpm'], best_params[1], user_params['workout_type'],
        best_params[0]
    )
    print(f"验证评分: {predicted_score:.4f}")
    
    # 提供建议
    print(f"\n=== 训练建议 ===")
    if best_params[0] >= 5:
        print("建议进行高强度训练，每周训练5-7天")
    elif best_params[0] >= 3:
        print("建议进行中等强度训练，每周训练3-4天")
    else:
        print("建议进行低强度训练，每周训练1-2天")
        
    if best_params[1] >= 2:
        print("建议每次训练2-3小时")
    elif best_params[1] >= 1:
        print("建议每次训练1-2小时")
    else:
        print("建议每次训练30分钟-1小时")
        
    print(f"推荐训练类型: {user_params['workout_type']}")

if __name__ == "__main__":
    main()
