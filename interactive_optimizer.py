import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

class InteractiveWorkoutOptimizer:
    def __init__(self, csv_file):
        """交互式训练优化器"""
        self.csv_file = csv_file
        self.model = None
        self.label_encoders = {}
        self.feature_columns = None
        self.df = None
        
    def load_and_preprocess_data(self):
        """加载和预处理数据"""
        print("正在加载和预处理数据...")
        
        # 读取数据
        self.df = pd.read_csv(self.csv_file)
        print(f"数据形状: {self.df.shape}")
        
        # 计算综合评分
        self.df['综合评分'] = self.calculate_comprehensive_score(self.df)
        
        # 选择特征列
        self.feature_columns = [
            'Age', 'Gender', 'Weight (kg)', 'Height (m)', 
            'Max_BPM', 'Avg_BPM', 'Resting_BPM', 
            'Session_Duration (hours)', 'Workout_Type', 
            'Workout_Frequency (days/week)'
        ]
        
        # 处理分类变量
        le_gender = LabelEncoder()
        le_workout = LabelEncoder()
        
        self.df['Gender_encoded'] = le_gender.fit_transform(self.df['Gender'])
        self.df['Workout_Type_encoded'] = le_workout.fit_transform(self.df['Workout_Type'])
        
        self.label_encoders['Gender'] = le_gender
        self.label_encoders['Workout_Type'] = le_workout
        
        # 更新特征列
        self.feature_columns = [
            'Age', 'Gender_encoded', 'Weight (kg)', 'Height (m)', 
            'Max_BPM', 'Avg_BPM', 'Resting_BPM', 
            'Session_Duration (hours)', 'Workout_Type_encoded', 
            'Workout_Frequency (days/week)'
        ]
        
        print("数据预处理完成!")
        return self.df
    
    def calculate_comprehensive_score(self, df):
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
    
    def train_model(self):
        """训练机器学习模型"""
        print("正在训练机器学习模型...")
        
        # 准备训练数据
        X = self.df[self.feature_columns]
        y = self.df['综合评分']
        
        # 分割训练和测试数据
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # 训练随机森林模型
        self.model = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        )
        
        self.model.fit(X_train, y_train)
        
        # 评估模型
        y_pred = self.model.predict(X_test)
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        print(f"模型训练完成!")
        print(f"均方误差 (MSE): {mse:.4f}")
        print(f"决定系数 (R2): {r2:.4f}")
        
        return self.model
    
    def predict_score(self, age, gender, weight, height, max_bpm, avg_bpm, resting_bpm, 
                     session_duration, workout_type, workout_frequency):
        """预测综合评分"""
        if self.model is None:
            raise ValueError("模型尚未训练，请先调用 train_model()")
        
        # 编码分类变量
        gender_encoded = self.label_encoders['Gender'].transform([gender])[0]
        workout_type_encoded = self.label_encoders['Workout_Type'].transform([workout_type])[0]
        
        # 准备输入特征
        features = np.array([[
            age, gender_encoded, weight, height,
            max_bpm, avg_bpm, resting_bpm,
            session_duration, workout_type_encoded, workout_frequency
        ]])
        
        # 预测评分
        score = self.model.predict(features)[0]
        return score

class SimpleOptimizer:
    def __init__(self, workout_optimizer):
        """简化的优化器"""
        self.workout_optimizer = workout_optimizer
        
    def grid_search_optimize(self, user_params, workout_frequency_range=(1, 7), 
                           session_duration_range=(0.5, 3.0), step_size=0.1):
        """网格搜索优化"""
        print("开始网格搜索优化...")
        
        best_score = -float('inf')
        best_params = None
        
        # 生成所有可能的参数组合
        frequencies = np.arange(workout_frequency_range[0], workout_frequency_range[1] + step_size, step_size)
        durations = np.arange(session_duration_range[0], session_duration_range[1] + step_size, step_size)
        
        total_combinations = len(frequencies) * len(durations)
        current = 0
        
        for freq in frequencies:
            for duration in durations:
                current += 1
                if current % 50 == 0:
                    print(f"进度: {current}/{total_combinations}")
                
                try:
                    score = self.workout_optimizer.predict_score(
                        user_params['age'], user_params['gender'], user_params['weight'],
                        user_params['height'], user_params['max_bpm'], user_params['avg_bpm'],
                        user_params['resting_bpm'], duration, user_params['workout_type'], freq
                    )
                    
                    if score > best_score:
                        best_score = score
                        best_params = (freq, duration)
                        
                except Exception as e:
                    continue
        
        print(f"优化完成! 最佳综合评分: {best_score:.4f}")
        return best_params, best_score

def get_user_input():
    """获取用户输入"""
    print("=== 训练参数优化系统 ===")
    print("请输入您的个人信息:")
    
    # 基本信息
    age = int(input("年龄: "))
    gender = input("性别 (Male/Female): ").strip()
    weight = float(input("体重 (kg): "))
    height = float(input("身高 (m): "))
    
    # 心率信息
    max_bpm = int(input("最大心率: "))
    avg_bpm = int(input("平均心率: "))
    resting_bpm = int(input("静息心率: "))
    
    # 训练类型
    print("\n可选的训练类型:")
    print("1. HIIT")
    print("2. Cardio") 
    print("3. Strength")
    print("4. Yoga")
    
    workout_choice = input("请选择训练类型 (1-4): ").strip()
    workout_types = {1: 'HIIT', 2: 'Cardio', 3: 'Strength', 4: 'Yoga'}
    workout_type = workout_types.get(int(workout_choice), 'HIIT')
    
    return {
        'age': age,
        'gender': gender,
        'weight': weight,
        'height': height,
        'max_bpm': max_bpm,
        'avg_bpm': avg_bpm,
        'resting_bpm': resting_bpm,
        'workout_type': workout_type
    }

def main():
    """主函数"""
    try:
        # 初始化优化器
        optimizer = InteractiveWorkoutOptimizer('data(BCHI)_corrected.csv')
        
        # 加载和预处理数据
        df = optimizer.load_and_preprocess_data()
        
        # 训练模型
        model = optimizer.train_model()
        
        # 创建简化优化器
        simple_optimizer = SimpleOptimizer(optimizer)
        
        # 获取用户输入
        user_params = get_user_input()
        
        print(f"\n您的参数: {user_params}")
        
        # 运行优化
        best_params, best_score = simple_optimizer.grid_search_optimize(
            user_params,
            workout_frequency_range=(1, 7),
            session_duration_range=(0.5, 3.0),
            step_size=0.2
        )
        
        # 输出结果
        print(f"\n=== 优化结果 ===")
        print(f"最佳训练频率: {best_params[0]:.2f} 天/周")
        print(f"最佳训练时长: {best_params[1]:.2f} 小时")
        print(f"预测综合评分: {best_score:.4f}")
        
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
            
        print(f"\n推荐训练类型: {user_params['workout_type']}")
        
    except Exception as e:
        print(f"发生错误: {e}")
        print("请检查输入数据是否正确")

if __name__ == "__main__":
    main()
