import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

class WorkoutOptimizer:
    def __init__(self, csv_file):
        """
        初始化训练优化器
        
        Args:
            csv_file: CSV数据文件路径
        """
        self.csv_file = csv_file
        self.model = None
        self.label_encoders = {}
        self.feature_columns = None
        self.target_column = 'BCHI'  # 综合评分列
        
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
        """
        计算综合评分
        综合评分 = 30 - 0.8*FMI - 0.05*(BMI-23)² + 0.6*FFMI + 0.5*(Max_BPM - Avg_BPM) + 0.5*(100 - Resting_BPM)
        """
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
        
        # 分割训练和测试数据 (75%训练集, 25%测试集)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=42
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
        y_pred_test = self.model.predict(X_test)
        y_pred_train = self.model.predict(X_train)
        
        # 测试集性能
        mse_test = mean_squared_error(y_test, y_pred_test)
        r2_test = r2_score(y_test, y_pred_test)
        
        # 训练集性能
        mse_train = mean_squared_error(y_train, y_pred_train)
        r2_train = r2_score(y_train, y_pred_train)
        
        print(f"模型训练完成!")
        print(f"=== 拟合度分析 ===")
        print(f"训练集 - 均方误差 (MSE): {mse_train:.4f}")
        print(f"训练集 - 决定系数 (R2): {r2_train:.4f}")
        print(f"测试集 - 均方误差 (MSE): {mse_test:.4f}")
        print(f"测试集 - 决定系数 (R2): {r2_test:.4f}")
        
        # 过拟合检查
        r2_diff = r2_train - r2_test
        if r2_diff > 0.1:
            print(f"警告: 可能存在过拟合 (R2差异: {r2_diff:.4f})")
        elif r2_diff < -0.05:
            print(f"警告: 可能存在欠拟合 (R2差异: {r2_diff:.4f})")
        else:
            print(f"模型拟合良好 (R2差异: {r2_diff:.4f})")
        
        return self.model
    
    def predict_score(self, age, gender, weight, height, max_bpm, avg_bpm, resting_bpm, 
                     session_duration, workout_type, workout_frequency):
        """
        预测综合评分
        
        Args:
            age: 年龄
            gender: 性别 ('Male' 或 'Female')
            weight: 体重 (kg)
            height: 身高 (m)
            max_bpm: 最大心率
            avg_bpm: 平均心率
            resting_bpm: 静息心率
            session_duration: 训练时长 (小时)
            workout_type: 训练类型
            workout_frequency: 训练频率 (天/周)
        """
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

class GeneticAlgorithmOptimizer:
    def __init__(self, workout_optimizer, constraints=None):
        """
        遗传算法优化器
        
        Args:
            workout_optimizer: 训练好的WorkoutOptimizer实例
            constraints: 约束条件字典
        """
        self.workout_optimizer = workout_optimizer
        self.constraints = constraints or {
            'workout_frequency': (1, 7),  # 训练频率范围
            'session_duration': (0.5, 3.0),  # 训练时长范围
            'bmi_range': (18.5, 24.9),  # BMI范围
            'fat_percentage': (0, 28)  # 体脂率范围
        }
        
    def create_individual(self):
        """创建个体（解）"""
        # 随机生成训练频率和时长
        workout_frequency = np.random.uniform(
            self.constraints['workout_frequency'][0],
            self.constraints['workout_frequency'][1]
        )
        session_duration = np.random.uniform(
            self.constraints['session_duration'][0],
            self.constraints['session_duration'][1]
        )
        
        return [workout_frequency, session_duration]
    
    def fitness_function(self, individual, user_params):
        """适应度函数"""
        try:
            workout_frequency, session_duration = individual
            
            # 提取用户参数
            age = user_params['age']
            gender = user_params['gender']
            weight = user_params['weight']
            height = user_params['height']
            max_bpm = user_params['max_bpm']
            avg_bpm = user_params['avg_bpm']
            resting_bpm = user_params['resting_bpm']
            workout_type = user_params['workout_type']
            
            # 预测综合评分
            score = self.workout_optimizer.predict_score(
                age, gender, weight, height, max_bpm, avg_bpm, resting_bpm,
                session_duration, workout_type, workout_frequency
            )
            
            return score
        except:
            return -1000  # 惩罚无效解
    
    def optimize(self, user_params, population_size=50, generations=100, 
                mutation_rate=0.1, crossover_rate=0.8):
        """
        运行遗传算法优化
        
        Args:
            user_params: 用户参数字典
            population_size: 种群大小
            generations: 进化代数
            mutation_rate: 变异率
            crossover_rate: 交叉率
        """
        print("开始遗传算法优化...")
        
        # 初始化种群
        population = [self.create_individual() for _ in range(population_size)]
        
        best_solution = None
        best_fitness = -float('inf')
        fitness_history = []
        
        for generation in range(generations):
            # 计算适应度
            fitness_scores = [self.fitness_function(ind, user_params) for ind in population]
            
            # 记录最佳解
            max_fitness = max(fitness_scores)
            if max_fitness > best_fitness:
                best_fitness = max_fitness
                best_solution = population[fitness_scores.index(max_fitness)]
            
            fitness_history.append(max_fitness)
            
            if generation % 20 == 0:
                print(f"第 {generation} 代: 最佳适应度 = {max_fitness:.4f}")
            
            # 选择、交叉、变异
            new_population = []
            
            # 精英保留
            elite_size = max(1, population_size // 10)
            elite_indices = np.argsort(fitness_scores)[-elite_size:]
            for idx in elite_indices:
                new_population.append(population[idx].copy())
            
            # 生成新个体
            while len(new_population) < population_size:
                # 选择父代（轮盘赌选择）
                parent1 = self.tournament_selection(population, fitness_scores)
                parent2 = self.tournament_selection(population, fitness_scores)
                
                # 交叉
                if np.random.random() < crossover_rate:
                    child1, child2 = self.crossover(parent1, parent2)
                else:
                    child1, child2 = parent1.copy(), parent2.copy()
                
                # 变异
                if np.random.random() < mutation_rate:
                    child1 = self.mutate(child1)
                if np.random.random() < mutation_rate:
                    child2 = self.mutate(child2)
                
                new_population.extend([child1, child2])
            
            population = new_population[:population_size]
        
        print(f"优化完成! 最佳综合评分: {best_fitness:.4f}")
        return best_solution, best_fitness, fitness_history
    
    def tournament_selection(self, population, fitness_scores, tournament_size=3):
        """锦标赛选择"""
        tournament_indices = np.random.choice(len(population), tournament_size, replace=False)
        tournament_fitness = [fitness_scores[i] for i in tournament_indices]
        winner_idx = tournament_indices[np.argmax(tournament_fitness)]
        return population[winner_idx]
    
    def crossover(self, parent1, parent2):
        """交叉操作"""
        child1 = parent1.copy()
        child2 = parent2.copy()
        
        # 单点交叉
        crossover_point = np.random.randint(1, len(parent1))
        child1[crossover_point:], child2[crossover_point:] = \
            child2[crossover_point:], parent1[crossover_point:]
        
        return child1, child2
    
    def mutate(self, individual):
        """变异操作"""
        mutated = individual.copy()
        
        # 对每个基因进行变异
        for i in range(len(mutated)):
            if i == 0:  # 训练频率
                mutated[i] += np.random.normal(0, 0.5)
                mutated[i] = np.clip(mutated[i], 
                                  self.constraints['workout_frequency'][0],
                                  self.constraints['workout_frequency'][1])
            elif i == 1:  # 训练时长
                mutated[i] += np.random.normal(0, 0.1)
                mutated[i] = np.clip(mutated[i],
                                  self.constraints['session_duration'][0],
                                  self.constraints['session_duration'][1])
        
        return mutated

def main():
    """主函数"""
    print("=== 训练参数优化系统 ===")
    
    # 初始化优化器
    optimizer = WorkoutOptimizer('data(BCHI)_corrected.csv')
    
    # 加载和预处理数据
    df = optimizer.load_and_preprocess_data()
    
    # 训练模型
    model = optimizer.train_model()
    
    # 创建遗传算法优化器
    ga_optimizer = GeneticAlgorithmOptimizer(optimizer)
    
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
    
    # 运行优化
    best_solution, best_fitness, fitness_history = ga_optimizer.optimize(
        user_params, 
        population_size=50, 
        generations=100
    )
    
    # 输出结果
    print(f"\n=== 优化结果 ===")
    print(f"最佳训练频率: {best_solution[0]:.2f} 天/周")
    print(f"最佳训练时长: {best_solution[1]:.2f} 小时")
    print(f"预测综合评分: {best_fitness:.4f}")
    
    # 验证结果
    predicted_score = optimizer.predict_score(
        user_params['age'], user_params['gender'], user_params['weight'],
        user_params['height'], user_params['max_bpm'], user_params['avg_bpm'],
        user_params['resting_bpm'], best_solution[1], user_params['workout_type'],
        best_solution[0]
    )
    print(f"验证评分: {predicted_score:.4f}")

if __name__ == "__main__":
    main()
