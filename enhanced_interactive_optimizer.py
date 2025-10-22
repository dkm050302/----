import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

class EnhancedInteractiveWorkoutOptimizer:
    def __init__(self, csv_file):
        """增强版交互式训练优化器"""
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
        """训练机器学习模型 (75%训练集, 25%测试集)"""
        print("正在训练机器学习模型...")
        
        # 准备训练数据
        X = self.df[self.feature_columns]
        y = self.df['综合评分']
        
        # 分割训练和测试数据 (75%训练集, 25%测试集)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=42
        )
        
        print(f"训练集大小: {X_train.shape[0]} 样本")
        print(f"测试集大小: {X_test.shape[0]} 样本")
        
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
        print(f"=== 拟合度分析 (75%训练, 25%测试) ===")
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

class ConstraintHandler:
    """约束处理器"""
    
    def __init__(self):
        self.constraints = {
            'bmi_range': (18.5, 24.9),
            'fat_percentage': (0, 28),
            'workout_frequency': (1, 7),
            'session_duration': (0.5, 3.0),
            'max_bpm_limit': True  # 启用心率安全约束
        }
    
    def check_bmi_constraint(self, weight, height):
        """检查BMI约束"""
        bmi = weight / (height ** 2)
        return self.constraints['bmi_range'][0] <= bmi <= self.constraints['bmi_range'][1]
    
    def check_heart_rate_constraint(self, age, max_bpm):
        """检查心率安全约束"""
        max_safe_bpm = 220 - age
        return max_bpm <= max_safe_bpm
    
    def check_workout_constraints(self, workout_frequency, session_duration):
        """检查训练约束"""
        freq_ok = self.constraints['workout_frequency'][0] <= workout_frequency <= self.constraints['workout_frequency'][1]
        duration_ok = self.constraints['session_duration'][0] <= session_duration <= self.constraints['session_duration'][1]
        return freq_ok and duration_ok
    
    def is_feasible(self, user_params, workout_frequency, session_duration):
        """检查解是否可行"""
        # 检查BMI约束
        if not self.check_bmi_constraint(user_params['weight'], user_params['height']):
            return False
        
        # 检查心率约束
        if not self.check_heart_rate_constraint(user_params['age'], user_params['max_bpm']):
            return False
        
        # 检查训练约束
        if not self.check_workout_constraints(workout_frequency, session_duration):
            return False
        
        return True

class EnhancedHeuristicOptimizer:
    """增强版启发式优化算法"""
    
    def __init__(self, workout_optimizer):
        self.workout_optimizer = workout_optimizer
        self.constraint_handler = ConstraintHandler()
        
    def particle_swarm_optimization(self, user_params, swarm_size=30, max_iterations=100):
        """粒子群优化算法"""
        print("开始粒子群优化...")
        
        # 初始化粒子群
        particles = []
        for _ in range(swarm_size):
            particle = {
                'position': [np.random.uniform(1, 7), np.random.uniform(0.5, 3.0)],  # [频率, 时长]
                'velocity': [np.random.uniform(-0.5, 0.5), np.random.uniform(-0.1, 0.1)],
                'best_position': None,
                'best_fitness': -float('inf'),
                'fitness': -float('inf')
            }
            particles.append(particle)
        
        # 全局最优
        global_best_position = None
        global_best_fitness = -float('inf')
        
        # PSO参数
        w = 0.9  # 惯性权重
        c1 = 2.0  # 个体学习因子
        c2 = 2.0  # 社会学习因子
        
        for iteration in range(max_iterations):
            for particle in particles:
                # 检查约束
                if not self.constraint_handler.is_feasible(
                    user_params, particle['position'][0], particle['position'][1]
                ):
                    particle['fitness'] = -1000  # 惩罚不可行解
                    continue
                
                # 计算适应度
                try:
                    fitness = self.workout_optimizer.predict_score(
                        user_params['age'], user_params['gender'], user_params['weight'],
                        user_params['height'], user_params['max_bpm'], user_params['avg_bpm'],
                        user_params['resting_bpm'], particle['position'][1], 
                        user_params['workout_type'], particle['position'][0]
                    )
                    particle['fitness'] = fitness
                except:
                    particle['fitness'] = -1000
                    continue
                
                # 更新个体最优
                if particle['fitness'] > particle['best_fitness']:
                    particle['best_fitness'] = particle['fitness']
                    particle['best_position'] = particle['position'].copy()
                
                # 更新全局最优
                if particle['fitness'] > global_best_fitness:
                    global_best_fitness = particle['fitness']
                    global_best_position = particle['position'].copy()
            
            # 更新粒子速度和位置
            for particle in particles:
                # 更新速度
                r1, r2 = np.random.random(2)
                particle['velocity'][0] = (w * particle['velocity'][0] + 
                                         c1 * r1 * (particle['best_position'][0] - particle['position'][0]) +
                                         c2 * r2 * (global_best_position[0] - particle['position'][0]))
                particle['velocity'][1] = (w * particle['velocity'][1] + 
                                         c1 * r1 * (particle['best_position'][1] - particle['position'][1]) +
                                         c2 * r2 * (global_best_position[1] - particle['position'][1]))
                
                # 更新位置
                particle['position'][0] += particle['velocity'][0]
                particle['position'][1] += particle['velocity'][1]
                
                # 边界处理
                particle['position'][0] = np.clip(particle['position'][0], 1, 7)
                particle['position'][1] = np.clip(particle['position'][1], 0.5, 3.0)
            
            if iteration % 20 == 0:
                print(f"第 {iteration} 代: 最佳适应度 = {global_best_fitness:.4f}")
        
        print(f"粒子群优化完成! 最佳综合评分: {global_best_fitness:.4f}")
        return global_best_position, global_best_fitness
    
    def genetic_algorithm(self, user_params, population_size=50, generations=100):
        """遗传算法"""
        print("开始遗传算法优化...")
        
        # 初始化种群
        population = []
        for _ in range(population_size):
            individual = [np.random.uniform(1, 7), np.random.uniform(0.5, 3.0)]
            population.append(individual)
        
        best_solution = None
        best_fitness = -float('inf')
        
        for generation in range(generations):
            # 计算适应度
            fitness_scores = []
            for individual in population:
                if self.constraint_handler.is_feasible(
                    user_params, individual[0], individual[1]
                ):
                    try:
                        fitness = self.workout_optimizer.predict_score(
                            user_params['age'], user_params['gender'], user_params['weight'],
                            user_params['height'], user_params['max_bpm'], user_params['avg_bpm'],
                            user_params['resting_bpm'], individual[1], 
                            user_params['workout_type'], individual[0]
                        )
                        fitness_scores.append(fitness)
                    except:
                        fitness_scores.append(-1000)
                else:
                    fitness_scores.append(-1000)
            
            # 记录最佳解
            max_fitness = max(fitness_scores)
            if max_fitness > best_fitness:
                best_fitness = max_fitness
                best_solution = population[fitness_scores.index(max_fitness)].copy()
            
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
                # 选择父代
                parent1 = self.tournament_selection(population, fitness_scores)
                parent2 = self.tournament_selection(population, fitness_scores)
                
                # 交叉
                child1, child2 = self.crossover(parent1, parent2)
                
                # 变异
                child1 = self.mutate(child1)
                child2 = self.mutate(child2)
                
                new_population.extend([child1, child2])
            
            population = new_population[:population_size]
        
        print(f"遗传算法优化完成! 最佳综合评分: {best_fitness:.4f}")
        return best_solution, best_fitness
    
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
                mutated[i] = np.clip(mutated[i], 1, 7)
            elif i == 1:  # 训练时长
                mutated[i] += np.random.normal(0, 0.1)
                mutated[i] = np.clip(mutated[i], 0.5, 3.0)
        
        return mutated

def get_user_input():
    """获取用户输入"""
    print("=== 增强版训练参数优化系统 ===")
    print("使用启发式优化算法 + 回归模型目标函数 + 约束处理")
    print("数据分割: 75%训练集, 25%测试集")
    print("\n请输入您的个人信息:")
    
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
        optimizer = EnhancedInteractiveWorkoutOptimizer('data(BCHI)_corrected.csv')
        
        # 加载和预处理数据
        df = optimizer.load_and_preprocess_data()
        
        # 训练模型
        model = optimizer.train_model()
        
        # 创建增强版启发式优化器
        heuristic_optimizer = EnhancedHeuristicOptimizer(optimizer)
        
        # 获取用户输入
        user_params = get_user_input()
        
        print(f"\n您的参数: {user_params}")
        
        # 检查约束条件
        constraint_handler = ConstraintHandler()
        print(f"\n=== 约束条件检查 ===")
        bmi_ok = constraint_handler.check_bmi_constraint(user_params['weight'], user_params['height'])
        heart_ok = constraint_handler.check_heart_rate_constraint(user_params['age'], user_params['max_bpm'])
        
        print(f"BMI约束: {bmi_ok}")
        print(f"心率约束: {heart_ok}")
        
        if not bmi_ok:
            print("警告: BMI不在健康范围内 (18.5-24.9)")
        if not heart_ok:
            print("警告: 最大心率超过安全范围 (220-年龄)")
        
        # 选择优化算法
        print(f"\n=== 选择优化算法 ===")
        print("1. 粒子群优化 (PSO)")
        print("2. 遗传算法 (GA)")
        print("3. 两种算法都运行并比较")
        
        algorithm_choice = input("请选择算法 (1-3): ").strip()
        
        if algorithm_choice == "1":
            # 运行粒子群优化
            print(f"\n=== 粒子群优化 ===")
            pso_solution, pso_fitness = heuristic_optimizer.particle_swarm_optimization(
                user_params, swarm_size=30, max_iterations=100
            )
            
            best_solution = pso_solution
            best_fitness = pso_fitness
            best_method = "粒子群优化"
            
        elif algorithm_choice == "2":
            # 运行遗传算法
            print(f"\n=== 遗传算法优化 ===")
            ga_solution, ga_fitness = heuristic_optimizer.genetic_algorithm(
                user_params, population_size=50, generations=100
            )
            
            best_solution = ga_solution
            best_fitness = ga_fitness
            best_method = "遗传算法"
            
        else:
            # 运行两种算法并比较
            print(f"\n=== 粒子群优化 ===")
            pso_solution, pso_fitness = heuristic_optimizer.particle_swarm_optimization(
                user_params, swarm_size=30, max_iterations=100
            )
            
            print(f"\n=== 遗传算法优化 ===")
            ga_solution, ga_fitness = heuristic_optimizer.genetic_algorithm(
                user_params, population_size=50, generations=100
            )
            
            # 比较结果
            print(f"\n=== 优化结果比较 ===")
            print(f"粒子群优化结果:")
            print(f"  最佳训练频率: {pso_solution[0]:.2f} 天/周")
            print(f"  最佳训练时长: {pso_solution[1]:.2f} 小时")
            print(f"  预测综合评分: {pso_fitness:.4f}")
            
            print(f"\n遗传算法优化结果:")
            print(f"  最佳训练频率: {ga_solution[0]:.2f} 天/周")
            print(f"  最佳训练时长: {ga_solution[1]:.2f} 小时")
            print(f"  预测综合评分: {ga_fitness:.4f}")
            
            # 选择最佳结果
            if pso_fitness > ga_fitness:
                best_solution = pso_solution
                best_fitness = pso_fitness
                best_method = "粒子群优化"
            else:
                best_solution = ga_solution
                best_fitness = ga_fitness
                best_method = "遗传算法"
        
        # 输出最终结果
        print(f"\n=== 最终推荐方案 ({best_method}) ===")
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
        
        # 提供训练建议
        print(f"\n=== 训练建议 ===")
        if best_solution[0] >= 5:
            print("建议进行高强度训练，每周训练5-7天")
        elif best_solution[0] >= 3:
            print("建议进行中等强度训练，每周训练3-4天")
        else:
            print("建议进行低强度训练，每周训练1-2天")
            
        if best_solution[1] >= 2:
            print("建议每次训练2-3小时")
        elif best_solution[1] >= 1:
            print("建议每次训练1-2小时")
        else:
            print("建议每次训练30分钟-1小时")
            
        print(f"\n推荐训练类型: {user_params['workout_type']}")
        
        # 约束条件提醒
        print(f"\n=== 健康提醒 ===")
        bmi = user_params['weight'] / (user_params['height'] ** 2)
        print(f"您的BMI: {bmi:.2f}")
        if 18.5 <= bmi <= 24.9:
            print("BMI在健康范围内")
        else:
            print("建议调整饮食和运动以改善BMI")
            
        max_safe_bpm = 220 - user_params['age']
        print(f"您的最大安全心率: {max_safe_bpm}")
        if user_params['max_bpm'] <= max_safe_bpm:
            print("心率设置安全")
        else:
            print("建议降低训练强度以保护心脏健康")
        
    except Exception as e:
        print(f"发生错误: {e}")
        print("请检查输入数据是否正确")

if __name__ == "__main__":
    main()
