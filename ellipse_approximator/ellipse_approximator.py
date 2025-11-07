"""
Основная программа для аппроксимации бинарных объектов эллипсами с помощью генетического алгоритма.
"""

import numpy as np
import matplotlib.pyplot as plt
import json
import time
import os
import datetime
from skimage import io, measure, draw
import warnings
warnings.filterwarnings('ignore')

class EllipseGeneticApproximator:
    def __init__(self, population_size=100, generations=200, mutation_rate=0.1, crossover_rate=0.8):
        """
        Инициализация генетического алгоритма
        
        Параметры:
        population_size (int): Размер популяции
        generations (int): Количество поколений
        mutation_rate (float): Вероятность мутации
        crossover_rate (float): Вероятность скрещивания
        """
        self.population_size = population_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.results_dir = None
        
    def setup_results_directory(self, base_name):
        """Создание папки для результатов с временной меткой"""
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.results_dir = f"results_{base_name}_{timestamp}"
        os.makedirs(self.results_dir, exist_ok=True)
        print(f"✓ Создана папка для результатов: {self.results_dir}")
        return self.results_dir
    
    def get_results_path(self, filename):
        """Получение полного пути к файлу в папке результатов"""
        if self.results_dir is None:
            raise ValueError("Папка результатов не создана!")
        return os.path.join(self.results_dir, filename)
    
    def load_image(self, image_path):
        """Загрузка и предобработка бинарного изображения"""
        print(f"Загрузка изображения: {image_path}")
        
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Файл {image_path} не найден!")
        
        self.image = io.imread(image_path)
        
        # Конвертируем в grayscale если нужно
        if len(self.image.shape) == 3:
            self.image = self.image.mean(axis=2)  # Усредняем каналы
        
        # Бинаризация
        self.binary_mask = self.image > 0.5 * np.max(self.image)
        self.height, self.width = self.binary_mask.shape
        
        # Находим связные компоненты
        labeled_image = measure.label(self.binary_mask)
        regions = measure.regionprops(labeled_image)
        
        if not regions:
            raise ValueError("Не найдено связных компонент на изображении")
            
        # Выбираем самую большую связную компоненту
        largest_region = max(regions, key=lambda x: x.area)
        self.target_mask = largest_region.filled_image
        self.bbox = largest_region.bbox
        self.mask_height, self.mask_width = self.target_mask.shape
        
        # Анализ объекта для определения начального количества эллипсов
        self.analyze_object_complexity(largest_region)
        
        print(f"✓ Изображение загружено: {self.width}x{self.height}")
        print(f"✓ Размер целевого объекта: {self.mask_width}x{self.mask_height}")
        print(f"✓ Площадь объекта: {np.sum(self.target_mask)} пикселей")
        
    def analyze_object_complexity(self, region):
        """Анализ сложности объекта для определения начального количества эллипсов"""
        area = region.area
        perimeter = region.perimeter
        eccentricity = region.eccentricity
        
        # Вычисляем компактность объекта
        compactness = (perimeter ** 2) / (4 * np.pi * area) if area > 0 else 1
        
        # Оцениваем сложность на основе компактности и эксцентриситета
        complexity_score = compactness * (1 + eccentricity)
        
        # Определяем начальное количество эллипсов на основе сложности
        if complexity_score < 2:
            self.initial_ellipses = 2
        elif complexity_score < 4:
            self.initial_ellipses = 3
        elif complexity_score < 7:
            self.initial_ellipses = 4
        else:
            self.initial_ellipses = 5
            
        # Максимальное количество эллипсов (ограничиваем разумным пределом)
        self.max_ellipses = min(15, max(8, int(area / 500) + 3))
        
        print(f"✓ Анализ сложности объекта:")
        print(f"  - Площадь: {area} пикселей")
        print(f"  - Периметр: {perimeter:.2f}")
        print(f"  - Эксцентриситет: {eccentricity:.3f}")
        print(f"  - Компактность: {compactness:.3f}")
        print(f"  - Начальное количество эллипсов: {self.initial_ellipses}")
        print(f"  - Максимальное количество эллипсов: {self.max_ellipses}")
        
    def create_individual(self, num_ellipses):
        """Создание одной особи (набора эллипсов)"""
        individual = []
        for _ in range(num_ellipses):
            # Параметры эллипса: x, y, a, b, angle
            x = np.random.uniform(0, self.mask_width)
            y = np.random.uniform(0, self.mask_height)
            max_size = min(self.mask_width, self.mask_height) / 3
            a = np.random.uniform(5, max_size)
            b = np.random.uniform(5, a)  # b <= a
            angle = np.random.uniform(0, np.pi)
            individual.extend([x, y, a, b, angle])
        return individual
    
    def create_population(self, num_ellipses):
        """Создание начальной популяции"""
        return [self.create_individual(num_ellipses) for _ in range(self.population_size)]
    
    def draw_ellipses(self, individual, shape=None):
        """Отрисовка эллипсов на маске"""
        if shape is None:
            shape = (self.mask_height, self.mask_width)
        
        mask = np.zeros(shape, dtype=bool)
        num_ellipses = len(individual) // 5
        
        for i in range(num_ellipses):
            x, y, a, b, angle = individual[i*5:(i+1)*5]
            
            # Преобразуем в целые координаты для отрисовки
            x_int, y_int = int(x), int(y)
            a_int, b_int = int(a), int(b)
            
            if a_int > 0 and b_int > 0:
                try:
                    # Создаем эллипс
                    rr, cc = draw.ellipse(y_int, x_int, a_int, b_int, shape=shape)
                    mask[rr, cc] = True
                except:
                    continue
                    
        return mask
    
    def fitness_function(self, individual):
        """Функция приспособленности"""
        generated_mask = self.draw_ellipses(individual)
        
        # Вычисляем Intersection over Union (IoU)
        intersection = np.logical_and(self.target_mask, generated_mask)
        union = np.logical_or(self.target_mask, generated_mask)
        
        iou = np.sum(intersection) / np.sum(union) if np.sum(union) > 0 else 0
        
        # Штраф за площадь вне целевого объекта
        extra_area = np.sum(np.logical_and(generated_mask, np.logical_not(self.target_mask)))
        penalty_extra = 0.7 * (extra_area / np.sum(self.target_mask)) if np.sum(self.target_mask) > 0 else 1
        
        # Штраф за непокрытую площадь
        uncovered_area = np.sum(np.logical_and(self.target_mask, np.logical_not(generated_mask)))
        penalty_uncovered = 0.3 * (uncovered_area / np.sum(self.target_mask)) if np.sum(self.target_mask) > 0 else 1
        
        fitness = iou - penalty_extra - penalty_uncovered
        
        return max(fitness, 0), iou
    
    def tournament_selection(self, population, fitnesses, tournament_size=3):
        """Турнирный отбор"""
        selected = []
        for _ in range(len(population)):
            contestants = np.random.choice(len(population), tournament_size, replace=False)
            best_contestant = contestants[np.argmax([fitnesses[i] for i in contestants])]
            selected.append(population[best_contestant])
        return selected
    
    def crossover(self, parent1, parent2):
        """Одноточечный кроссинговер"""
        if np.random.random() < self.crossover_rate:
            # Обеспечиваем кроссинговер на границах эллипсов
            num_ellipses = len(parent1) // 5
            ellipse_idx = np.random.randint(1, num_ellipses)
            crossover_point = ellipse_idx * 5
            
            child1 = parent1[:crossover_point] + parent2[crossover_point:]
            child2 = parent2[:crossover_point] + parent1[crossover_point:]
            return child1, child2
        return parent1.copy(), parent2.copy()
    
    def mutate(self, individual):
        """Мутация особи"""
        mutated = individual.copy()
        num_ellipses = len(individual) // 5
        
        for i in range(num_ellipses):
            if np.random.random() < self.mutation_rate:
                # Выбираем какой параметр мутировать
                param_index = np.random.randint(5)
                idx = i * 5 + param_index
                
                # Мутация в зависимости от типа параметра
                if param_index in [0, 1]:  # x, y координаты
                    mutated[idx] += np.random.normal(0, self.mask_width * 0.1)
                    mutated[idx] = np.clip(mutated[idx], 0, self.mask_width if param_index == 0 else self.mask_height)
                elif param_index in [2, 3]:  # полуоси a, b
                    mutated[idx] = max(1, mutated[idx] * np.random.uniform(0.8, 1.2))
                    if param_index == 3:  # b не должна превышать a
                        mutated[idx] = min(mutated[idx], mutated[i*5+2])
                else:  # угол
                    mutated[idx] = (mutated[idx] + np.random.uniform(-0.5, 0.5)) % np.pi
                    
        return mutated
    
    def optimize(self, num_ellipses, verbose=True):
        """Основной алгоритм оптимизации"""
        if verbose:
            print(f"\nЗапуск генетического алгоритма для {num_ellipses} эллипсов...")
            print(f"Параметры: популяция={self.population_size}, поколения={self.generations}")
        
        start_time = time.time()
        
        # Создание начальной популяции
        population = self.create_population(num_ellipses)
        best_fitness = 0
        best_iou = 0
        best_individual = None
        fitness_history = []
        iou_history = []
        
        for generation in range(self.generations):
            # Оценка приспособленности
            fitnesses = []
            ious = []
            for ind in population:
                fitness, iou = self.fitness_function(ind)
                fitnesses.append(fitness)
                ious.append(iou)
            
            # Обновление лучшего решения
            current_best_fitness = max(fitnesses)
            current_best_iou = max(ious)
            if current_best_fitness > best_fitness:
                best_fitness = current_best_fitness
                best_iou = current_best_iou
                best_individual = population[np.argmax(fitnesses)].copy()
            
            fitness_history.append(best_fitness)
            iou_history.append(best_iou)
            
            if verbose and generation % 20 == 0:
                avg_fitness = np.mean(fitnesses)
                print(f"Поколение {generation:3d}: Лучшая приспособленность = {best_fitness:.4f}, Лучший IoU = {best_iou:.4f}, Средняя = {avg_fitness:.4f}")
            
            # Отбор
            selected = self.tournament_selection(population, fitnesses)
            
            # Скрещивание и мутация
            new_population = []
            for i in range(0, len(selected), 2):
                if i + 1 < len(selected):
                    child1, child2 = self.crossover(selected[i], selected[i+1])
                    new_population.extend([self.mutate(child1), self.mutate(child2)])
                else:
                    new_population.append(self.mutate(selected[i]))
            
            population = new_population
        
        end_time = time.time()
        if verbose:
            print(f"\n✓ Оптимизация завершена за {end_time - start_time:.2f} секунд")
            print(f"✓ Лучшая приспособленность: {best_fitness:.4f}")
            print(f"✓ Лучший IoU: {best_iou:.4f}")
        
        return best_individual, fitness_history, iou_history
    
    def find_optimal_ellipses_count(self, target_iou=0.90, max_iterations=8):
        """
        Автоматическое определение минимального количества эллипсов
        
        Parameters:
        target_iou (float): Целевое значение IoU для качества аппроксимации
        max_iterations (int): Максимальное количество итераций поиска
        """
        print("\n" + "="*60)
        print("АВТОМАТИЧЕСКИЙ ПОИСК ОПТИМАЛЬНОГО КОЛИЧЕСТВА ЭЛЛИПСОВ")
        print("="*60)
        
        best_results = {}
        current_ellipses = self.initial_ellipses
        iteration = 0
        
        while iteration < max_iterations and current_ellipses <= self.max_ellipses:
            print(f"\n--- Итерация {iteration+1}: тестируем {current_ellipses} эллипсов ---")
            
            # Запускаем оптимизацию с текущим количеством эллипсов
            best_solution, fitness_history, iou_history = self.optimize(current_ellipses, verbose=False)
            
            # Вычисляем финальное качество
            final_fitness, final_iou = self.fitness_function(best_solution)
            
            print(f"Результат для {current_ellipses} эллипсов:")
            print(f"  - Приспособленность: {final_fitness:.4f}")
            print(f"  - IoU: {final_iou:.4f}")
            
            # Сохраняем результаты
            best_results[current_ellipses] = {
                'solution': best_solution,
                'fitness': final_fitness,
                'iou': final_iou,
                'fitness_history': fitness_history,
                'iou_history': iou_history
            }
            
            # Проверяем, достигли ли целевого качества
            if final_iou >= target_iou:
                print(f"\n✓ Достигнуто целевое качество (IoU >= {target_iou}) с {current_ellipses} эллипсами!")
                optimal_ellipses = current_ellipses
                break
            
            # Увеличиваем количество эллипсов для следующей итерации
            current_ellipses += 1
            iteration += 1
        else:
            # Если не достигли целевого качества, выбираем лучшее количество эллипсов
            if best_results:
                best_ellipses = max(best_results.keys(), key=lambda k: best_results[k]['iou'])
                optimal_ellipses = best_ellipses
                best_iou = best_results[best_ellipses]['iou']
                print(f"\nНе достигнуто целевое качество {target_iou}. Лучший результат: {best_iou:.4f} с {optimal_ellipses} эллипсами")
            else:
                optimal_ellipses = self.initial_ellipses
                print(f"\nИспользуем начальное количество эллипсов: {optimal_ellipses}")
        
        # Получаем лучшие результаты для оптимального количества эллипсов
        optimal_results = best_results[optimal_ellipses]
        
        print(f"\n✓ ОПТИМАЛЬНОЕ КОЛИЧЕСТВО ЭЛЛИПСОВ: {optimal_ellipses}")
        print(f"✓ Качество аппроксимации: IoU = {optimal_results['iou']:.4f}")
        
        return optimal_ellipses, optimal_results
    
    def visualize_result(self, individual, save_path=None):
        """Визуализация результата"""
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # Исходное изображение
        axes[0, 0].imshow(self.target_mask, cmap='gray')
        axes[0, 0].set_title('Исходный объект')
        axes[0, 0].axis('off')
        
        # Аппроксимация эллипсами
        approximation = self.draw_ellipses(individual)
        axes[0, 1].imshow(approximation, cmap='gray')
        axes[0, 1].set_title('Аппроксимация эллипсами')
        axes[0, 1].axis('off')
        
        # Наложение
        axes[1, 0].imshow(self.target_mask, cmap='gray', alpha=0.7)
        approximation_rgb = np.zeros((*approximation.shape, 3))
        approximation_rgb[approximation, 0] = 1  # Красный для эллипсов
        axes[1, 0].imshow(approximation_rgb, alpha=0.5)
        axes[1, 0].set_title('Наложение результата')
        
        # Добавляем эллипсы поверх
        num_ellipses = len(individual) // 5
        for i in range(num_ellipses):
            x, y, a, b, angle = individual[i*5:(i+1)*5]
            from matplotlib.patches import Ellipse
            ellipse = Ellipse((x, y), 2*a, 2*b, angle=angle*180/np.pi, 
                            edgecolor='red', facecolor='none', linewidth=2)
            axes[1, 0].add_patch(ellipse)
        axes[1, 0].axis('off')
        
        # Разность
        difference = np.logical_xor(self.target_mask, approximation)
        axes[1, 1].imshow(difference, cmap='Reds')
        axes[1, 1].set_title('Области различий')
        axes[1, 1].axis('off')
        
        # Вычисляем метрики
        iou = np.sum(np.logical_and(self.target_mask, approximation)) / np.sum(np.logical_or(self.target_mask, approximation))
        coverage = np.sum(approximation) / np.sum(self.target_mask)
        
        plt.suptitle(f'Результат аппроксимации ({num_ellipses} эллипсов)\nIoU: {iou:.3f}, Coverage: {coverage:.3f}', 
                    fontsize=14)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Визуализация сохранена как {save_path}")
        plt.show()
    
    def export_parameters(self, individual, output_path):
        """Экспорт параметров эллипсов в JSON"""
        num_ellipses = len(individual) // 5
        ellipses_data = []
        
        for i in range(num_ellipses):
            x, y, a, b, angle = individual[i*5:(i+1)*5]
            ellipse_info = {
                "id": i + 1,
                "center": {"x": float(x), "y": float(y)},
                "semi_axes": {"a": float(a), "b": float(b)},
                "angle_rad": float(angle),
                "angle_deg": float(angle * 180 / np.pi),
                "eccentricity": float(np.sqrt(1 - (min(a, b)**2 / max(a, b)**2)) if max(a, b) > 0 else 0)
            }
            ellipses_data.append(ellipse_info)
        
        # Вычисляем общие метрики
        approximation = self.draw_ellipses(individual)
        iou = np.sum(np.logical_and(self.target_mask, approximation)) / np.sum(np.logical_or(self.target_mask, approximation))
        
        result = {
            "image_info": {
                "width": self.mask_width,
                "height": self.mask_height,
                "original_area": int(np.sum(self.target_mask))
            },
            "approximation_metrics": {
                "number_of_ellipses": num_ellipses,
                "iou_score": float(iou),
                "fitness_score": float(self.fitness_function(individual)[0])
            },
            "ellipses": ellipses_data
        }
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        
        print(f"✓ Параметры экспортированы в {output_path}")

def show_existing_results():
    """Показать существующие результаты"""
    results = []
    for item in os.listdir('.'):
        if item.startswith('results_') and os.path.isdir(item):
            results.append(item)
    
    if results:
        print("\nСуществующие папки с результатами:")
        for i, result in enumerate(sorted(results), 1):
            print(f"  {i}. {result}")
        return True
    return False

def main():
    """Основная функция программы"""
    print("=" * 60)
    print("ПОДСИСТЕМА АППРОКСИМАЦИИ МОРФОЛОГИЧЕСКИХ ОБЪЕКТОВ")
    print("Генетический алгоритм для аппроксимации эллипсами")
    print("=" * 60)
    
    # Показываем существующие результаты
    has_old_results = show_existing_results()
    if has_old_results:
        print("\nДля новых результатов будет создана отдельная папка.")
    
    # Создаем экземпляр аппроксиматора
    approximator = EllipseGeneticApproximator(
        population_size=80,
        generations=150,
        mutation_rate=0.15,
        crossover_rate=0.7
    )
    
    # Выбор файла для обработки
    available_masks = [f for f in os.listdir('.') if f.endswith(('.png', '.jpg', '.tiff')) and 'preview' not in f]
    
    if not available_masks:
        print("Не найдено бинарных масок в текущей директории.")
        print("Сначала запустите create_reference_mask.py для создания тестовых данных.")
        return
    
    print("\nДоступные бинарные маски:")
    for i, mask in enumerate(available_masks, 1):
        print(f"  {i}. {mask}")
    
    try:
        choice = int(input(f"\nВыберите файл (1-{len(available_masks)}): ")) - 1
        selected_file = available_masks[choice]
    except (ValueError, IndexError):
        print("Неверный выбор. Используется первая доступная маска.")
        selected_file = available_masks[0]
    
    # Загружаем изображение
    try:
        approximator.load_image(selected_file)
    except Exception as e:
        print(f"Ошибка загрузки изображения: {e}")
        return
    
    # Создаем папку для результатов
    base_name = os.path.splitext(selected_file)[0]
    results_dir = approximator.setup_results_directory(base_name)
    
    # Автоматически определяем оптимальное количество эллипсов
    print("\nНачинаем автоматический поиск оптимального количества эллипсов...")
    optimal_ellipses, optimal_results = approximator.find_optimal_ellipses_count(target_iou=0.90)
    
    # Запускаем финальную оптимизацию с оптимальным количеством эллипсов
    print(f"\nЗапуск финальной оптимизации для {optimal_ellipses} эллипсов...")
    best_solution, fitness_history, iou_history = approximator.optimize(optimal_ellipses)
    
    # Визуализируем результат
    result_image_path = approximator.get_results_path(f'{base_name}_result.png')
    approximator.visualize_result(best_solution, save_path=result_image_path)
    
    # Экспортируем параметры
    json_path = approximator.get_results_path(f'{base_name}_parameters.json')
    approximator.export_parameters(best_solution, json_path)
    
    # График сходимости
    convergence_path = approximator.get_results_path(f'{base_name}_convergence.png')
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(fitness_history, linewidth=2)
    plt.title('Сходимость функции приспособленности')
    plt.xlabel('Поколение')
    plt.ylabel('Приспособленность')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.plot(iou_history, linewidth=2, color='orange')
    plt.title('Сходимость метрики IoU')
    plt.xlabel('Поколение')
    plt.ylabel('IoU')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(convergence_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    print("\n" + "=" * 60)
    print("АППРОКСИМАЦИЯ УСПЕШНО ЗАВЕРШЕНА!")
    print(f"Все результаты сохранены в папке: {results_dir}")
    print(f"\nОПТИМАЛЬНОЕ КОЛИЧЕСТВО ЭЛЛИПСОВ: {optimal_ellipses}")
    print(f"Качество аппроксимации: IoU = {optimal_results['iou']:.4f}")
    print("\nСозданные файлы:")
    print(f"  - {base_name}_result.png (визуализация)")
    print(f"  - {base_name}_parameters.json (параметры эллипсов)")
    print(f"  - {base_name}_convergence.png (график сходимости)")
    print("=" * 60)

if __name__ == "__main__":
    main()