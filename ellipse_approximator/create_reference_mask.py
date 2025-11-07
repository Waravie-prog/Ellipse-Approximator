"""
Скрипт для создания эталонных бинарных масок для тестирования алгоритма аппроксимации.
Создает различные типы blob-объектов: простые, сложные, с перекрытиями.
"""

import numpy as np
from skimage import draw, io, morphology
import matplotlib.pyplot as plt
import os

def create_simple_blob():
    """Создание простого blob-объекта из нескольких эллипсов"""
    image = np.zeros((300, 300), dtype=np.uint8)
    
    # Параметры эллипсов: (центр_y, центр_x, большая_ось, малая_ось, угол)
    ellipses = [
        (100, 100, 40, 25, 0.3),    # Эллипс 1
        (150, 120, 35, 30, -0.2),   # Эллипс 2
        (180, 180, 25, 20, 0.5)     # Эллипс 3
    ]
    
    for center_y, center_x, a, b, angle in ellipses:
        rr, cc = draw.ellipse(center_y, center_x, a, b, rotation=angle, shape=image.shape)
        image[rr, cc] = 255
    
    # Сохраняем изображение
    io.imsave('simple_blob.png', image)
    print("Создан простой blob: 'simple_blob.png'")
    
    # Визуализация
    plt.figure(figsize=(8, 8))
    plt.imshow(image, cmap='gray')
    plt.title('Простой blob (3 эллипса)')
    plt.axis('off')
    plt.savefig('simple_blob_preview.png', dpi=150, bbox_inches='tight')
    plt.show()

def create_complex_blob():
    """Создание сложного blob-объекта с перекрытиями"""
    image = np.zeros((400, 400), dtype=np.uint8)
    
    # Создаем сложную форму из нескольких пересекающихся эллипсов
    shapes = [
        ((100, 100), 45, 30, 0.4),    # (центр, a, b, угол)
        ((130, 140), 40, 25, -0.3),
        ((90, 180), 35, 28, 0.6),
        ((160, 120), 30, 35, 0.1),
        ((140, 80), 25, 30, -0.5),
        ((200, 150), 35, 25, 0.2)
    ]
    
    for center, a, b, angle in shapes:
        center_y, center_x = center
        rr, cc = draw.ellipse(center_y, center_x, a, b, rotation=angle, shape=image.shape)
        image[rr, cc] = 255
    
    # Применяем морфологические операции для создания естественных форм
    image = morphology.binary_closing(image)
    image = image.astype(np.uint8) * 255
    
    io.imsave('complex_blob.png', image)
    print("Создан сложный blob: 'complex_blob.png'")
    
    plt.figure(figsize=(8, 8))
    plt.imshow(image, cmap='gray')
    plt.title('Сложный blob (6 перекрывающихся эллипсов)')
    plt.axis('off')
    plt.savefig('complex_blob_preview.png', dpi=150, bbox_inches='tight')
    plt.show()

def create_porous_structure():
    """Создание структуры, имитирующей пористый материал"""
    image = np.zeros((500, 500), dtype=np.uint8)
    
    # Создаем случайно распределенные поры
    np.random.seed(42)  # Для воспроизводимости
    
    num_pores = 15
    for i in range(num_pores):
        center_y = np.random.randint(50, 450)
        center_x = np.random.randint(50, 450)
        a = np.random.randint(20, 40)
        b = np.random.randint(15, 35)
        angle = np.random.uniform(0, np.pi)
        
        rr, cc = draw.ellipse(center_y, center_x, a, b, rotation=angle, shape=image.shape)
        image[rr, cc] = 255
    
    # Добавляем несколько слипшихся пор
    for i in range(5):
        center_y = np.random.randint(100, 400)
        center_x = np.random.randint(100, 400)
        
        # Создаем кластер из 2-3 перекрывающихся пор
        for j in range(np.random.randint(2, 4)):
            offset_y = np.random.randint(-30, 30)
            offset_x = np.random.randint(-30, 30)
            a = np.random.randint(15, 30)
            b = np.random.randint(10, 25)
            angle = np.random.uniform(0, np.pi)
            
            rr, cc = draw.ellipse(center_y + offset_y, center_x + offset_x, 
                                a, b, rotation=angle, shape=image.shape)
            image[rr, cc] = 255
    
    io.imsave('porous_structure.png', image)
    print("Создана пористая структура: 'porous_structure.png'")
    
    plt.figure(figsize=(10, 10))
    plt.imshow(image, cmap='gray')
    plt.title('Пористая структура')
    plt.axis('off')
    plt.savefig('porous_structure_preview.png', dpi=150, bbox_inches='tight')
    plt.show()

def analyze_created_masks():
    """Анализ созданных масок"""
    from skimage import measure
    
    masks = ['simple_blob.png', 'complex_blob.png', 'porous_structure.png']
    
    for mask_file in masks:
        if os.path.exists(mask_file):
            image = io.imread(mask_file)
            if len(image.shape) == 3:
                image = image[:, :, 0]
            
            binary = image > 128
            labeled = measure.label(binary)
            regions = measure.regionprops(labeled)
            
            if regions:
                largest = max(regions, key=lambda x: x.area)
                
                print(f"\nАнализ {mask_file}:")
                print(f"  Размер изображения: {image.shape}")
                print(f"  Площадь объекта: {largest.area} пикселей")
                print(f"  Периметр: {largest.perimeter:.2f}")
                print(f"  Эксцентриситет: {largest.eccentricity:.3f}")
                if largest.area > 0:
                    print(f"  Отношение площадь/периметр: {largest.area/largest.perimeter:.3f}")

def main():
    """Основная функция создания масок"""
    print("=" * 50)
    print("Генератор эталонных бинарных масок")
    print("=" * 50)
    
    # Создаем разные типы blob-объектов
    create_simple_blob()
    create_complex_blob()
    create_porous_structure()
    
    # Анализируем созданные маски
    analyze_created_masks()
    
    print("\n" + "=" * 50)
    print("Все эталонные маски успешно созданы!")
    print("Файлы:")
    print("  - simple_blob.png (простой объект)")
    print("  - complex_blob.png (сложный объект)") 
    print("  - porous_structure.png (пористая структура)")
    print("\nТеперь можно запустить ellipse_approximator.py для аппроксимации")
    print("=" * 50)

if __name__ == "__main__":
    main()