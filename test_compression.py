"""
Модуль для тестирования формата сжатия изображений
"""

import numpy as np
import time
import os
from PIL import Image
import matplotlib.pyplot as plt
from scipy.fftpack import dct, idct
from scipy.linalg import hadamard
import importlib

# Перезагружаем jpg модуль, чтобы подхватить изменения
import jpg
importlib.reload(jpg)

from jpg import JPG, psnr, mse, mae
try:
    from jpg import ssim
except ImportError:
    # Fallback если ssim не доступен
    def ssim(img1, img2, **kwargs):
        raise ImportError("SSIM is not available. Install scikit-image: pip install scikit-image")


# Функции преобразований
def dct_transform(block):
    """DCT преобразование для блока"""
    return dct(dct(block.T, norm='ortho').T, norm='ortho')


def idct_transform(block):
    """Обратное DCT преобразование"""
    return idct(idct(block.T, norm='ortho').T, norm='ortho')


def hadamard_transform(block_size=8):
    """Создает функции для преобразования Hadamard"""
    H = hadamard(block_size) / np.sqrt(block_size)
    def transform(block):
        return H @ block @ H.T
    def itransform(block):
        return H.T @ block @ H
    return transform, itransform


def test_single_image(image_path, 
                     transform_type='hadamard',  # 'dct' или 'hadamard'
                     quality=50,
                     block_size=8,
                     quant_table=None,
                     output_prefix=None,
                     verbose=True):
    """
    Тестирует кодирование/декодирование одного изображения с заданными параметрами
    
    Parameters:
    -----------
    image_path : str
        Путь к исходному изображению
    transform_type : str
        Тип преобразования: 'dct' или 'hadamard'
    quality : int
        Качество сжатия (1-100)
    block_size : int
        Размер блока (обычно 8)
    quant_table : np.ndarray, optional
        Пользовательская таблица квантования (8x8). Если None, используется стандартная
    output_prefix : str, optional
        Префикс для выходных файлов. Если None, используется автоматический
    verbose : bool
        Выводить ли подробную информацию
    
    Returns:
    --------
    dict : Словарь с результатами тестирования:
        - 'image': путь к исходному изображению
        - 'transform_type': тип преобразования
        - 'quality': качество
        - 'block_size': размер блока
        - 'uncompressed_size': размер несжатого изображения (байты)
        - 'original_jpeg_size': размер исходного JPEG файла (байты)
        - 'encode_time': время кодирования (сек)
        - 'decode_time': время декодирования (сек)
        - 'total_time': общее время (сек)
        - 'encoded_size': размер закодированного файла (байты)
        - 'compression_ratio': коэффициент сжатия
        - 'psnr': PSNR (dB)
        - 'ssim': SSIM (0-1)
        - 'mse': MSE
        - 'mae': MAE
        - 'decoded_image': декодированное изображение (numpy array)
        - 'original_image': оригинальное изображение (numpy array)
    """
    if verbose:
        print(f"\n{'='*80}")
        print(f"ТЕСТИРОВАНИЕ ИЗОБРАЖЕНИЯ")
        print(f"{'='*80}")
        print(f"Файл: {image_path}")
        print(f"Преобразование: {transform_type.upper()}")
        print(f"Качество: {quality}")
        print(f"Размер блока: {block_size}x{block_size}")
        print(f"{'='*80}\n")
    
    # Загружаем оригинальное изображение
    original = np.array(Image.open(image_path).convert("RGB"))
    uncompressed_size = original.nbytes
    original_jpeg_size = os.path.getsize(image_path)
    
    # Выбираем преобразование
    if transform_type.lower() == 'dct':
        transform = dct_transform
        itransform = idct_transform
    elif transform_type.lower() == 'hadamard':
        transform, itransform = hadamard_transform(block_size)
        
    # Создаем экземпляр JPG
    jpg = JPG(
        block_size=block_size,
        quality=quality,
        transform=transform,
        itransform=itransform,
        quant_table=quant_table
    )
    
    # Генерируем имена файлов
    if output_prefix is None:
        base_name = os.path.splitext(os.path.basename(image_path))[0]
        output_prefix = f"test_{transform_type}_{base_name}"
    
    encoded_path = f"{output_prefix}.jpg"
    decoded_path = f"{output_prefix}_decoded.png"
    
    # Кодирование
    start_time = time.perf_counter()
    jpg.encode(image_path, encoded_path)
    encode_time = time.perf_counter() - start_time
    
    # Декодирование
    start_time = time.perf_counter()
    decoded = jpg.decode(encoded_path, decoded_path)
    decode_time = time.perf_counter() - start_time
    
    # Вычисляем метрики
    encoded_size = os.path.getsize(encoded_path)
    compression_ratio = uncompressed_size / encoded_size
    
    psnr_value = psnr(original, decoded)
    ssim_value = ssim(original, decoded)
    mse_value = mse(original, decoded)
    mae_value = mae(original, decoded)
    
    if verbose:
        print(f"Результаты:")
        print(f"  Размер несжатого изображения: {uncompressed_size/1024:.1f} KB")
        print(f"  Размер исходного JPEG: {original_jpeg_size/1024:.1f} KB")
        print(f"  Размер закодированного файла: {encoded_size/1024:.1f} KB")
        print(f"  Коэффициент сжатия: {compression_ratio:.2f}x")
        print(f"  Время кодирования: {encode_time:.3f} сек")
        print(f"  Время декодирования: {decode_time:.3f} сек")
        print(f"  Общее время: {encode_time + decode_time:.3f} сек")
        print(f"\nМетрики качества:")
        print(f"  PSNR: {psnr_value:.2f} dB")
        print(f"  SSIM: {ssim_value:.4f}")
        print(f"  MSE:  {mse_value:.2f}")
        print(f"  MAE:  {mae_value:.2f}")
        print(f"\nФайлы сохранены:")
        print(f"  Закодированный: {encoded_path}")
        print(f"  Декодированный: {decoded_path}")
        print(f"{'='*80}\n")
    
    return {
        'image': image_path,
        'transform_type': transform_type,
        'quality': quality,
        'block_size': block_size,
        'uncompressed_size': uncompressed_size,
        'original_jpeg_size': original_jpeg_size,
        'encode_time': encode_time,
        'decode_time': decode_time,
        'total_time': encode_time + decode_time,
        'encoded_size': encoded_size,
        'compression_ratio': compression_ratio,
        'psnr': psnr_value,
        'ssim': ssim_value,
        'mse': mse_value,
        'mae': mae_value,
        'decoded_image': decoded,
        'original_image': original,
        'encoded_path': encoded_path,
        'decoded_path': decoded_path
    }


def test_multiple_configurations(image_path, 
                                transform_types=['dct', 'hadamard'],
                                qualities=[10, 30, 50, 70, 90],
                                block_sizes=[8],
                                quant_tables=None,
                                verbose=True):
    """
    Тестирует изображение с различными конфигурациями параметров
    
    Parameters:
    -----------
    image_path : str
        Путь к исходному изображению
    transform_types : list
        Список типов преобразований для тестирования
    qualities : list
        Список уровней качества для тестирования
    block_sizes : list
        Список размеров блоков для тестирования
    quant_tables : dict, optional
        Словарь пользовательских таблиц квантования {name: table}
    verbose : bool
        Выводить ли подробную информацию
    
    Returns:
    --------
    list : Список результатов тестирования (каждый элемент - результат test_single_image)
    """
    all_results = []
    
    total_tests = len(transform_types) * len(qualities) * len(block_sizes)
    if quant_tables:
        total_tests *= len(quant_tables)
    
    if verbose:
        print(f"\n{'='*80}")
        print(f"ТЕСТИРОВАНИЕ МНОЖЕСТВЕННЫХ КОНФИГУРАЦИЙ")
        print(f"{'='*80}")
        print(f"Всего тестов: {total_tests}")
        print(f"{'='*80}\n")
    
    test_num = 0
    for transform_type in transform_types:
        for quality in qualities:
            for block_size in block_sizes:
                if quant_tables:
                    for quant_name, quant_table in quant_tables.items():
                        test_num += 1
                        if verbose:
                            print(f"\nТест {test_num}/{total_tests}: {transform_type}, quality={quality}, "
                                  f"block_size={block_size}, quant_table={quant_name}")
                        
                        result = test_single_image(
                            image_path,
                            transform_type=transform_type,
                            quality=quality,
                            block_size=block_size,
                            quant_table=quant_table,
                            output_prefix=f"test_{transform_type}_q{quality}_b{block_size}_{quant_name}",
                            verbose=False
                        )
                        result['quant_table_name'] = quant_name
                        all_results.append(result)
                else:
                    test_num += 1
                    if verbose:
                        print(f"\nТест {test_num}/{total_tests}: {transform_type}, quality={quality}, "
                              f"block_size={block_size}")
                    
                    result = test_single_image(
                        image_path,
                        transform_type=transform_type,
                        quality=quality,
                        block_size=block_size,
                        output_prefix=f"test_{transform_type}_q{quality}_b{block_size}",
                        verbose=False
                    )
                    all_results.append(result)
    
    if verbose:
        print(f"\n{'='*80}")
        print(f"Все тесты завершены!")
        print(f"{'='*80}\n")
    
    return all_results


def compare_transforms(image_path, quality=50, block_size=8, verbose=True):
    """
    Сравнивает DCT и Hadamard преобразования для одного изображения
    
    Parameters:
    -----------
    image_path : str
        Путь к исходному изображению
    quality : int
        Качество сжатия
    block_size : int
        Размер блока
    verbose : bool
        Выводить ли подробную информацию
    
    Returns:
    --------
    dict : Словарь с результатами сравнения
    """
    if verbose:
        print(f"\n{'='*80}")
        print(f"СРАВНЕНИЕ ПРЕОБРАЗОВАНИЙ: {image_path}")
        print(f"{'='*80}\n")
    
    # Тестируем DCT
    result_dct = test_single_image(
        image_path,
        transform_type='dct',
        quality=quality,
        block_size=block_size,
        output_prefix=f"compare_dct_{os.path.splitext(os.path.basename(image_path))[0]}",
        verbose=False
    )
    
    # Тестируем Hadamard
    result_had = test_single_image(
        image_path,
        transform_type='hadamard',
        quality=quality,
        block_size=block_size,
        output_prefix=f"compare_had_{os.path.splitext(os.path.basename(image_path))[0]}",
        verbose=False
    )
    
    if verbose:
        print(f"{'Метрика':<20} {'DCT':<20} {'Hadamard':<20} {'Разница':<20}")
        print("-" * 80)
        print(f"{'Время (сек)':<20} {result_dct['total_time']:<20.3f} {result_had['total_time']:<20.3f} "
              f"{result_had['total_time'] - result_dct['total_time']:<20.3f}")
        print(f"{'Размер (KB)':<20} {result_dct['encoded_size']/1024:<20.1f} {result_had['encoded_size']/1024:<20.1f} "
              f"{(result_had['encoded_size'] - result_dct['encoded_size'])/1024:<20.1f}")
        print(f"{'Сжатие (x)':<20} {result_dct['compression_ratio']:<20.2f} {result_had['compression_ratio']:<20.2f} "
              f"{result_had['compression_ratio'] - result_dct['compression_ratio']:<20.2f}")
        print(f"{'PSNR (dB)':<20} {result_dct['psnr']:<20.2f} {result_had['psnr']:<20.2f} "
              f"{result_dct['psnr'] - result_had['psnr']:<20.2f}")
        print(f"{'SSIM':<20} {result_dct['ssim']:<20.4f} {result_had['ssim']:<20.4f} "
              f"{result_dct['ssim'] - result_had['ssim']:<20.4f}")
        print(f"{'MSE':<20} {result_dct['mse']:<20.2f} {result_had['mse']:<20.2f} "
              f"{result_dct['mse'] - result_had['mse']:<20.2f}")
        print(f"{'MAE':<20} {result_dct['mae']:<20.2f} {result_had['mae']:<20.2f} "
              f"{result_dct['mae'] - result_had['mae']:<20.2f}")
        print(f"{'='*80}\n")
    
    return {
        'dct': result_dct,
        'hadamard': result_had
    }


def visualize_comparison(results_dict, save_path=None):
    """
    Визуализирует сравнение результатов
    
    Parameters:
    -----------
    results_dict : dict
        Словарь с результатами сравнения (из compare_transforms)
    save_path : str, optional
        Путь для сохранения изображения
    """
    original = results_dict['dct']['original_image']
    decoded_dct = results_dict['dct']['decoded_image']
    decoded_had = results_dict['hadamard']['decoded_image']
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    axes[0].imshow(original)
    axes[0].set_title(f"Оригинал\n({results_dict['dct']['uncompressed_size']/1024:.1f} KB несжатое)")
    axes[0].axis('off')
    
    axes[1].imshow(decoded_dct)
    axes[1].set_title(f"DCT\nPSNR: {results_dict['dct']['psnr']:.2f} dB | SSIM: {results_dict['dct']['ssim']:.4f}\n"
                     f"Размер: {results_dict['dct']['encoded_size']/1024:.1f} KB | "
                     f"Сжатие: {results_dict['dct']['compression_ratio']:.2f}x\n"
                     f"Время: {results_dict['dct']['total_time']:.3f} сек")
    axes[1].axis('off')
    
    axes[2].imshow(decoded_had)
    axes[2].set_title(f"Hadamard\nPSNR: {results_dict['hadamard']['psnr']:.2f} dB | SSIM: {results_dict['hadamard']['ssim']:.4f}\n"
                     f"Размер: {results_dict['hadamard']['encoded_size']/1024:.1f} KB | "
                     f"Сжатие: {results_dict['hadamard']['compression_ratio']:.2f}x\n"
                     f"Время: {results_dict['hadamard']['total_time']:.3f} сек")
    axes[2].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    plt.show()


def print_results_table(results_list):
    """
    Выводит таблицу результатов тестирования
    
    Parameters:
    -----------
    results_list : list
        Список результатов тестирования
    """
    if not results_list:
        print("Нет данных для отображения")
        return
    
    print(f"\n{'='*120}")
    print("ТАБЛИЦА РЕЗУЛЬТАТОВ")
    print(f"{'='*120}")
    print(f"{'Преобр.':<10} {'Quality':<8} {'Block':<6} {'Время':<10} {'Размер':<10} {'Сжатие':<10} "
          f"{'PSNR':<8} {'SSIM':<8} {'MSE':<10} {'MAE':<10}")
    print("-" * 120)
    
    for r in results_list:
        quant_name = r.get('quant_table_name', 'default')
        transform = r['transform_type']
        if quant_name != 'default':
            transform = f"{transform}_{quant_name}"
        
        print(f"{transform:<10} {r['quality']:<8} {r['block_size']:<6} "
              f"{r['total_time']:<10.3f} {r['encoded_size']/1024:<10.1f} {r['compression_ratio']:<10.2f} "
              f"{r['psnr']:<8.2f} {r['ssim']:<8.4f} {r['mse']:<10.2f} {r['mae']:<10.2f}")
    
    print(f"{'='*120}\n")


def comprehensive_test(image_files, qualities=[10, 30, 50, 70, 90], block_sizes=[8], verbose=True):
    """
    Комплексное тестирование нескольких файлов с разными качествами и размерами блоков
    
    Parameters:
    -----------
    image_files : list
        Список путей к изображениям для тестирования
    qualities : list
        Список уровней качества для тестирования
    block_sizes : list or int
        Размер(ы) блока. Если int, преобразуется в список
    verbose : bool
        Выводить ли подробную информацию
    
    Returns:
    --------
    dict : Словарь с результатами для построения графиков
    """
    
    if verbose:
        print(f"\n{'='*80}")
        print(f"КОМПЛЕКСНОЕ ТЕСТИРОВАНИЕ")
        print(f"{'='*80}")
        print(f"Файлы: {len(image_files)}")
        print(f"Качества: {qualities}")
        print(f"Размеры блоков: {block_sizes}")
        print(f"{'='*80}\n")
    
    all_results = {
        'block_sizes': block_sizes,
        'qualities': qualities,
        'block_size_results': {}
    }
    
    
    total_tests = len(image_files) * len(qualities) * len(block_sizes) * 2  # 2 преобразования
    test_num = 0
    
    # Тестируем для каждого размера блока
    for block_size in block_sizes:
        if verbose:
            print(f"\n{'='*80}")
            print(f"РАЗМЕР БЛОКА: {block_size}x{block_size}")
            print(f"{'='*80}\n")
        
        block_results = {
            'block_size': block_size,
            'files': [],
            'qualities': qualities,
            'dct': {
                'compression_ratios': [],
                'psnr': [],
                'ssim': [],
                'mse': [],
                'mae': [],
                'times': []
            },
            'hadamard': {
                'compression_ratios': [],
                'psnr': [],
                'ssim': [],
                'mse': [],
                'mae': [],
                'times': []
            }
        }

        match block_size:
            case 2: 
                quant_table = np.array([
                    [4, 8],
                    [8, 12]
                ])
            case 4:
                quant_table = np.array([
                    [ 4,  6,  8, 10],
                    [ 6,  8, 10, 12],
                    [ 8, 10, 12, 16],
                    [10, 12, 16, 20]
                ])
            case 8:
                quant_table = None
            case 16:
                quant_table = np.array([
                    [  8,   8,   8,   9,  10,  12,  14,  16,  18,  20,  22,  24,  26,  28,  30,  32],
                    [  8,   8,   9,  10,  12,  14,  16,  18,  20,  22,  24,  26,  28,  30,  32,  36],
                    [  8,   9,  10,  12,  14,  16,  18,  20,  22,  24,  26,  28,  30,  32,  36,  40],
                    [  9,  10,  12,  14,  16,  18,  20,  22,  24,  28,  30,  32,  36,  40,  44,  48],
                    [ 10,  12,  14,  16,  18,  20,  22,  24,  28,  30,  32,  36,  40,  44,  48,  52],
                    [ 12,  14,  16,  18,  20,  22,  24,  28,  30,  32,  36,  40,  44,  48,  52,  56],
                    [ 14,  16,  18,  20,  22,  24,  28,  30,  32,  36,  40,  44,  48,  52,  56,  60],
                    [ 16,  18,  20,  22,  24,  28,  30,  32,  36,  40,  44,  48,  52,  56,  60,  64],
                    [ 18,  20,  22,  24,  28,  30,  32,  36,  40,  44,  48,  52,  56,  60,  64,  72],
                    [ 20,  22,  24,  28,  30,  32,  36,  40,  44,  48,  52,  56,  60,  64,  72,  80],
                    [ 22,  24,  26,  30,  32,  36,  40,  44,  48,  52,  56,  60,  64,  72,  80,  88],
                    [ 24,  26,  28,  32,  36,  40,  44,  48,  52,  56,  60,  64,  72,  80,  88,  96],
                    [ 26,  28,  30,  32,  40,  44,  48,  52,  56,  60,  64,  72,  80,  88,  96, 104],
                    [ 28,  30,  32,  40,  44,  48,  52,  56,  60,  64,  72,  80,  88,  96, 104, 112],
                    [ 30,  32,  36,  44,  48,  52,  56,  60,  64,  72,  80,  88,  96, 104, 112, 120],
                    [ 32,  36,  40,  48,  52,  56,  60,  64,  72,  80,  88,  96, 104, 112, 120, 128]
                ])
            case 32:
                quant_table = np.array([
                    [  4,  4,  5,  5,  6,  8,  9, 11, 14, 16, 19, 22, 26, 29, 33, 38, 42, 47, 53, 58, 64, 70, 77, 83, 90, 98,105,113,122,130,139,148],
                    [  4,  4,  5,  6,  7,  8, 10, 12, 14, 16, 19, 22, 26, 30, 34, 38, 43, 48, 53, 58, 64, 70, 77, 84, 91, 98,106,114,122,130,139,148],
                    [  5,  5,  5,  6,  7,  8, 10, 12, 14, 17, 20, 23, 26, 30, 34, 38, 43, 48, 53, 59, 65, 71, 77, 84, 91, 98,106,114,122,131,140,149],
                    [  5,  6,  6,  7,  8,  9, 11, 13, 15, 18, 20, 24, 27, 31, 35, 39, 44, 49, 54, 60, 65, 72, 78, 85, 92, 99,107,115,123,132,140,150],
                    [  6,  7,  7,  8,  9, 11, 13, 15, 17, 20, 23, 26, 30, 34, 38, 43, 48, 53, 59, 65, 71, 77, 84, 91, 98,106,114,122,131,139,148,157],
                    [  8,  8,  8,  9, 11, 12, 14, 17, 19, 22, 25, 29, 33, 37, 42, 47, 52, 58, 64, 70, 77, 84, 91, 98,106,114,122,130,139,148,157,167],
                    [  9, 10, 10, 11, 13, 14, 17, 19, 22, 25, 29, 33, 37, 42, 47, 52, 58, 64, 70, 77, 84, 91, 98,106,114,122,130,139,148,157,167,177],
                    [ 11, 12, 12, 13, 15, 17, 19, 22, 25, 28, 32, 36, 40, 45, 50, 56, 62, 68, 74, 81, 88, 95,103,111,119,127,136,145,154,164,174,180],
                    [ 14, 14, 14, 15, 17, 19, 22, 25, 29, 32, 36, 40, 45, 50, 55, 61, 67, 73, 80, 87, 94,102,110,118,126,135,144,153,163,173,184,190],
                    [ 16, 16, 17, 18, 20, 22, 25, 28, 32, 36, 40, 44, 50, 55, 61, 67, 73, 80, 87, 94,102,110,118,126,135,144,153,163,173,184,195,203],
                    [ 19, 19, 20, 20, 23, 25, 29, 32, 36, 40, 44, 49, 54, 60, 66, 73, 80, 87, 95,102,110,118,127,136,146,155,165,176,187,198,210,217],
                    [ 22, 22, 23, 24, 26, 29, 33, 36, 40, 44, 49, 54, 60, 66, 73, 80, 87, 95,102,110,118,127,136,146,155,165,176,187,198,210,222,229],
                    [ 26, 26, 26, 27, 30, 33, 37, 40, 45, 50, 54, 60, 66, 73, 80, 87, 95,102,110,119,128,137,147,157,167,178,189,200,212,224,236,246],
                    [ 29, 30, 30, 31, 34, 37, 42, 45, 50, 55, 60, 66, 73, 80, 87, 95,103,111,119,128,137,147,157,167,178,189,200,212,224,236,248,257],
                    [ 33, 34, 34, 35, 38, 42, 47, 50, 55, 61, 66, 73, 80, 87, 95,103,111,119,128,137,147,157,167,178,189,200,212,224,236,248,261,280],
                    [ 38, 38, 38, 39, 43, 47, 52, 56, 61, 67, 73, 80, 87, 95,103,111,120,129,138,148,158,169,180,191,203,215,228,240,253,266,279,292],
                    [ 42, 43, 43, 44, 48, 52, 58, 62, 67, 73, 80, 87, 95,103,111,120,129,138,148,158,169,180,191,203,215,228,240,253,266,279,292,305],
                    [ 47, 48, 48, 49, 53, 58, 64, 68, 73, 80, 87, 95,103,111,120,129,138,148,158,169,180,191,203,216,229,242,256,270,284,299,314,329],
                    [ 53, 53, 53, 54, 59, 64, 70, 74, 80, 87, 95,103,111,120,129,138,148,158,169,181,193,205,218,231,245,259,274,289,305,321,338,355],
                    [ 58, 58, 59, 60, 65, 70, 77, 81, 87, 95,102,110,119,128,137,147,158,169,181,193,206,220,234,248,263,279,295,312,329,347,365,374],
                    [ 64, 64, 65, 65, 71, 77, 84, 88, 95,102,110,118,127,137,147,157,169,181,193,206,220,235,250,265,281,298,316,334,353,372,392,410],
                    [ 70, 70, 71, 72, 77, 84, 91, 95,102,110,118,127,137,147,157,169,181,193,206,220,235,250,266,283,301,319,338,358,378,399,420,427],
                    [ 77, 77, 77, 78, 84, 91, 98,103,110,118,127,136,147,157,168,180,193,206,220,235,250,266,283,301,320,340,360,382,404,427,450,460],
                    [ 83, 83, 84, 84, 91, 98,106,111,118,126,136,146,157,168,180,193,206,220,235,250,266,283,301,320,340,361,383,406,430,455,480,491],
                    [ 90, 91, 91, 92, 98,106,114,119,126,135,146,155,167,178,191,203,216,230,245,260,276,292,309,327,346,366,388,411,435,460,486,501],
                    [ 98, 98, 98, 99,106,114,122,127,135,144,155,165,178,189,202,215,229,244,259,276,293,310,329,348,368,389,412,436,461,487,514,520],
                    [105,106,106,107,114,122,130,136,144,155,166,178,191,203,216,229,244,260,276,293,311,329,349,369,390,413,437,462,488,515,543,570],
                    [113,114,114,115,122,130,139,145,153,165,178,190,203,216,230,244,260,276,293,311,329,349,370,392,415,439,465,492,520,549,578,602],
                    [122,122,122,123,130,139,148,154,162,175,188,201,215,228,242,257,274,291,309,327,346,367,389,412,436,461,488,516,545,575,606,619],
                    [130,130,131,132,139,148,157,164,172,186,199,213,227,241,256,272,290,308,327,346,366,388,410,434,459,486,514,543,573,604,636,666],
                    [139,139,140,141,148,157,167,174,184,197,211,224,239,253,268,285,303,322,341,361,384,406,429,454,480,508,538,569,601,635,670,706],
                    [148,148,149,150,157,167,177,184,195,210,223,238,252,268,283,300,319,339,360,381,404,428,452,478,506,536,567,600,635,671,708,748]
                ])
        
        for image_file in image_files:
            if verbose:
                print(f"\n{'─'*80}")
                print(f"Файл: {os.path.basename(image_file)}")
                print(f"{'─'*80}")
            
            file_results = {
                'filename': os.path.basename(image_file),
                'path': image_file,
                'block_size': block_size,
                'qualities': [],
                'dct': {
                    'compression_ratios': [],
                    'psnr': [],
                    'ssim': [],
                    'mse': [],
                    'mae': [],
                    'times': []
                },
                'hadamard': {
                    'compression_ratios': [],
                    'psnr': [],
                    'ssim': [],
                    'mse': [],
                    'mae': [],
                    'times': []
                }
            }
            
            for quality in qualities:
                test_num += 1
                if verbose:
                    print(f"\n  Тест {test_num}/{total_tests}: Quality={quality}, Block={block_size}")
                
                # Тестируем DCT
                result_dct = test_single_image(
                    image_file,
                    transform_type='dct',
                    quality=quality,
                    block_size=block_size,
                    quant_table=quant_table,
                    output_prefix=f"comprehensive_dct_{os.path.splitext(os.path.basename(image_file))[0]}_q{quality}_b{block_size}",
                    verbose=False
                )
                
                # Тестируем Hadamard
                result_had = test_single_image(
                    image_file,
                    transform_type='hadamard',
                    quality=quality,
                    block_size=block_size,
                    output_prefix=f"comprehensive_had_{os.path.splitext(os.path.basename(image_file))[0]}_q{quality}_b{block_size}",
                    verbose=False
                )
                
                # Сохраняем результаты для файла
                file_results['qualities'].append(quality)
                file_results['dct']['compression_ratios'].append(result_dct['compression_ratio'])
                file_results['dct']['psnr'].append(result_dct['psnr'])
                file_results['dct']['ssim'].append(result_dct['ssim'])
                file_results['dct']['mse'].append(result_dct['mse'])
                file_results['dct']['mae'].append(result_dct['mae'])
                file_results['dct']['times'].append(result_dct['total_time'])
                
                file_results['hadamard']['compression_ratios'].append(result_had['compression_ratio'])
                file_results['hadamard']['psnr'].append(result_had['psnr'])
                file_results['hadamard']['ssim'].append(result_had['ssim'])
                file_results['hadamard']['mse'].append(result_had['mse'])
                file_results['hadamard']['mae'].append(result_had['mae'])
                file_results['hadamard']['times'].append(result_had['total_time'])
                
                # Сохраняем результаты для общего графика
                block_results['dct']['compression_ratios'].append(result_dct['compression_ratio'])
                block_results['dct']['psnr'].append(result_dct['psnr'])
                block_results['dct']['ssim'].append(result_dct['ssim'])
                block_results['dct']['mse'].append(result_dct['mse'])
                block_results['dct']['mae'].append(result_dct['mae'])
                block_results['dct']['times'].append(result_dct['total_time'])
                
                block_results['hadamard']['compression_ratios'].append(result_had['compression_ratio'])
                block_results['hadamard']['psnr'].append(result_had['psnr'])
                block_results['hadamard']['ssim'].append(result_had['ssim'])
                block_results['hadamard']['mse'].append(result_had['mse'])
                block_results['hadamard']['mae'].append(result_had['mae'])
                block_results['hadamard']['times'].append(result_had['total_time'])
            
            block_results['files'].append(file_results)
        
        all_results['block_size_results'][block_size] = block_results
    
    if verbose:
        print(f"\n{'='*80}")
        print("Все тесты завершены!")
        print(f"{'='*80}\n")
    
    return all_results


def plot_comprehensive_results(results, save_path=None, group_by_block_size=True):
    """
    Строит графики результатов комплексного тестирования
    Показывает усредненные результаты по всем файлам в зависимости от качества
    
    Parameters:
    -----------
    results : dict
        Результаты из comprehensive_test
    save_path : str, optional
        Путь для сохранения графиков
    group_by_block_size : bool
        Если True, показывает отдельные графики для каждого размера блока
        Если False, усредняет по всем размерам блоков
    """
    # Проверяем структуру результатов (новая с block_sizes или старая)
    if 'block_size_results' in results:
        # Новая структура с разными размерами блоков
        block_sizes = sorted(results['block_size_results'].keys())
        qualities = sorted(results['qualities'])
        
        if group_by_block_size and len(block_sizes) > 1:
            # Строим отдельные графики для каждого размера блока
            _plot_by_block_size(results, save_path)
        else:
            # Усредняем по всем размерам блоков или показываем один размер
            _plot_averaged(results, results, save_path)
    else:
        # Старая структура (для обратной совместимости)
        if not results.get('files'):
            print("Нет данных для построения графиков")
            return
        qualities = sorted(results['qualities'])
        _plot_averaged(results, results, save_path)


def _plot_by_block_size(results, save_path=None):
    """Строит графики, группируя по размеру блока - все размеры на одних осях"""
    block_sizes = sorted(results['block_size_results'].keys())
    qualities = sorted(results['qualities'])
    
    # Создаем фигуру с несколькими подграфиками
    fig = plt.figure(figsize=(20, 12))
    
    # Создаем оси один раз
    ax1 = plt.subplot(2, 3, 1)
    ax2 = plt.subplot(2, 3, 2)
    ax3 = plt.subplot(2, 3, 3)
    ax4 = plt.subplot(2, 3, 4)
    ax5 = plt.subplot(2, 3, 5)
    ax6 = plt.subplot(2, 3, 6)
    
    # Цвета и стили для разных размеров блоков
    colors_dct = ['blue', 'green', 'red', 'purple', 'brown']
    colors_had = ['orange', 'cyan', 'magenta', 'yellow', 'pink']
    markers = ['o', 's', '^', 'v', 'D']
    
    # Для каждого размера блока собираем данные
    for idx, block_size in enumerate(block_sizes):
        block_result = results['block_size_results'][block_size]
        
        # Усредняем по файлам для каждого качества
        dct_avg = {'compression_ratios': [], 'psnr': [], 'ssim': [], 'mse': [], 'mae': [], 'times': []}
        had_avg = {'compression_ratios': [], 'psnr': [], 'ssim': [], 'mse': [], 'mae': [], 'times': []}
        
        for quality in qualities:
            dct_compression = []
            dct_psnr = []
            dct_ssim = []
            dct_mse = []
            dct_mae = []
            dct_times = []
            
            had_compression = []
            had_psnr = []
            had_ssim = []
            had_mse = []
            had_mae = []
            had_times = []
            
            for file_result in block_result['files']:
                if quality in file_result['qualities']:
                    idx_qual = file_result['qualities'].index(quality)
                    dct_compression.append(file_result['dct']['compression_ratios'][idx_qual])
                    dct_psnr.append(file_result['dct']['psnr'][idx_qual])
                    dct_ssim.append(file_result['dct']['ssim'][idx_qual])
                    dct_mse.append(file_result['dct']['mse'][idx_qual])
                    dct_mae.append(file_result['dct']['mae'][idx_qual])
                    dct_times.append(file_result['dct']['times'][idx_qual])
                    
                    had_compression.append(file_result['hadamard']['compression_ratios'][idx_qual])
                    had_psnr.append(file_result['hadamard']['psnr'][idx_qual])
                    had_ssim.append(file_result['hadamard']['ssim'][idx_qual])
                    had_mse.append(file_result['hadamard']['mse'][idx_qual])
                    had_mae.append(file_result['hadamard']['mae'][idx_qual])
                    had_times.append(file_result['hadamard']['times'][idx_qual])
            
            dct_avg['compression_ratios'].append(np.mean(dct_compression))
            dct_avg['psnr'].append(np.mean(dct_psnr))
            dct_avg['ssim'].append(np.mean(dct_ssim))
            dct_avg['mse'].append(np.mean(dct_mse))
            dct_avg['mae'].append(np.mean(dct_mae))
            dct_avg['times'].append(np.mean(dct_times))
            
            had_avg['compression_ratios'].append(np.mean(had_compression))
            had_avg['psnr'].append(np.mean(had_psnr))
            had_avg['ssim'].append(np.mean(had_ssim))
            had_avg['mse'].append(np.mean(had_mse))
            had_avg['mae'].append(np.mean(had_mae))
            had_avg['times'].append(np.mean(had_times))
        
        color_dct = colors_dct[idx % len(colors_dct)]
        color_had = colors_had[idx % len(colors_had)]
        marker = markers[idx % len(markers)]
        
        # График 1: Степень сжатия
        ax1.plot(qualities, dct_avg['compression_ratios'], 
                marker=marker, linestyle='-', label=f'DCT {block_size}x{block_size}', 
                linewidth=2, markersize=8, color=color_dct, alpha=0.8)
        ax1.plot(qualities, had_avg['compression_ratios'], 
                marker=marker, linestyle='--', label=f'Hadamard {block_size}x{block_size}', 
                linewidth=2, markersize=8, color=color_had, alpha=0.8)
        
        # График 2: PSNR
        ax2.plot(qualities, dct_avg['psnr'], 
                marker=marker, linestyle='-', label=f'DCT {block_size}x{block_size}', 
                linewidth=2, markersize=8, color=color_dct, alpha=0.8)
        ax2.plot(qualities, had_avg['psnr'], 
                marker=marker, linestyle='--', label=f'Hadamard {block_size}x{block_size}', 
                linewidth=2, markersize=8, color=color_had, alpha=0.8)
        
        # График 3: SSIM
        ax3.plot(qualities, dct_avg['ssim'], 
                marker=marker, linestyle='-', label=f'DCT {block_size}x{block_size}', 
                linewidth=2, markersize=8, color=color_dct, alpha=0.8)
        ax3.plot(qualities, had_avg['ssim'], 
                marker=marker, linestyle='--', label=f'Hadamard {block_size}x{block_size}', 
                linewidth=2, markersize=8, color=color_had, alpha=0.8)
        
        # График 4: MSE
        ax4.plot(qualities, dct_avg['mse'], 
                marker=marker, linestyle='-', label=f'DCT {block_size}x{block_size}', 
                linewidth=2, markersize=8, color=color_dct, alpha=0.8)
        ax4.plot(qualities, had_avg['mse'], 
                marker=marker, linestyle='--', label=f'Hadamard {block_size}x{block_size}', 
                linewidth=2, markersize=8, color=color_had, alpha=0.8)
        
        # График 5: MAE
        ax5.plot(qualities, dct_avg['mae'], 
                marker=marker, linestyle='-', label=f'DCT {block_size}x{block_size}', 
                linewidth=2, markersize=8, color=color_dct, alpha=0.8)
        ax5.plot(qualities, had_avg['mae'], 
                marker=marker, linestyle='--', label=f'Hadamard {block_size}x{block_size}', 
                linewidth=2, markersize=8, color=color_had, alpha=0.8)
        
        # График 6: Время сжатия
        ax6.plot(qualities, dct_avg['times'], 
                marker=marker, linestyle='-', label=f'DCT {block_size}x{block_size}', 
                linewidth=2, markersize=8, color=color_dct, alpha=0.8)
        ax6.plot(qualities, had_avg['times'], 
                marker=marker, linestyle='--', label=f'Hadamard {block_size}x{block_size}', 
                linewidth=2, markersize=8, color=color_had, alpha=0.8)
    
    # Настраиваем оси
    ax1.set_xlabel('Качество', fontsize=12)
    ax1.set_ylabel('Коэффициент сжатия', fontsize=12)
    ax1.set_title('Степень сжатия (усреднено по всем файлам)', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=9, loc='best', ncol=2)
    ax1.grid(True, alpha=0.3)
    
    ax2.set_xlabel('Качество', fontsize=12)
    ax2.set_ylabel('PSNR (dB)', fontsize=12)
    ax2.set_title('PSNR (усреднено по всем файлам)', fontsize=13, fontweight='bold')
    ax2.legend(fontsize=9, loc='best', ncol=2)
    ax2.grid(True, alpha=0.3)
    
    ax3.set_xlabel('Качество', fontsize=12)
    ax3.set_ylabel('SSIM', fontsize=12)
    ax3.set_title('SSIM (усреднено по всем файлам)', fontsize=13, fontweight='bold')
    ax3.legend(fontsize=9, loc='best', ncol=2)
    ax3.grid(True, alpha=0.3)
    
    ax4.set_xlabel('Качество', fontsize=12)
    ax4.set_ylabel('MSE', fontsize=12)
    ax4.set_title('MSE (усреднено по всем файлам)', fontsize=13, fontweight='bold')
    ax4.legend(fontsize=9, loc='best', ncol=2)
    ax4.grid(True, alpha=0.3)
    
    ax5.set_xlabel('Качество', fontsize=12)
    ax5.set_ylabel('MAE', fontsize=12)
    ax5.set_title('MAE (усреднено по всем файлам)', fontsize=13, fontweight='bold')
    ax5.legend(fontsize=9, loc='best', ncol=2)
    ax5.grid(True, alpha=0.3)
    
    ax6.set_xlabel('Качество', fontsize=12)
    ax6.set_ylabel('Время (сек)', fontsize=12)
    ax6.set_title('Время кодирования+декодирования (усреднено по всем файлам)', fontsize=13, fontweight='bold')
    ax6.legend(fontsize=9, loc='best', ncol=2)
    ax6.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Графики сохранены в: {save_path}")
    
    plt.show()
    
    # Выводим сводку по размерам блоков
    _print_block_size_summary(results)


def _plot_averaged(results, data, save_path=None):
    """Строит графики с усреднением (старая логика)"""
    if 'block_size_results' in results:
        # Усредняем по всем размерам блоков
        qualities = sorted(results['qualities'])
        block_sizes = sorted(results['block_size_results'].keys())
        
        dct_avg = {'compression_ratios': [], 'psnr': [], 'ssim': [], 'mse': [], 'mae': [], 'times': []}
        had_avg = {'compression_ratios': [], 'psnr': [], 'ssim': [], 'mse': [], 'mae': [], 'times': []}
        
        for quality in qualities:
            dct_compression = []
            dct_psnr = []
            dct_ssim = []
            dct_mse = []
            dct_mae = []
            dct_times = []
            
            had_compression = []
            had_psnr = []
            had_ssim = []
            had_mse = []
            had_mae = []
            had_times = []
            
            for block_size in block_sizes:
                block_result = results['block_size_results'][block_size]
                for file_result in block_result['files']:
                    if quality in file_result['qualities']:
                        idx = file_result['qualities'].index(quality)
                        dct_compression.append(file_result['dct']['compression_ratios'][idx])
                        dct_psnr.append(file_result['dct']['psnr'][idx])
                        dct_ssim.append(file_result['dct']['ssim'][idx])
                        dct_mse.append(file_result['dct']['mse'][idx])
                        dct_mae.append(file_result['dct']['mae'][idx])
                        dct_times.append(file_result['dct']['times'][idx])
                        
                        had_compression.append(file_result['hadamard']['compression_ratios'][idx])
                        had_psnr.append(file_result['hadamard']['psnr'][idx])
                        had_ssim.append(file_result['hadamard']['ssim'][idx])
                        had_mse.append(file_result['hadamard']['mse'][idx])
                        had_mae.append(file_result['hadamard']['mae'][idx])
                        had_times.append(file_result['hadamard']['times'][idx])
            
            dct_avg['compression_ratios'].append(np.mean(dct_compression))
            dct_avg['psnr'].append(np.mean(dct_psnr))
            dct_avg['ssim'].append(np.mean(dct_ssim))
            dct_avg['mse'].append(np.mean(dct_mse))
            dct_avg['mae'].append(np.mean(dct_mae))
            dct_avg['times'].append(np.mean(dct_times))
            
            had_avg['compression_ratios'].append(np.mean(had_compression))
            had_avg['psnr'].append(np.mean(had_psnr))
            had_avg['ssim'].append(np.mean(had_ssim))
            had_avg['mse'].append(np.mean(had_mse))
            had_avg['mae'].append(np.mean(had_mae))
            had_avg['times'].append(np.mean(had_times))
    else:
        # Старая структура
        qualities = sorted(data['qualities'])
        
        dct_avg = {'compression_ratios': [], 'psnr': [], 'ssim': [], 'mse': [], 'mae': [], 'times': []}
        had_avg = {'compression_ratios': [], 'psnr': [], 'ssim': [], 'mse': [], 'mae': [], 'times': []}
        
        for quality in qualities:
            dct_compression = []
            dct_psnr = []
            dct_ssim = []
            dct_mse = []
            dct_mae = []
            dct_times = []
            
            had_compression = []
            had_psnr = []
            had_ssim = []
            had_mse = []
            had_mae = []
            had_times = []
            
            for file_result in data['files']:
                if quality in file_result['qualities']:
                    idx = file_result['qualities'].index(quality)
                    dct_compression.append(file_result['dct']['compression_ratios'][idx])
                    dct_psnr.append(file_result['dct']['psnr'][idx])
                    dct_ssim.append(file_result['dct']['ssim'][idx])
                    dct_mse.append(file_result['dct']['mse'][idx])
                    dct_mae.append(file_result['dct']['mae'][idx])
                    dct_times.append(file_result['dct']['times'][idx])
                    
                    had_compression.append(file_result['hadamard']['compression_ratios'][idx])
                    had_psnr.append(file_result['hadamard']['psnr'][idx])
                    had_ssim.append(file_result['hadamard']['ssim'][idx])
                    had_mse.append(file_result['hadamard']['mse'][idx])
                    had_mae.append(file_result['hadamard']['mae'][idx])
                    had_times.append(file_result['hadamard']['times'][idx])
            
            dct_avg['compression_ratios'].append(np.mean(dct_compression))
            dct_avg['psnr'].append(np.mean(dct_psnr))
            dct_avg['ssim'].append(np.mean(dct_ssim))
            dct_avg['mse'].append(np.mean(dct_mse))
            dct_avg['mae'].append(np.mean(dct_mae))
            dct_avg['times'].append(np.mean(dct_times))
            
            had_avg['compression_ratios'].append(np.mean(had_compression))
            had_avg['psnr'].append(np.mean(had_psnr))
            had_avg['ssim'].append(np.mean(had_ssim))
            had_avg['mse'].append(np.mean(had_mse))
            had_avg['mae'].append(np.mean(had_mae))
            had_avg['times'].append(np.mean(had_times))
    
    # Создаем фигуру с несколькими подграфиками
    fig = plt.figure(figsize=(20, 12))
    
    # График 1: Степень сжатия
    ax1 = plt.subplot(2, 3, 1)
    ax1.plot(qualities, dct_avg['compression_ratios'], 
            'o-', label='DCT', linewidth=3, markersize=10, color='blue', alpha=0.8)
    ax1.plot(qualities, had_avg['compression_ratios'], 
            's--', label='Hadamard', linewidth=3, markersize=10, color='orange', alpha=0.8)
    ax1.set_xlabel('Качество', fontsize=12)
    ax1.set_ylabel('Коэффициент сжатия', fontsize=12)
    ax1.set_title('Степень сжатия (усреднено по всем файлам)', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=11, loc='best')
    ax1.grid(True, alpha=0.3)
    
    # График 2: PSNR
    ax2 = plt.subplot(2, 3, 2)
    ax2.plot(qualities, dct_avg['psnr'], 
            'o-', label='DCT', linewidth=3, markersize=10, color='blue', alpha=0.8)
    ax2.plot(qualities, had_avg['psnr'], 
            's--', label='Hadamard', linewidth=3, markersize=10, color='orange', alpha=0.8)
    ax2.set_xlabel('Качество', fontsize=12)
    ax2.set_ylabel('PSNR (dB)', fontsize=12)
    ax2.set_title('PSNR (усреднено по всем файлам)', fontsize=13, fontweight='bold')
    ax2.legend(fontsize=11, loc='best')
    ax2.grid(True, alpha=0.3)
    
    # График 3: SSIM
    ax3 = plt.subplot(2, 3, 3)
    ax3.plot(qualities, dct_avg['ssim'], 
            'o-', label='DCT', linewidth=3, markersize=10, color='blue', alpha=0.8)
    ax3.plot(qualities, had_avg['ssim'], 
            's--', label='Hadamard', linewidth=3, markersize=10, color='orange', alpha=0.8)
    ax3.set_xlabel('Качество', fontsize=12)
    ax3.set_ylabel('SSIM', fontsize=12)
    ax3.set_title('SSIM (усреднено по всем файлам)', fontsize=13, fontweight='bold')
    ax3.legend(fontsize=11, loc='best')
    ax3.grid(True, alpha=0.3)
    
    # График 4: MSE
    ax4 = plt.subplot(2, 3, 4)
    ax4.plot(qualities, dct_avg['mse'], 
            'o-', label='DCT', linewidth=3, markersize=10, color='blue', alpha=0.8)
    ax4.plot(qualities, had_avg['mse'], 
            's--', label='Hadamard', linewidth=3, markersize=10, color='orange', alpha=0.8)
    ax4.set_xlabel('Качество', fontsize=12)
    ax4.set_ylabel('MSE', fontsize=12)
    ax4.set_title('MSE (усреднено по всем файлам)', fontsize=13, fontweight='bold')
    ax4.legend(fontsize=11, loc='best')
    ax4.grid(True, alpha=0.3)
    
    # График 5: MAE
    ax5 = plt.subplot(2, 3, 5)
    ax5.plot(qualities, dct_avg['mae'], 
            'o-', label='DCT', linewidth=3, markersize=10, color='blue', alpha=0.8)
    ax5.plot(qualities, had_avg['mae'], 
            's--', label='Hadamard', linewidth=3, markersize=10, color='orange', alpha=0.8)
    ax5.set_xlabel('Качество', fontsize=12)
    ax5.set_ylabel('MAE', fontsize=12)
    ax5.set_title('MAE (усреднено по всем файлам)', fontsize=13, fontweight='bold')
    ax5.legend(fontsize=11, loc='best')
    ax5.grid(True, alpha=0.3)
    
    # График 6: Время сжатия
    ax6 = plt.subplot(2, 3, 6)
    ax6.plot(qualities, dct_avg['times'], 
            'o-', label='DCT', linewidth=3, markersize=10, color='blue', alpha=0.8)
    ax6.plot(qualities, had_avg['times'], 
            's--', label='Hadamard', linewidth=3, markersize=10, color='orange', alpha=0.8)
    ax6.set_xlabel('Качество', fontsize=12)
    ax6.set_ylabel('Время (сек)', fontsize=12)
    ax6.set_title('Время кодирования+декодирования (усреднено по всем файлам)', fontsize=13, fontweight='bold')
    ax6.legend(fontsize=11, loc='best')
    ax6.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Графики сохранены в: {save_path}")
    
    plt.show()
    
    # Выводим сводку
    if 'block_size_results' in results:
        _print_block_size_summary(results)
    else:
        _print_summary(data)


def _print_block_size_summary(results):
    """Выводит сводку по размерам блоков"""
    print(f"\n{'='*80}")
    print("СРЕДНИЕ ЗНАЧЕНИЯ ПО РАЗМЕРАМ БЛОКОВ")
    print(f"{'='*80}")
    
    block_sizes = sorted(results['block_size_results'].keys())
    
    for block_size in block_sizes:
        block_result = results['block_size_results'][block_size]
        print(f"\nРазмер блока: {block_size}x{block_size}")
        print(f"{'Метрика':<20} {'DCT':<25} {'Hadamard':<25} {'Разница':<20}")
        print("-" * 90)
        
        metrics = [
            ('Сжатие (x)', 'compression_ratios', 'больше'),
            ('PSNR (dB)', 'psnr', 'больше'),
            ('SSIM', 'ssim', 'больше'),
            ('MSE', 'mse', 'меньше'),
            ('MAE', 'mae', 'меньше'),
            ('Время (сек)', 'times', 'меньше'),
        ]
        
        for name, key, better in metrics:
            dct_vals = block_result['dct'][key]
            had_vals = block_result['hadamard'][key]
            dct_mean = np.mean(dct_vals)
            had_mean = np.mean(had_vals)
            diff = had_mean - dct_mean
            
            if better == 'меньше':
                winner = 'DCT' if dct_mean < had_mean else 'Hadamard'
            else:
                winner = 'DCT' if dct_mean > had_mean else 'Hadamard'
            
            print(f"{name:<20} {dct_mean:<25.4f} {had_mean:<25.4f} {diff:<20.4f} ({winner})")
    
    print(f"{'='*80}\n")


def _print_summary(data):
    """Выводит сводку (старая версия)"""
    print(f"\n{'='*80}")
    print("СРЕДНИЕ ЗНАЧЕНИЯ ПО ВСЕМ ФАЙЛАМ И КАЧЕСТВАМ")
    print(f"{'='*80}")
    print(f"{'Метрика':<20} {'DCT':<25} {'Hadamard':<25} {'Разница':<20}")
    print("-" * 90)
    
    metrics = [
        ('Сжатие (x)', 'compression_ratios', 'больше'),
        ('PSNR (dB)', 'psnr', 'больше'),
        ('SSIM', 'ssim', 'больше'),
        ('MSE', 'mse', 'меньше'),
        ('MAE', 'mae', 'меньше'),
        ('Время (сек)', 'times', 'меньше'),
    ]
    
    for name, key, better in metrics:
        dct_vals = data['dct'][key]
        had_vals = data['hadamard'][key]
        dct_mean = np.mean(dct_vals)
        had_mean = np.mean(had_vals)
        diff = had_mean - dct_mean
        
        if better == 'меньше':
            winner = 'DCT' if dct_mean < had_mean else 'Hadamard'
        else:
            winner = 'DCT' if dct_mean > had_mean else 'Hadamard'
        
        print(f"{name:<20} {dct_mean:<25.4f} {had_mean:<25.4f} {diff:<20.4f} ({winner})")
    
    print(f"{'='*80}\n")

