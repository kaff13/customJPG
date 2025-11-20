import numpy as np
import time
from PIL import Image
import matplotlib.pyplot as plt
from scipy.fftpack import dct, idct
from scipy.linalg import hadamard
from skimage.metrics import structural_similarity as ssim_skimage

# Вспомогательные функции
def rgb_to_ycbcr(img):
    img = img.astype(np.float32)
    Y  = 0.299*img[:,:,0] + 0.587*img[:,:,1] + 0.114*img[:,:,2]
    Cb = -0.1687*img[:,:,0] - 0.3313*img[:,:,1] + 0.5*img[:,:,2] + 128
    Cr = 0.5*img[:,:,0] - 0.4187*img[:,:,1] - 0.0813*img[:,:,2] + 128
    return Y, Cb, Cr

def ycbcr_to_rgb(Y, Cb, Cr):
    R = Y + 1.402*(Cr-128)
    G = Y - 0.34414*(Cb-128) - 0.71414*(Cr-128)
    S = Y + 1.772*(Cb-128)
    img = np.stack([R,G,S],axis=2)
    return np.clip(img,0,255).astype(np.uint8)

def mse(img1, img2):
    """Mean Squared Error"""
    return np.mean((img1.astype(np.float32) - img2.astype(np.float32)) ** 2)

def mae(img1, img2):
    """Mean Absolute Error"""
    return np.mean(np.abs(img1.astype(np.float32) - img2.astype(np.float32)))

def psnr(img1, img2):
    """Peak Signal-to-Noise Ratio"""
    mse_val = mse(img1, img2)
    if mse_val == 0:
        return 99
    return 10*np.log10((255**2)/mse_val)

def ssim(img1, img2, window_size=11, k1=0.01, k2=0.03, L=255):
    """
    Structural Similarity Index (SSIM) using scikit-image library
    
    Parameters:
    - window_size: размер окна для локального сравнения (не используется, оставлен для совместимости)
    - k1, k2: константы для стабильности (не используются, оставлены для совместимости)
    - L: динамический диапазон (255 для uint8)
    
    Returns:
    - SSIM значение от 0 до 1 (1 = идентичные изображения)
    """
    # Убеждаемся, что изображения имеют одинаковую форму
    if img1.shape != img2.shape:
        raise ValueError(f"Изображения должны иметь одинаковую форму: {img1.shape} vs {img2.shape}")
    
    # Определяем, является ли изображение цветным
    if len(img1.shape) == 3:
        # Цветное изображение: используем channel_axis=2 (для версий scikit-image >= 0.19)
        # Для старых версий можно использовать multichannel=True
        try:
            return ssim_skimage(img1, img2, channel_axis=2, data_range=L)
        except TypeError:
            # Fallback для старых версий scikit-image
            return ssim_skimage(img1, img2, multichannel=True, data_range=L)
    else:
        # Серое изображение
        return ssim_skimage(img1, img2, data_range=L)


# Класс JPG

class JPG:

    def __init__(self, block_size=8, quant_table=None, transform=None,
                 itransform=None, quality=100):
        self.block_size = block_size
        self.quality = quality
        
        # Используем hadamard по умолчанию, если не указано
        if transform is None:
            H = hadamard(block_size) / np.sqrt(block_size)
            self.transform = lambda block: H @ block @ H.T
            self.itransform = lambda block: H.T @ block @ H
        else:
            self.transform = transform
            self.itransform = itransform
            
        self.quant_table = quant_table if quant_table is not None else np.array([
            [16,11,10,16,24,40,51,61],
            [12,12,14,19,26,58,60,55],
            [14,13,16,24,40,57,69,56],
            [14,17,22,29,51,87,80,62],
            [18,22,37,56,68,109,103,77],
            [24,35,55,64,81,104,113,92],
            [49,64,78,87,103,121,120,101],
            [72,92,95,98,112,100,103,99],
        ])

    def zigzag_scan(self, block):
        """Сканирование блока зигзагом"""
        n = block.shape[0]
        result = []
        i, j = 0, 0
        direction = 1  # 1 = вверх-вправо, -1 = вниз-влево
        
        for _ in range(n * n):
            result.append(block[i, j])
            if direction == 1:
                if j == n - 1:
                    i += 1
                    direction = -1
                elif i == 0:
                    j += 1
                    direction = -1
                else:
                    i -= 1
                    j += 1
            else:
                if i == n - 1:
                    j += 1
                    direction = 1
                elif j == 0:
                    i += 1
                    direction = 1
                else:
                    i += 1
                    j -= 1
        return np.array(result)

    def zigzag_unscan(self, arr, n):
        """Восстановление блока из зигзаг-последовательности"""
        block = np.zeros((n, n), dtype=arr.dtype)
        i, j = 0, 0
        direction = 1
        idx = 0
        
        for _ in range(n * n):
            block[i, j] = arr[idx]
            idx += 1
            if direction == 1:
                if j == n - 1:
                    i += 1
                    direction = -1
                elif i == 0:
                    j += 1
                    direction = -1
                else:
                    i -= 1
                    j += 1
            else:
                if i == n - 1:
                    j += 1
                    direction = 1
                elif j == 0:
                    i += 1
                    direction = 1
                else:
                    i += 1
                    j -= 1
        return block

    def rle_encode(self, arr):
        """RLE кодирование"""
        if len(arr) == 0:
            return []
        result = []
        count = 1
        for i in range(1, len(arr)):
            if arr[i] == arr[i-1] and count < 255:
                count += 1
            else:
                result.extend([count, arr[i-1]])
                count = 1
        result.extend([count, arr[-1]])
        return np.array(result, dtype=np.int16)

    def rle_decode(self, encoded):
        """RLE декодирование"""
        if len(encoded) == 0:
            return np.array([])
        result = []
        for i in range(0, len(encoded), 2):
            count = encoded[i]
            value = encoded[i+1]
            result.extend([value] * count)
        return np.array(result)

    def process_channel(self, channel, Q):
        """Обработка одного канала: блоки, преобразование, квантование, зигзаг, RLE"""
        h, w = channel.shape
        pad_h = (self.block_size - (h % self.block_size)) % self.block_size
        pad_w = (self.block_size - (w % self.block_size)) % self.block_size
        
        img_p = np.pad(channel, ((0, pad_h), (0, pad_w)), mode='edge').astype(np.float32)
        H2, W2 = img_p.shape
        
        all_zigzag = []
        block_info = {'h': h, 'w': w, 'H2': H2, 'W2': W2, 'num_blocks': 0}
        
        for y in range(0, H2, self.block_size):
            for x in range(0, W2, self.block_size):
                block = img_p[y:y+self.block_size, x:x+self.block_size]
                block_shift = block - 128.0
                
                # Применяем преобразование
                coeff = self.transform(block_shift)
                
                # Квантуем
                quantized = np.round(coeff / Q).astype(np.int16)
                
                # Зигзаг-сканирование
                zigzag = self.zigzag_scan(quantized)
                
                all_zigzag.append(zigzag)
                block_info['num_blocks'] += 1
        
        # Объединяем все зигзаг-последовательности в один массив
        all_zigzag_flat = np.concatenate(all_zigzag)
        
        # Применяем RLE только если это уменьшает размер
        rle = self.rle_encode(all_zigzag_flat)
        if len(rle) < len(all_zigzag_flat):
            # RLE эффективен - используем его
            return rle, block_info, True
        else:
            # RLE не эффективен - сохраняем исходные данные
            return all_zigzag_flat, block_info, False

    def reconstruct_channel(self, channel_data, block_info, Q, use_rle):
        """Восстановление канала из закодированных данных"""
        h, w = block_info['h'], block_info['w']
        H2, W2 = block_info['H2'], block_info['W2']
        num_blocks = block_info['num_blocks']
        block_size_sq = self.block_size * self.block_size
        
        # Декодируем RLE если нужно
        if use_rle:
            all_zigzag = self.rle_decode(channel_data)
        else:
            all_zigzag = channel_data
        
        # Разбиваем обратно на блоки
        img_reconstructed = np.zeros((H2, W2), dtype=np.float32)
        
        for block_idx in range(num_blocks):
            start_idx = block_idx * block_size_sq
            end_idx = start_idx + block_size_sq
            zigzag = all_zigzag[start_idx:end_idx]
            
            # Вычисляем координаты блока
            blocks_per_row = W2 // self.block_size
            y = (block_idx // blocks_per_row) * self.block_size
            x = (block_idx % blocks_per_row) * self.block_size
            
            # Восстановление блока из зигзага
            quantized = self.zigzag_unscan(zigzag, self.block_size)
            
            # Обратная квантация
            coeff = quantized.astype(np.float32) * Q
            
            # Обратное преобразование
            block_shift = self.itransform(coeff)
            block = block_shift + 128.0
            
            img_reconstructed[y:y+self.block_size, x:x+self.block_size] = block
        
        return img_reconstructed[:h, :w]

    def encode(self, input_path, output_path="custom.jpg"):
        """Кодирование изображения в собственный бинарный формат"""
        img = np.array(Image.open(input_path).convert("RGB"))
        Y, Cb, Cr = rgb_to_ycbcr(img)
        
        Q = self.quant_table * (100.0 / self.quality)
        
        # Обрабатываем каждый канал
        Y_data, Y_info, Y_use_rle = self.process_channel(Y, Q)
        Cb_data, Cb_info, Cb_use_rle = self.process_channel(Cb, Q)
        Cr_data, Cr_info, Cr_use_rle = self.process_channel(Cr, Q)
        
        # Записываем в собственный бинарный формат
        with open(output_path, 'wb') as f:
            # Заголовок файла
            # Магическое число для идентификации формата: "CJPG" (Custom JPG)
            f.write(b'CJPG')
            
            # Версия формата
            f.write(bytes([1]))
            
            # Параметры
            f.write(bytes([self.block_size]))
            f.write(bytes([min(255, int(self.quality))]))
            
            # Размеры изображения (uint32)
            f.write(np.uint32(Y_info['h']).tobytes())
            f.write(np.uint32(Y_info['w']).tobytes())
            f.write(np.uint32(Y_info['H2']).tobytes())
            f.write(np.uint32(Y_info['W2']).tobytes())
            
            # Количество блоков для каждого канала (uint32)
            f.write(np.uint32(Y_info['num_blocks']).tobytes())
            f.write(np.uint32(Cb_info['num_blocks']).tobytes())
            f.write(np.uint32(Cr_info['num_blocks']).tobytes())
            
            # Флаги использования RLE (по 1 байту на канал)
            f.write(bytes([1 if Y_use_rle else 0]))
            f.write(bytes([1 if Cb_use_rle else 0]))
            f.write(bytes([1 if Cr_use_rle else 0]))
            
            # Сохраняем таблицу квантования (8x8 = 64 значения int16)
            quant_table_flat = self.quant_table.flatten().astype(np.int16)
            quant_table_flat.tofile(f)
            
            # Размеры данных для каждого канала в int16 элементах (uint32)
            f.write(np.uint32(len(Y_data)).tobytes())
            f.write(np.uint32(len(Cb_data)).tobytes())
            f.write(np.uint32(len(Cr_data)).tobytes())
            
            # Записываем данные каналов (RLE уже применено в process_channel)
            Y_data.astype(np.int16).tofile(f)
            Cb_data.astype(np.int16).tofile(f)
            Cr_data.astype(np.int16).tofile(f)
        
        print(f"Изображение закодировано и сохранено в {output_path}")

    def decode(self, input_path, output_path="decoded.png"):
        """Декодирование изображения из собственного бинарного формата"""
        with open(input_path, 'rb') as f:
            # Читаем заголовок
            magic = f.read(4)
            if magic != b'CJPG':
                raise ValueError(f"Неверный формат файла. Ожидается 'CJPG', получено: {magic}")
            
            # Версия формата
            version = ord(f.read(1))
            
            # Параметры
            block_size = ord(f.read(1))
            quality = ord(f.read(1))
            
            # Размеры изображения
            h = np.frombuffer(f.read(4), dtype=np.uint32)[0]
            w = np.frombuffer(f.read(4), dtype=np.uint32)[0]
            H2 = np.frombuffer(f.read(4), dtype=np.uint32)[0]
            W2 = np.frombuffer(f.read(4), dtype=np.uint32)[0]
            
            # Количество блоков
            Y_num_blocks = np.frombuffer(f.read(4), dtype=np.uint32)[0]
            Cb_num_blocks = np.frombuffer(f.read(4), dtype=np.uint32)[0]
            Cr_num_blocks = np.frombuffer(f.read(4), dtype=np.uint32)[0]
            
            # Флаги RLE
            Y_use_rle = ord(f.read(1)) != 0
            Cb_use_rle = ord(f.read(1)) != 0
            Cr_use_rle = ord(f.read(1)) != 0
            
            # Читаем таблицу квантования (8x8 = 64 значения int16)
            quant_table_flat = np.frombuffer(f.read(64 * 2), dtype=np.int16)
            quant_table = quant_table_flat.reshape((8, 8)).astype(np.float32)
            self.quant_table = quant_table
            
            # Размеры данных
            Y_data_size = np.frombuffer(f.read(4), dtype=np.uint32)[0]
            Cb_data_size = np.frombuffer(f.read(4), dtype=np.uint32)[0]
            Cr_data_size = np.frombuffer(f.read(4), dtype=np.uint32)[0]
            
            # Читаем данные каналов
            Y_data = np.frombuffer(f.read(Y_data_size * 2), dtype=np.int16)
            Cb_data = np.frombuffer(f.read(Cb_data_size * 2), dtype=np.int16)
            Cr_data = np.frombuffer(f.read(Cr_data_size * 2), dtype=np.int16)
        
        # Обновляем block_size если он отличается
        if block_size != self.block_size:
            self.block_size = block_size
            # Пересоздаем transform если нужно
            if self.transform is None or hasattr(self, '_default_transform'):
                from scipy.linalg import hadamard
                H = hadamard(block_size) / np.sqrt(block_size)
                self.transform = lambda block: H @ block @ H.T
                self.itransform = lambda block: H.T @ block @ H
        
        # Восстанавливаем параметры
        Q = self.quant_table * (100.0 / quality)
        
        # Создаем block_info для каждого канала
        Y_info = {'h': h, 'w': w, 'H2': H2, 'W2': W2, 'num_blocks': Y_num_blocks}
        Cb_info = {'h': h, 'w': w, 'H2': H2, 'W2': W2, 'num_blocks': Cb_num_blocks}
        Cr_info = {'h': h, 'w': w, 'H2': H2, 'W2': W2, 'num_blocks': Cr_num_blocks}
        
        # Восстанавливаем каналы
        Y = self.reconstruct_channel(Y_data, Y_info, Q, Y_use_rle)
        Cb = self.reconstruct_channel(Cb_data, Cb_info, Q, Cb_use_rle)
        Cr = self.reconstruct_channel(Cr_data, Cr_info, Q, Cr_use_rle)
        
        # Конвертируем обратно в RGB
        img = ycbcr_to_rgb(Y, Cb, Cr)
        
        # Сохраняем
        Image.fromarray(img).save(output_path)
        print(f"Изображение декодировано и сохранено в {output_path}")
        
        return img