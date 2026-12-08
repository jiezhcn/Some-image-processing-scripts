#!/usr/bin/env python3
"""
星光图片混淆/解混淆工具 (Grimenc)
参考: https://gascy37.github.io/grimenc/
      https://github.com/Gascy37/grimenc

用法:
  # 混淆(加密)图片
  python py1.py encrypt input.png -o output.png

  # 混淆(加密)图片并增强绿色
  python py1.py encrypt input.png --green -o output.png

  # 混淆(加密)图片并指定强度
  python py1.py encrypt input.png --strength 1.5 --green -o output.png

  # 解混淆(解密)图片
  python py1.py decrypt output.png -o restored.png

  # 解混淆(解密)图片并减弱绿色
  python py1.py decrypt output.png --reduce-green -o restored.png

  # 解混淆(解密)图片并指定强度
  python py1.py decrypt output.png --strength 1.5 --reduce-green -o restored.png

依赖: pip install Pillow numpy

 --strength ：混淆/解混淆强度（0.0 / 0.5 / 1.0 / 1.5 / 2.0，默认1.0）

 --green ：混淆时增强绿色（对应网页的"绿图"选项）

 --reduce-green ：解混淆时减弱绿色效果

 --format ：输出格式（png/jpeg，默认png）

 --quality ：JPEG质量（默认95）
"""

import argparse
import math
import numpy as np
from PIL import Image


# ============================================================
# Gilbert 空间填充曲线 (完全按照原始TypeScript源码实现)
# ============================================================
def gilbert2d_iterative(width, height):
    """生成Gilbert空间填充曲线路径坐标列表
    
    返回: list of [x, y] 坐标, 长度为 width * height
    """
    coordinates = []
    stack = []
    
    if width >= height:
        stack.append({'x': 0, 'y': 0, 'ax': width, 'ay': 0, 'bx': 0, 'by': height})
    else:
        stack.append({'x': 0, 'y': 0, 'ax': 0, 'ay': height, 'bx': width, 'by': 0})
    
    while stack:
        item = stack.pop()
        x, y, ax, ay, bx, by = item['x'], item['y'], item['ax'], item['ay'], item['bx'], item['by']
        
        w = abs(ax + ay)
        h = abs(bx + by)
        
        dax = 1 if ax > 0 else (-1 if ax < 0 else 0)
        day = 1 if ay > 0 else (-1 if ay < 0 else 0)
        dbx = 1 if bx > 0 else (-1 if bx < 0 else 0)
        dby = 1 if by > 0 else (-1 if by < 0 else 0)
        
        if h == 1:
            cur_x, cur_y = x, y
            for _ in range(w):
                coordinates.append([cur_x, cur_y])
                cur_x += dax
                cur_y += day
            continue
        
        if w == 1:
            cur_x, cur_y = x, y
            for _ in range(h):
                coordinates.append([cur_x, cur_y])
                cur_x += dbx
                cur_y += dby
            continue
        
        ax2 = ax // 2
        ay2 = ay // 2
        bx2 = bx // 2
        by2 = by // 2
        
        w2 = abs(ax2 + ay2)
        h2 = abs(bx2 + by2)
        
        if 2 * w > 3 * h:
            if (w2 % 2 == 1) and (w > 2):
                ax2 += dax
                ay2 += day
            
            stack.append({'x': x + ax2, 'y': y + ay2, 'ax': ax - ax2, 'ay': ay - ay2, 'bx': bx, 'by': by})
            stack.append({'x': x, 'y': y, 'ax': ax2, 'ay': ay2, 'bx': bx, 'by': by})
        else:
            if (h2 % 2 == 1) and (h > 2):
                bx2 += dbx
                by2 += dby
            
            stack.append({
                'x': x + (ax - dax) + (bx2 - dbx),
                'y': y + (ay - day) + (by2 - dby),
                'ax': -bx2, 'ay': -by2,
                'bx': -(ax - ax2), 'by': -(ay - ay2)
            })
            stack.append({
                'x': x + bx2, 'y': y + by2,
                'ax': ax, 'ay': ay,
                'bx': bx - bx2, 'by': by - by2
            })
            stack.append({
                'x': x, 'y': y,
                'ax': bx2, 'ay': by2,
                'bx': ax2, 'by': ay2
            })
    
    return coordinates


# ============================================================
# RGB -> HSL 转换 (向量化版本，完全按照原始TypeScript源码逻辑)
# ============================================================
def _rgb_to_hsl_vec(r, g, b):
    """向量化RGB->HSL转换
    
    返回: h(0-360), s(0-100), l(0-100) 均为numpy数组
    """
    r1 = r.astype(np.float64) / 255.0
    g1 = g.astype(np.float64) / 255.0
    b1 = b.astype(np.float64) / 255.0
    
    max_c = np.maximum(np.maximum(r1, g1), b1)
    min_c = np.minimum(np.minimum(r1, g1), b1)
    
    l = (max_c + min_c) / 2.0
    
    h = np.zeros_like(l)
    s = np.zeros_like(l)
    
    mask_color = max_c != min_c
    
    if np.any(mask_color):
        d = np.zeros_like(l)
        d[mask_color] = max_c[mask_color] - min_c[mask_color]
        
        # Saturation
        s[mask_color] = np.where(
            l[mask_color] > 0.5,
            d[mask_color] / (2.0 - max_c[mask_color] - min_c[mask_color]),
            d[mask_color] / (max_c[mask_color] + min_c[mask_color])
        )
        
        # Hue (in range [0, 6) like TypeScript)
        # Red is max
        mask_r = (max_c == r1) & mask_color
        h[mask_r] = ((g1[mask_r] - b1[mask_r]) / d[mask_r] + 
                     np.where(g1[mask_r] < b1[mask_r], 6.0, 0.0))
        
        # Green is max
        mask_g = (max_c == g1) & mask_color
        h[mask_g] = (b1[mask_g] - r1[mask_g]) / d[mask_g] + 2.0
        
        # Blue is max
        mask_b = (max_c == b1) & mask_color
        h[mask_b] = (r1[mask_b] - g1[mask_b]) / d[mask_b] + 4.0
        
        # Divide by 6 then multiply by 360 (same as h /= 6; h * 360 in JS)
        h = (h / 6.0) * 360.0
    
    s = s * 100.0
    l = l * 100.0
    
    return h, s, l


# ============================================================
# 绿色调整 (向量化版本，完全按照原始TypeScript源码实现)
# ============================================================
def adjust_green_color(img_array, enhance=True):
    """调整绿色像素 (向量化版本)
    
    Args:
        img_array: numpy array, shape (H, W, 4) RGBA, float64
        enhance: True=增强绿色(混淆时), False=减弱绿色(解混淆时)
    
    Returns:
        处理后的numpy array (copy)
    """
    result = img_array.copy()
    r = result[:, :, 0]
    g = result[:, :, 1]
    b = result[:, :, 2]
    
    h, s, l = _rgb_to_hsl_vec(r, g, b)
    
    # 判断绿色像素: 75<=h<=165, s>8, 10<l<90
    is_green = (h >= 75) & (h <= 165) & (s > 8) & (l > 10) & (l < 90)
    
    if not np.any(is_green):
        return result
    
    if enhance:
        # 增强绿色 (encrypt: adjustGreenColor(data, true))
        s_clipped = np.minimum(s, 70.0)
        green_factor = 1.0 + (s_clipped / 100.0) * 0.6
        red_blue_factor = np.maximum(0.7, 1.0 - (s_clipped / 100.0) * 0.3)
        
        new_g = np.minimum(255.0, np.round(g * green_factor))
        new_r = np.maximum(0.0, np.round(r * red_blue_factor))
        new_b = np.maximum(0.0, np.round(b * red_blue_factor))
    else:
        # 减弱绿色 (decrypt: adjustGreenColor(data, false))
        s_clipped = np.minimum(s, 80.0)
        green_factor = np.maximum(0.5, 1.0 - (s_clipped / 100.0) * 0.5)
        red_blue_factor = np.minimum(1.3, 1.0 + (s_clipped / 100.0) * 0.3)
        
        new_g = np.maximum(0.0, np.round(g * green_factor))
        new_r = np.minimum(255.0, np.round(r * red_blue_factor))
        new_b = np.minimum(255.0, np.round(b * red_blue_factor))
    
    # 只修改绿色像素
    result[:, :, 1][is_green] = new_g[is_green]
    result[:, :, 0][is_green] = new_r[is_green]
    result[:, :, 2][is_green] = new_b[is_green]
    
    return result


# ============================================================
# 图片混淆(加密)
# ============================================================
def encrypt_image(img_path, output_path, strength=1.0, green=False, 
                  fmt='png', quality=95):
    """混淆(加密)图片
    
    算法步骤:
    1. 加载图片
    2. (可选)增强绿色像素
    3. 生成Gilbert空间填充曲线
    4. 按曲线顺序偏移像素位置
    5. 保存图片
    """
    # 加载图片
    img = Image.open(img_path).convert('RGBA')
    w, h = img.size
    
    # 转为numpy数组 (H, W, 4)
    arr = np.asarray(img).astype(np.float64)
    
    # 步骤2: 增强绿色
    if green:
        arr = adjust_green_color(arr, enhance=True)
    
    # 步骤3: 生成Gilbert曲线
    curve = gilbert2d_iterative(w, h)
    total_pixels = w * h
    
    # 步骤4: 计算偏移量 (使用黄金分割比)
    offset = round(strength * (math.sqrt(5) - 1) / 2 * total_pixels)
    
    # 创建输出数组
    result = np.zeros_like(arr)
    
    # 按曲线顺序偏移像素
    for i in range(total_pixels):
        old_pos = curve[i]  # [x, y]
        new_pos = curve[(i + offset) % total_pixels]  # [x, y]
        
        # 复制像素从 old_pos 到 new_pos
        result[new_pos[1], new_pos[0]] = arr[old_pos[1], old_pos[0]]
    
    # 保存图片
    if fmt == 'jpeg':
        # JPEG不支持透明通道，转为RGB
        result_uint8 = np.clip(result, 0, 255).astype(np.uint8)
        out_img = Image.fromarray(result_uint8[:, :, :3], 'RGB')
        out_img.save(output_path, 'JPEG', quality=quality)
    else:
        # PNG支持透明通道
        result_uint8 = np.clip(result, 0, 255).astype(np.uint8)
        out_img = Image.fromarray(result_uint8, 'RGBA')
        out_img.save(output_path, 'PNG')
    
    print(f"混淆完成: {output_path}")
    print(f"  图片尺寸: {w}x{h}")
    print(f"  混淆强度: {strength}")
    print(f"  绿色增强: {'是' if green else '否'}")
    print(f"  像素偏移量: {offset}")


# ============================================================
# 图片解混淆(解密)
# ============================================================
def decrypt_image(img_path, output_path, strength=1.0, reduce_green=False,
                  fmt='png', quality=95):
    """解混淆(解密)图片
    
    算法步骤:
    1. 加载混淆图片
    2. 生成Gilbert空间填充曲线
    3. 按曲线顺序反向偏移像素位置
    4. (可选)减弱绿色效果
    5. 保存图片
    """
    # 加载图片
    img = Image.open(img_path).convert('RGBA')
    w, h = img.size
    
    # 转为numpy数组 (H, W, 4)
    arr = np.asarray(img).astype(np.float64)
    
    # 生成Gilbert曲线
    curve = gilbert2d_iterative(w, h)
    total_pixels = w * h
    
    # 计算偏移量 (使用相同的黄金分割比)
    offset = round(strength * (math.sqrt(5) - 1) / 2 * total_pixels)
    
    # 创建输出数组
    result = np.zeros_like(arr)
    
    # 反向偏移像素 (解密是加密的逆操作)
    for i in range(total_pixels):
        old_pos = curve[i]  # 曲线中的当前位置
        new_pos = curve[(i + offset) % total_pixels]  # 偏移后的位置
        
        # 从 new_pos 读取像素写回 old_pos (逆向映射)
        result[old_pos[1], old_pos[0]] = arr[new_pos[1], new_pos[0]]
    
    # 步骤4: 减弱绿色
    if reduce_green:
        result = adjust_green_color(result, enhance=False)
    
    # 保存图片
    if fmt == 'jpeg':
        result_uint8 = np.clip(result, 0, 255).astype(np.uint8)
        out_img = Image.fromarray(result_uint8[:, :, :3], 'RGB')
        out_img.save(output_path, 'JPEG', quality=quality)
    else:
        result_uint8 = np.clip(result, 0, 255).astype(np.uint8)
        out_img = Image.fromarray(result_uint8, 'RGBA')
        out_img.save(output_path, 'PNG')
    
    print(f"解混淆完成: {output_path}")
    print(f"  图片尺寸: {w}x{h}")
    print(f"  解混淆强度: {strength}")
    print(f"  减弱绿色: {'是' if reduce_green else '否'}")
    print(f"  像素偏移量: {offset}")


# ============================================================
# 命令行入口
# ============================================================
def main():
    parser = argparse.ArgumentParser(
        description='星光图片混淆/解混淆工具 (Python版)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 混淆图片
  python py1.py encrypt input.png -o output.png

  # 混淆图片并增强绿色
  python py1.py encrypt input.png --green -o output.png

  # 解混淆图片
  python py1.py decrypt output.png -o restored.png

  # 解混淆图片并减弱绿色
  python py1.py decrypt output.png --reduce-green -o restored.png
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='操作类型')
    
    # 混淆子命令
    enc_parser = subparsers.add_parser('encrypt', aliases=['enc', 'e'], help='混淆(加密)图片')
    enc_parser.add_argument('input', help='输入图片路径')
    enc_parser.add_argument('-o', '--output', required=True, help='输出图片路径')
    enc_parser.add_argument('--strength', type=float, default=1.0,
                           choices=[0.0, 0.5, 1.0, 1.5, 2.0],
                           help='混淆强度 (默认: 1.0)')
    enc_parser.add_argument('--green', action='store_true',
                           help='增强绿色 (绿图模式)')
    enc_parser.add_argument('--format', dest='fmt', choices=['png', 'jpeg'],
                           default='png', help='输出格式 (默认: png)')
    enc_parser.add_argument('--quality', type=int, default=95,
                           help='JPEG质量 (默认: 95)')
    
    # 解混淆子命令
    dec_parser = subparsers.add_parser('decrypt', aliases=['dec', 'd'], help='解混淆(解密)图片')
    dec_parser.add_argument('input', help='输入混淆图片路径')
    dec_parser.add_argument('-o', '--output', required=True, help='输出图片路径')
    dec_parser.add_argument('--strength', type=float, default=1.0,
                           choices=[0.0, 0.5, 1.0, 1.5, 2.0],
                           help='解混淆强度 (默认: 1.0)')
    dec_parser.add_argument('--reduce-green', action='store_true',
                           help='减弱绿色效果')
    dec_parser.add_argument('--format', dest='fmt', choices=['png', 'jpeg'],
                           default='png', help='输出格式 (默认: png)')
    dec_parser.add_argument('--quality', type=int, default=95,
                           help='JPEG质量 (默认: 95)')
    
    args = parser.parse_args()
    
    if args.command in ('encrypt', 'enc', 'e'):
        encrypt_image(
            args.input, args.output,
            strength=args.strength,
            green=args.green,
            fmt=args.fmt,
            quality=args.quality
        )
    elif args.command in ('decrypt', 'dec', 'd'):
        decrypt_image(
            args.input, args.output,
            strength=args.strength,
            reduce_green=args.reduce_green,
            fmt=args.fmt,
            quality=args.quality
        )
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
