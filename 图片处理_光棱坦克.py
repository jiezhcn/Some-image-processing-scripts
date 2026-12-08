#!/usr/bin/env python3
"""
光棱坦克 (Mirage Tank) 显形与制作工具
基于灰度值分离与像素交错的(伪)隐写图
参考: https://github.com/TankFactory/Mirage_Decode


# 制作
python mirage.py make hidden.jpg cover.jpg -o output.png

# 手动显形（阈值 50，默认置为黑色）
python mirage.py reveal output.png -t 50 -o revealed.png

# 手动显形（指定处理方式和阈值范围）
python mirage.py reveal output.png --lower 0 --higher 80 --method white -o revealed.png

# 自动检测最佳参数
python mirage.py reveal output.png
输出: 自动检测: 阈值下限=0, 阈值上限=32, 方法=black, 置信度=85%

# 旧版用法（兼容）
python py.py reveal .input.jpg -t 50 -o revealed.png

# 指定显形方式：置为黑色
python py.py reveal input.png --lower 0 --higher 80 --method black -o out.png

# 指定显形方式：置为白色
python py.py reveal input.png --lower 0 --higher 80 --method white -o out.png

# 指定显形方式：置为透明
python py.py reveal input.png --lower 0 --higher 80 --method transparent -o out.png

# 指定显形方式：左侧复制
python py.py reveal input.png --lower 0 --higher 80 --method lcopy -o out.png

# 指定显形方式：上方复制
python py.py reveal input.png --lower 0 --higher 80 --method tcopy -o out.png

# 指定显形方式：左上平均
python py.py reveal input.png --lower 0 --higher 80 --method ltavg -o out.png

# 用中文名（同样支持）
python py.py reveal input.png --lower 0 --higher 80 --method 置为黑色 -o out.png

# 自动检测最佳参数
python py.py reveal .input.png


# Python 虚拟环境
创建 python3 -m venv .venv # 其中 .venv 可用自定义名
激活 source .venv/bin/activate
停止 deactivate
删除 rm -rf .venv

# 必要安装
pip install numpy
pip install pillow


"""

import argparse
import numpy as np
from PIL import Image

def make_mirage(cover_img, hidden_img, limit_inner=32, limit_cover=64,
                hiding_rate=2, cover_gray=True, max_size=1200):
    """制作光棱坦克隐写图"""
    w, h = hidden_img.size
    cover = cover_img.resize((w, h)).convert('L' if cover_gray else 'RGB')
    hidden = hidden_img.resize((w, h)).convert('L')

    c = np.asarray(cover).astype(np.float32)
    hid = np.asarray(hidden).astype(np.float32)

    # 灰度值分离
    if limit_inner <= limit_cover:
        # 里图暗部 [0, limit_inner], 表图亮部 [limit_cover, 255]
        hid = hid * (limit_inner / 255.0)
        c = c * ((255 - limit_cover) / 255.0) + limit_cover
    else:
        # 反向
        hid = hid * ((255 - limit_inner) / 255.0) + limit_inner
        c = c * (limit_cover / 255.0)

    # 像素交错
    out = c.copy()
    mask = (np.arange(h)[:, None] + np.arange(w)[None, :]) % hiding_rate == 0
    if c.ndim == 3:
        mask = mask[..., None]
        hid3 = np.repeat(hid[..., None], 3, axis=2)
        out[mask] = hid3[mask]
    else:
        out[mask] = hid[mask]

    result = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
    if max(result.size) > max_size:
        ratio = max_size / max(result.size)
        result = result.resize((int(w * ratio), int(h * ratio)), Image.LANCZOS)
    return result


# ============================================================
# 6种封面像素处理方式（完全按照原始TypeScript源码实现）
# ============================================================

def _set_black(out, y, x):
    out[y, x] = [0, 0, 0, 255]

def _set_white(out, y, x):
    out[y, x] = [255, 255, 255, 255]
def _set_transparent(out, y, x):
    out[y, x] = [0, 0, 0, 0]

def _copy_left(out, y, x, w):
    """左侧复制: 复制左边像素，第一列时置黑"""
    if x == 0:
        _set_black(out, y, x)
    else:
        out[y, x] = out[y, x - 1].copy()

def _copy_top(out, y, x, w):
    """上方复制: 复制上方像素，第一行时置黑"""
    if y == 0:
        _set_black(out, y, x)
    else:
        out[y, x] = out[y - 1, x].copy()

def _avg_lt(out, y, x, w):
    """左上平均: 左侧+上方+左上角 三像素平均"""
    if y == 0 and x == 0:
        _set_black(out, y, x)
        return
    if y == 0:
        # 第一行 -> 左侧复制
        _copy_left(out, y, x, w)
        return
    if x == 0:
        # 第一列 -> 上方复制
        _copy_top(out, y, x, w)
        return
    # 正常情况: 左侧 + 上方 + 左上 的平均
    left = out[y, x - 1]
    top = out[y - 1, x]
    lt = out[y - 1, x - 1]
    out[y, x] = (left + top + lt) / 3.0


# 方法映射
METHOD_MAP = {
    'black':       lambda out, y, x, w: _set_black(out, y, x),
    'white':       lambda out, y, x, w: _set_white(out, y, x),
    'transparent': lambda out, y, x, w: _set_transparent(out, y, x),
    'lcopy':       lambda out, y, x, w: _copy_left(out, y, x, w),
    'tcopy':       lambda out, y, x, w: _copy_top(out, y, x, w),
    'ltavg':       lambda out, y, x, w: _avg_lt(out, y, x, w),
}

METHOD_NAMES = {
    'black': '置为黑色', 'white': '置为白色', 'transparent': '置为透明',
    'lcopy': '左侧复制', 'tcopy': '上方复制', 'ltavg': '左上平均',
}

# 中文方法名 -> 英文key的映射
CN_TO_EN = {
    '置为黑色': 'black', '置为白色': 'white', '置为透明': 'transparent',
    '左侧复制': 'lcopy', '上方复制': 'tcopy', '左上平均': 'ltavg',
}


def reveal_mirage(img, lower_threshold=0, higher_threshold=50, method='black',
                  contrast=1.0):
    """显形光棱坦克（完整实现，支持6种处理方式）

    算法逻辑（来自原始TypeScript源码）:
    1. 计算每个像素的灰度值: l = r*0.299 + g*0.587 + b*0.114
    2. 如果 lower_threshold <= l <= higher_threshold:
       对该像素的RGB通道进行拉伸缩放
    3. 否则（封面像素）:
       根据method参数处理该像素
    """
    # 转为RGBA
    img_rgba = img.convert('RGBA')
    arr = np.asarray(img_rgba).astype(np.float32)
    h, w, _ = arr.shape

    # 输出缓冲区 (RGBA)，初始化为输入值
    out = arr.copy()

    # 预计算灰度图
    gray = arr[:, :, 0] * 0.299 + arr[:, :, 1] * 0.587 + arr[:, :, 2] * 0.114

    # 计算缩放比例
    scale_ratio = 255.0 / (higher_threshold - lower_threshold) if higher_threshold != lower_threshold else 255.0

    # 获取封面像素处理函数
    process_cover = METHOD_MAP[method]

    # 逐像素处理（按照TypeScript源码的顺序）
    for y in range(h):
        for x in range(w):
            l = gray[y, x]

            if lower_threshold <= l <= higher_threshold:
                # 隐藏图像素: 拉伸缩放RGB通道，保持alpha不变
                for c in range(3):
                    val = arr[y, x, c]
                    out[y, x, c] = max(min((val - lower_threshold) * scale_ratio, 255.0), 0.0)
                # alpha保持不变
            else:
                # 封面像素: 使用指定方法处理
                process_cover(out, y, x, w)

    # 对比度调整 (仅对RGB，不影响alpha)
    out[:, :, :3] = np.clip((out[:, :, :3] - 128) * contrast + 128, 0, 255)

    result = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), 'RGBA')
    return result


def auto_reveal(img):
    """自动显形: 扫描阈值范围, Sobel梯度评估"""
    try:
        from scipy.ndimage import sobel
    except ImportError:
        sobel = None

    arr = np.asarray(img.convert('L')).astype(np.float32)
    best_score, best_config = -1, None

    for lower in range(0, 100, 5):
        for higher in range(lower + 1, min(lower + 80, 256), 5):
            # 简单的拉伸效果
            stretched = np.clip((arr - lower) / (higher - lower) * 255, 0, 255)
            if sobel is not None:
                gx = sobel(stretched, axis=0)
                gy = sobel(stretched, axis=1)
                score = np.sqrt(gx**2 + gy**2).mean()
            else:
                # 无scipy时用简单方差代替
                score = stretched.std()
            if score > best_score:
                best_score = score
                best_config = (lower, higher)

    # 用最佳参数生成结果
    result = reveal_mirage(img, best_config[0], best_config[1], 'white')
    confidence = min(100, best_score / 10)
    return result, best_config[0], best_config[1], 'white', confidence


def main():
    parser = argparse.ArgumentParser(description='光棱坦克工具')
    sub = parser.add_subparsers(dest='cmd')

    # 制作
    p_make = sub.add_parser('make', help='制作隐写图')
    p_make.add_argument('inner', help='里图路径')
    p_make.add_argument('cover', help='表图路径')
    p_make.add_argument('-o', '--output', default='output.png')
    p_make.add_argument('-i', '--limit_inner', type=int, default=32)
    p_make.add_argument('-c', '--limit_cover', type=int, default=64)
    p_make.add_argument('-r', '--hiding_rate', type=int, default=2)
    p_make.add_argument('-s', '--max_size', type=int, default=1200)
    p_make.add_argument('--color', action='store_true', help='表图保留色彩')

    # 显形
    p_rev = sub.add_parser('reveal', help='显形')
    p_rev.add_argument('image', help='隐写图路径')
    p_rev.add_argument('-o', '--output', default='revealed.png')
    # 快捷参数（兼容旧版用法）
    p_rev.add_argument('-t', '--threshold', type=int, default=None,
                       help='色阶阈值(快捷参数，等价于--lower 0 --higher <值> --method white)')
    p_rev.add_argument('--reverse', action='store_true',
                       help='反向模式(等价于--lower <255-阈值> --higher 255 --method black)')
    # 新参数
    p_rev.add_argument('--lower', type=int, default=None,
                       help='灰度阈值下限')
    p_rev.add_argument('--higher', type=int, default=None,
                       help='灰度阈值上限')
    p_rev.add_argument('--method', type=str, default=None,
                       choices=['black', 'white', 'transparent', 'lcopy', 'tcopy', 'ltavg',
                                '置为黑色', '置为白色', '置为透明', '左侧复制', '上方复制', '左上平均'],
                       help='封面像素处理方式')
    p_rev.add_argument('--contrast', type=float, default=1.0,
                       help='对比度调整 (默认1.0)')

    args = parser.parse_args()

    if args.cmd == 'make':
        cover = Image.open(args.cover)
        hidden = Image.open(args.inner)
        result = make_mirage(cover, hidden, args.limit_inner,
                             args.limit_cover, args.hiding_rate,
                             not args.color, args.max_size)
        result.save(args.output)
        print(f'已保存: {args.output}')

    elif args.cmd == 'reveal':
        img = Image.open(args.image)

        # 参数解析: 兼容旧版 -t/--reverse 和新版 --lower/--higher/--method
        if args.threshold is not None:
            # 旧版快捷模式: -t 50 等价于 --lower 0 --higher 50 --method white
            if args.reverse:
                # -t 50 --reverse 等价于 --lower 205 --higher 255 --method black
                lower_th = 255 - args.threshold
                higher_th = 255
                method = 'black'
            else:
                # -t 50 等价于 --lower 0 --higher 50 --method white
                lower_th = 0
                higher_th = args.threshold
                method = 'white'
            # 如果用户同时指定了新版参数，优先使用新版
            if args.method is not None:
                method = CN_TO_EN.get(args.method, args.method)
            if args.lower is not None:
                lower_th = args.lower
            if args.higher is not None:
                higher_th = args.higher
        else:
            # 纯新版参数
            if args.lower is not None and args.higher is not None:
                lower_th = args.lower
                higher_th = args.higher
                method = CN_TO_EN.get(args.method, args.method) if args.method else 'black'
            elif args.lower is not None or args.higher is not None:
                parser.error('--lower 和 --higher 需要同时指定')
            else:
                # 没有提供任何阈值参数，自动检测
                result, lower_th, higher_th, method, conf = auto_reveal(img)
                result.save(args.output)
                method_display = METHOD_NAMES.get(method, method)
                print(f'已保存: {args.output}')
                print(f'自动检测: 阈值下限={lower_th}, 阈值上限={higher_th}, 方法={method_display}, 置信度={conf:.0f}%')
                return

        result = reveal_mirage(img, lower_th, higher_th, method, args.contrast)
        result.save(args.output)
        method_display = METHOD_NAMES.get(method, method)
        print(f'已保存: {args.output} (阈值范围={lower_th}~{higher_th}, 方法={method_display})')

    else:
        parser.print_help()


if __name__ == '__main__':
    main()
