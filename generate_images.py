import os
import random
import argparse
from PIL import Image, ImageDraw, ImageFont

# --- 定数 ---
WIDTH, HEIGHT = 1920, 1080
DEFAULT_NUM_IMAGES = 10
OUTPUT_DIR = "testdata"

# --- ヘルパー関数 ---
def get_random_color():
    """ランダムなRGBカラーを生成する"""
    return (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))

def get_random_font(size=None):
    """利用可能なフォントをランダムに選択する"""
    font_paths = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf"
    ]
    # システムによってはフォントパスが異なる場合がある
    available_fonts = [f for f in font_paths if os.path.exists(f)]

    if not available_fonts:
        # フォントが見つからない場合はPillowのデフォルトフォントを使用
        return ImageFont.load_default()

    font_path = random.choice(available_fonts)
    font_size = size or random.randint(50, 300)
    try:
        return ImageFont.truetype(font_path, font_size)
    except IOError:
        return ImageFont.load_default()


# --- 画像要素を追加する関数 ---
def add_random_shapes(draw):
    """画像にランダムな図形を描画する"""
    num_shapes = random.randint(1, 10)
    for _ in range(num_shapes):
        shape_type = random.choice(['rectangle', 'ellipse'])
        fill_color = get_random_color()
        outline_color = get_random_color()

        x1 = random.randint(0, WIDTH - 100)
        y1 = random.randint(0, HEIGHT - 100)
        x2 = random.randint(x1 + 50, WIDTH)
        y2 = random.randint(y1 + 50, HEIGHT)

        if shape_type == 'rectangle':
            draw.rectangle([x1, y1, x2, y2], fill=fill_color, outline=outline_color, width=random.randint(1, 10))
        elif shape_type == 'ellipse':
            draw.ellipse([x1, y1, x2, y2], fill=fill_color, outline=outline_color, width=random.randint(1, 10))

def add_random_text(draw):
    """画像にランダムなテキストを描画する"""
    num_texts = random.randint(1, 5)
    for _ in range(num_texts):
        text = ''.join(random.choices("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", k=random.randint(5, 15)))
        font = get_random_font()
        text_color = get_random_color()

        # テキストの描画位置を計算
        try:
            # Pillow 10.0.0以降
            bbox = draw.textbbox((0, 0), text, font=font)
            text_width = bbox[2] - bbox[0]
            text_height = bbox[3] - bbox[1]
        except AttributeError:
            # 古いバージョン
            text_width, text_height = draw.textsize(text, font=font)

        x = random.randint(0, max(0, WIDTH - text_width))
        y = random.randint(0, max(0, HEIGHT - text_height))

        draw.text((x, y), text, font=font, fill=text_color)

def add_random_noise(image):
    """画像にランダムなノイズを追加する"""
    noise_intensity = random.uniform(0.05, 0.25)
    pixels = image.load()
    for i in range(image.width):
        for j in range(image.height):
            if random.random() < noise_intensity:
                noise_color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
                pixels[i, j] = noise_color
    return image

# --- メイン関数 ---
def generate_image(filepath):
    """単一のテスト画像を生成して保存する"""
    # 1. ベースとなる画像を生成
    bg_color = get_random_color()
    image = Image.new('RGB', (WIDTH, HEIGHT), color=bg_color)
    draw = ImageDraw.Draw(image)

    # 2. ランダムな要素を追加
    #    各要素を追加するかどうかをランダムに決定
    if random.random() > 0.3:
        add_random_shapes(draw)
    if random.random() > 0.3:
        add_random_text(draw)
    if random.random() > 0.5:
        image = add_random_noise(image)

    # 3. 画像を保存
    image.save(filepath, 'JPEG', quality=90)


def main():
    """スクリプトのエントリポイント"""
    parser = argparse.ArgumentParser(description=f"Generate test images.")
    parser.add_argument(
        "-n", "--num_images",
        type=int,
        default=DEFAULT_NUM_IMAGES,
        help=f"Number of images to generate (default: {DEFAULT_NUM_IMAGES})"
    )
    args = parser.parse_args()

    # 出力ディレクトリを作成
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"Generating {args.num_images} images in '{OUTPUT_DIR}' directory...")

    for i in range(1, args.num_images + 1):
        # 6桁のゼロ埋めファイル名
        filename = f"{i:06d}.jpg"
        filepath = os.path.join(OUTPUT_DIR, filename)
        generate_image(filepath)

        # 進捗表示
        if i % 1000 == 0 or i == args.num_images:
            print(f"  ... {i}/{args.num_images} generated.")

    print(f"\nSuccessfully generated {args.num_images} images.")


if __name__ == '__main__':
    main()